#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble an SGLang-Omni inference bundle from a Hugging Face AmphionLive-1.0-9B download."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _frontend_tools_for_hash(contract: dict) -> list[dict]:
    """Match AmphionLive/SGLang-Omni canonical tool list serialization."""
    return [
        {"type": "function", "function": schema}
        for schema in contract["tool_schemas"]
    ]


def contract_prompt_tools_sha256(contract_path: Path) -> str:
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    tools_json = json.dumps(
        _frontend_tools_for_hash(contract),
        separators=(",", ":"),
        ensure_ascii=False,
    )
    computed = hashlib.sha256(
        f"{contract['system_prompt']}\n{tools_json}".encode("utf-8")
    ).hexdigest()
    if "sha256" in contract and computed != contract["sha256"]:
        raise ValueError(
            f"{contract_path}: prompt+tools sha256 {computed} != file sha256 {contract['sha256']}"
        )
    return computed


def symlink_force(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())


def build_bundle(
    checkpoint_dir: Path,
    encoder_dir: Path,
    dots_base_dir: Path,
    contract_path: Path,
    voices_dir: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    duplex_cfg = json.loads((checkpoint_dir / "duplex_config.json").read_text())
    model_cfg = json.loads((checkpoint_dir / "config.json").read_text())
    weight_index = json.loads(
        (checkpoint_dir / "model.safetensors.index.json").read_text()
    )
    shards = sorted(set(weight_index["weight_map"].values()))

    contract_sha = contract_prompt_tools_sha256(contract_path)
    expected_sha = duplex_cfg.get("frontend_contract_sha256")
    if expected_sha and contract_sha != expected_sha:
        raise ValueError(
            f"Contract sha256 mismatch: {contract_sha} != expected {expected_sha}"
        )

    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
        *shards,
    ):
        src = checkpoint_dir / name
        if not src.is_file():
            raise FileNotFoundError(src)
        symlink_force(src, output_dir / name)

    symlink_force(contract_path, output_dir / "frontend_contract.json")
    symlink_force(encoder_dir, output_dir / "encoder")
    symlink_force(voices_dir, output_dir / "voices")
    talker_dir = output_dir / "talker"
    talker_dir.mkdir(exist_ok=True)
    symlink_force(dots_base_dir, talker_dir / "dots_base")

    # Combine heads.safetensors + audio_proj.safetensors into duplex_heads.safetensors.
    heads_path = checkpoint_dir / "heads.safetensors"
    with safe_open(str(heads_path), framework="pt", device="cpu") as archive:
        heads_meta = archive.metadata() or {}
    heads_raw = load_file(str(heads_path))
    audio_proj_raw = load_file(str(checkpoint_dir / "audio_proj.safetensors"))
    combined: dict[str, object] = {}
    for k, v in heads_raw.items():
        combined[k] = v
    for k, v in audio_proj_raw.items():
        combined[k if k.startswith("audio_proj.") else f"audio_proj.{k}"] = v
    save_file(
        combined,
        str(output_dir / "duplex_heads.safetensors"),
        metadata={"format": "pt"},
    )

    # Infer architecture / special token metadata cleanly from tokenizer & heads.
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True)
    im_start_id = int(tok.convert_tokens_to_ids("<|im_start|>"))
    im_end_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
    tool_open_id = int(tok.convert_tokens_to_ids("<tool_call>"))
    tool_close_id = int(tok.convert_tokens_to_ids("</tool_call>"))
    pad_id = (
        int(tok.pad_token_id)
        if tok.pad_token_id is not None
        else int(model_cfg.get("eos_token_id", im_end_id))
    )

    # Detect fusion_dim, fusion_window_frames, open_user_norm, yield_audio_config.
    fusion_dim = 1024
    if "fusion.carrier_proj.weight" in combined:
        fusion_dim = int(combined["fusion.carrier_proj.weight"].shape[0])
    extra_frames = 0
    for k, v in combined.items():
        if k.startswith("fusion.window_transformer.") and k.endswith(".relative_bias"):
            extra_frames += int(v.shape[-1]) - 1
    fusion_window_frames = 1 + extra_frames
    open_user_norm = "fusion.text_rms" in combined
    yield_banded = "audio_yield_head.layers.0.relative_bias" in combined
    yield_audio_cfg = None
    if heads_meta.get("yield_audio_config"):
        yield_audio_cfg = json.loads(heads_meta["yield_audio_config"])
    elif "audio_yield_head.audio_proj.0.weight" in combined or any(
        k.startswith("audio_yield_head.") for k in combined
    ):
        y_extra = 0
        y_layers = set()
        y_heads = 8
        y_dim = 1024
        y_ffn_mult = 4
        for k, v in combined.items():
            if not k.startswith("audio_yield_head."):
                continue
            if k.endswith(".relative_bias"):
                y_extra += int(v.shape[-1]) - 1
                y_heads = int(v.shape[0])
                y_layers.add(k.split(".")[2])
            elif k.endswith("audio_proj.0.weight") or k.endswith("audio_proj.1.weight"):
                y_dim = int(v.shape[0])
            elif k.endswith("layers.0.linear1.weight"):
                y_ffn_mult = max(1, int(v.shape[0]) // int(v.shape[1]))
        yield_audio_cfg = {
            "audio_dim": 1024,
            "dim": y_dim,
            "window_frames": 1 + y_extra,
            "num_layers": max(1, len(y_layers)),
            "num_heads": y_heads,
            "ffn_mult": y_ffn_mult,
            "banded": yield_banded,
            "null_hidden": "audio_yield_head.null_hidden" in combined,
        }

    manifest = {
        "format": "amphionlive_export_v1",
        "source_checkpoint": str(checkpoint_dir.resolve()),
        "model_type": str(model_cfg["model_type"]),
        "hidden_size": int(model_cfg["hidden_size"]),
        "vocab_size": int(model_cfg["vocab_size"]),
        "pad_id": pad_id,
        "im_start_id": im_start_id,
        "im_end_id": im_end_id,
        "tool_open_id": tool_open_id,
        "tool_close_id": tool_close_id,
        "speech_delay_frames": int(duplex_cfg.get("speech_delay_frames", 1)),
        "user_frame_lag": int(duplex_cfg.get("user_frame_lag", 1)),
        "encoder_prime_frames": 76,
        "att_context_size": [56, 1],
        "encoder_dim": 1024,
        "fusion_dim": fusion_dim,
        "fusion_window_frames": fusion_window_frames,
        "open_user_norm": open_user_norm,
        "yield_audio_config": yield_audio_cfg,
        "yield_audio_banded": yield_banded,
        "fused_call_after_reply": bool(duplex_cfg.get("fused_call_after_reply", True)),
        "header_frames": int(duplex_cfg.get("header_frames", 0)),
        "talker_number_words": bool(duplex_cfg.get("talker_number_words", True)),
        "dots_yield_token": str(
            duplex_cfg.get("dots_yield_token", "<|audio_gen_yield|>")
        ),
        "talker_has_trained_weights": False,
        "talker_resolution_tier": "released",
        "talker_source": str(dots_base_dir.resolve()),
        "talker_bridge_enabled": False,
        "talker_bridge_text_scale": 0.0,
        "decode_preset": {
            "yield_readout": "real",
            "yield_threshold": 0.005,
            "yield_window": 3,
            "min_user_speech_frames": 3,
            "yield_speech_grace_frames": 3,
            "start_pad_bias": -1.5,
            "bias_window": [10, 38],
        },
        "frontend_contract_sha256": contract_sha,
    }
    (output_dir / "amphionlive.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Assembled bundle at {output_dir}")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--encoder-dir", type=Path, required=True)
    p.add_argument("--dots-base", type=Path, required=True)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--voices-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build_bundle(
        args.checkpoint,
        args.encoder_dir,
        args.dots_base,
        args.contract,
        args.voices_dir,
        args.output,
    )


if __name__ == "__main__":
    main()
