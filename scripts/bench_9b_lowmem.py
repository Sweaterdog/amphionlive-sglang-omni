#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark and verify AmphionLive-1.0 9B low-memory optimizations on GPU."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from sglang_omni.models.amphionlive.low_mem import (
    QuantLinear,
    format_mib,
    module_bytes,
    quantized_matmul,
)


def nvidia_smi_mem_mib(pid: int | None = None) -> dict[str, int]:
    if pid is not None:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == str(pid):
                return {"pid": pid, "used_mib": int(parts[1])}
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    first = out.strip().splitlines()[0].split(",")
    return {"gpu": int(first[0]), "used_mib": int(first[1]), "total_mib": int(first[2])}


def bench_graph(fn, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        g.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def run_kernels() -> None:
    shapes = [
        ("gdn_qkvz", 12288, 4096),
        ("gdn_out", 4096, 4096),
        ("attn_qkv", 10240, 4096),
        ("mlp_gate_up", 24576, 4096),
        ("mlp_down", 4096, 12288),
        ("lm_head", 248320, 4096),
    ]
    print(f"{'layer':14s} {'M':>3s} {'BF16 ms':>9s} {'int8 ms':>9s} {'int6 ms':>9s} {'int4 ms':>9s} {'int4s ms':>9s} {'int4 rel':>9s}")
    for name, n, k in shapes:
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(k))
        qmods = {m: QuantLinear(w, None, m, device="cuda") for m in ("int8", "int6", "int4", "int4_sym")}
        for m_rows in (1, 64):
            x = torch.randn(m_rows, k, device="cuda", dtype=torch.bfloat16)
            ref = F.linear(x, w)
            t_bf16 = bench_graph(lambda: F.linear(x, w), iters=40)
            ts = {}
            for mode in ("int8", "int6", "int4", "int4_sym"):
                qm = qmods[mode]
                bufs = qm.packed_buffers()
                ts[mode] = bench_graph(lambda b=bufs, mo=mode: quantized_matmul(mo, x, b, n), iters=40)
            out4 = quantized_matmul("int4", x, qmods["int4"].packed_buffers(), n)
            rel4 = float((out4.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6))
            print(
                f"{name:14s} {m_rows:3d} {t_bf16:9.4f} {ts['int8']:9.4f} "
                f"{ts['int6']:9.4f} {ts['int4']:9.4f} {ts['int4_sym']:9.4f} {rel4:9.4f}"
            )
        del w, qmods
        torch.cuda.empty_cache()


def run_perception(model_path: str, audio_path: str) -> None:
    from sglang_omni.models.amphionlive.perception import (
        StreamingMelExtractor,
        load_nemotron_encoder,
    )
    from sglang_omni.models.amphionlive.spec import AmphionLiveSpec

    spec = AmphionLiveSpec.from_model_dir(model_path)
    wav, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    mono = torch.from_numpy(wav.mean(axis=1)).unsqueeze(0).cuda()
    mel = StreamingMelExtractor(spec.encoder_dir, device=torch.device("cuda"))
    feats = mel.extract_batch(mono)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    enc_fp32 = load_nemotron_encoder(spec.encoder_dir, device=torch.device("cuda"), dtype=torch.float32, storage_bf16=False)
    mem_fp32 = module_bytes(enc_fp32)
    with torch.inference_mode():
        ref = enc_fp32(feats)[0].float() if isinstance(enc_fp32(feats), tuple) else enc_fp32(feats).float()
    del enc_fp32
    torch.cuda.empty_cache()

    enc_bf16 = load_nemotron_encoder(spec.encoder_dir, device=torch.device("cuda"), dtype=torch.float32, storage_bf16=True)
    mem_bf16 = module_bytes(enc_bf16)
    with torch.inference_mode():
        got = enc_bf16(feats)[0].float() if isinstance(enc_bf16(feats), tuple) else enc_bf16(feats).float()
    cos = F.cosine_similarity(ref.reshape(-1, ref.shape[-1]), got.reshape(-1, got.shape[-1]), dim=-1)
    rel = float((ref - got).norm() / ref.norm())
    print(f"Perception FP32: {format_mib(mem_fp32)} | BF16-store: {format_mib(mem_bf16)} | saved: {format_mib(mem_fp32 - mem_bf16)}")
    print(f"Frames cosine min={cos.min().item():.5f} mean={cos.mean().item():.6f} rel={rel:.2e}")


def run_talker(
    model_path: str,
    out_wav: str,
    llm_quant: str,
    max_dit_patches: int,
    max_llm_seq_len: int,
    enable_compile: bool,
    vocoder_dtype: str,
) -> None:
    import os
    from sglang_omni.models.amphionlive.talker import (
        NativeDotsTalkerBackend,
        TalkerFrameInput,
    )
    from sglang_omni.models.weight_loader import resolve_dtype

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    backend = NativeDotsTalkerBackend(
        model_path=model_path,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        max_open_sessions=1,
        ode_steps=10,
        default_voice="serena",
        enable_cuda_graph=True,
        max_patches=256,
        max_dit_patches=max_dit_patches,
        llm_quant_mode=llm_quant,
        cpu_embeddings=True,
        cpu_speaker_encoder=True,
        drop_vocoder_encoder=True,
        vocoder_decoder_dtype=resolve_dtype(vocoder_dtype) or torch.float32,
        max_llm_seq_len=max_llm_seq_len,
        release_dit_source_weights=True,
        enable_dit_compile=enable_compile,
    )
    backend.warmup()
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()
    nvsmi = nvidia_smi_mem_mib(os.getpid())
    print(
        f"Talker ({llm_quant}, dit_patches={max_dit_patches}, compile={enable_compile}, voc={vocoder_dtype}) "
        f"loaded in {time.perf_counter()-t0:.1f}s | alloc={format_mib(alloc)} peak={format_mib(peak)} nvsmi={nvsmi}"
    )

    backend.open_session("s1", "serena", None)
    text = "Hey, I checked the repo and started both fixes in parallel."
    words = text.split(" ")
    all_pcm = bytearray()
    t_synth = time.perf_counter()
    for i, w in enumerate(words):
        delta = (w if i == 0 else " " + w)
        so_far = " ".join(words[: i + 1])
        fi = TalkerFrameInput(
            frame_index=i,
            reply_id=1,
            reply_started=(i == 0),
            reply_text_delta=delta,
            reply_text=so_far,
            reply_finished=(i == len(words) - 1),
            reply_done_reason="eos" if i == len(words) - 1 else None,
        )
        out = backend.step_sessions([("s1", fi)])[0]
        for patch in out.pcm_patches:
            all_pcm.extend(patch)
    # Drain remaining patches until reply finishes.
    for j in range(len(words), len(words) + 120):
        fi = TalkerFrameInput(frame_index=j, reply_id=1)
        out = backend.step_sessions([("s1", fi)])[0]
        for patch in out.pcm_patches:
            all_pcm.extend(patch)
        if out.reply_done_reason is not None:
            break
    synth_s = time.perf_counter() - t_synth
    arr = np.frombuffer(bytes(all_pcm), dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    dbfs = 20.0 * math.log10(max(rms, 1e-12))
    dur_s = arr.size / 48000.0
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, arr, 48000)
    peak_after = torch.cuda.max_memory_allocated()
    nvsmi_after = nvidia_smi_mem_mib(os.getpid())
    print(
        f"Synthesized {dur_s:.2f}s audio in {synth_s:.2f}s (RTF={synth_s/max(dur_s,1e-6):.2f}) | "
        f"rms={rms:.4f} ({dbfs:.1f} dBFS) peak_amp={float(np.max(np.abs(arr))) if arr.size else 0:.3f} | "
        f"peak_alloc={format_mib(peak_after)} nvsmi={nvsmi_after} -> {out_wav}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["kernels", "perception", "talker"], required=True)
    p.add_argument("--model-path", default="/home/sweaterdog/scribe-build/.toolchain/d2/amphion/bundles/amphionlive-9b")
    p.add_argument("--audio", default="/home/sweaterdog/scribe-build/.toolchain/d2/amphion/probe/ask-two.wav")
    p.add_argument("--out-wav", default="/home/sweaterdog/scribe-build/.toolchain/d2/amphion/probe/talker-9b-lowmem.wav")
    p.add_argument("--llm-quant", default="int8")
    p.add_argument("--max-dit-patches", type=int, default=64)
    p.add_argument("--max-llm-seq-len", type=int, default=1024)
    p.add_argument("--enable-compile", action="store_true")
    p.add_argument("--vocoder-dtype", default="float32")
    args = p.parse_args()
    if args.stage == "kernels":
        run_kernels()
    elif args.stage == "perception":
        run_perception(args.model_path, args.audio)
    elif args.stage == "talker":
        run_talker(
            args.model_path,
            args.out_wav,
            args.llm_quant,
            args.max_dit_patches,
            args.max_llm_seq_len,
            args.enable_compile,
            args.vocoder_dtype,
        )


if __name__ == "__main__":
    main()
