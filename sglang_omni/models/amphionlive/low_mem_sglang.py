# SPDX-License-Identifier: Apache-2.0
"""SGLang QuantizationConfig adapter for AmphionLive-1.0 <= 12 GB 9B serving.

Plugs straight into SGLang's LinearBase / ParallelLMHead / VocabParallelEmbedding
without modifying SGLang core:
- LowMemLinearMethod streams BF16 shards through CPU RAM and quantizes each
  layer directly into packed CUDA buffers (INT4 group-64 asym/sym, INT6 group-64,
  or INT8 per-channel), so a 16.7 GiB BF16 9B Thinker never sits on GPU.
- CpuEmbeddingMethod keeps non-tied embed_tokens (248k x 4096 BF16 = 1.89 GiB)
  in host RAM with zero quality loss.
- Tiny projections (e.g. Gated DeltaNet in_proj_ba, out < 128) stay BF16.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.utils import set_weight_attrs

from sglang_omni.models.amphionlive.low_mem import (
    GROUP_SIZE,
    format_mib,
    quantize_int4_asym,
    quantize_int4_sym,
    quantize_int6,
    quantize_int8,
    quantized_matmul,
)

logger = logging.getLogger(__name__)

_QKV_SHARD_ORDER = {"q": 0, "k": 1, "v": 2}
_ACTIVE_LOW_MEM_SPEC: dict[str, Any] | None = None


@contextmanager
def thinker_low_mem_scope(
    *,
    quant_mode: str | None = None,
    cpu_embeddings: bool = False,
    target_device: str | torch.device | None = None,
) -> Generator[None, None, None]:
    """Scope active Thinker low-mem quantization settings during model build."""
    global _ACTIVE_LOW_MEM_SPEC
    prev = _ACTIVE_LOW_MEM_SPEC
    if (quant_mode and quant_mode != "bf16") or cpu_embeddings:
        _ACTIVE_LOW_MEM_SPEC = {
            "quant_mode": quant_mode,
            "cpu_embeddings": bool(cpu_embeddings),
            "target_device": None if target_device is None else str(target_device),
        }
    else:
        _ACTIVE_LOW_MEM_SPEC = None
    try:
        yield
    finally:
        _ACTIVE_LOW_MEM_SPEC = prev


def get_active_thinker_low_mem_spec() -> dict[str, Any] | None:
    return _ACTIVE_LOW_MEM_SPEC


def load_quant_plan(spec: str | None) -> dict[str, str]:
    """Parse a quant mode name ('int4', 'int4_sym', 'int6', 'int8', 'bf16') or plan JSON path."""
    if not spec:
        return {"default": "bf16"}
    text = str(spec).strip()
    path = Path(text)
    if not path.is_file() and text.endswith(".json"):
        repo_candidate = Path(__file__).resolve().parents[3] / text
        if repo_candidate.is_file():
            path = repo_candidate
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in quant plan {path}")
        return {str(k): str(v) for k, v in raw.items()}
    if text not in ("int4", "int4_sym", "int6", "int8", "bf16"):
        raise ValueError(
            f"Unsupported thinker_quant_mode {text!r}; expected int4/int4_sym/int6/int8/bf16 or a JSON plan path"
        )
    return {"default": text}


def _resolve_layer_mode(plan: dict[str, str], prefix: str) -> str:
    if prefix in plan:
        return plan[prefix]
    if prefix.startswith("model.") and prefix[6:] in plan:
        return plan[prefix[6:]]
    if prefix == "lm_head" and "head" in plan:
        return plan["head"]
    for key, mode in plan.items():
        if key in ("default", "head"):
            continue
        if prefix.endswith(key):
            return mode
    return plan.get("default", "bf16")


def install_cpu_embedding(embed: nn.Module) -> None:
    """Convert an already-constructed VocabParallelEmbedding to host-RAM storage."""
    if not hasattr(embed, "embedding_dim") or not hasattr(embed, "num_embeddings"):
        return
    if hasattr(embed, "_cpu_weight"):
        return
    params_dtype = (
        embed.weight.dtype
        if hasattr(embed, "weight") and embed.weight is not None
        else torch.bfloat16
    )
    in_dim = int(embed.embedding_dim)
    num_emb = int(getattr(embed, "num_embeddings_padded", embed.num_embeddings))
    method = CpuEmbeddingMethod()
    embed.quant_method = method  # type: ignore[assignment]
    # Remove the GPU weight parameter before allocating host RAM backing.
    if "weight" in embed._parameters:
        del embed._parameters["weight"]
    method.create_weights(
        embed,
        input_size_per_partition=in_dim,
        output_partition_sizes=[num_emb],
        input_size=in_dim,
        output_size=num_emb,
        params_dtype=params_dtype,
    )
    logger.info(
        f"Moved embed_tokens ({num_emb}x{in_dim} {params_dtype}) to host RAM "
        f"({format_mib(embed._cpu_weight.numel() * embed._cpu_weight.element_size())})"  # type: ignore[attr-defined]
    )


def _quantize_chunked_into(
    layer: nn.Module, full_cpu: torch.Tensor, mode: str, device: torch.device
) -> None:
    out_features = int(full_cpu.shape[0])
    chunk_rows = 8192 if out_features > 16384 else out_features
    for start in range(0, out_features, chunk_rows):
        end = min(out_features, start + chunk_rows)
        packed = _quantize_weight_on_gpu(full_cpu[start:end], mode, device)
        if mode == "int8":
            layer.qweight[start:end].copy_(packed[0])  # type: ignore[operator]
            layer.scale[start:end].copy_(packed[1])  # type: ignore[operator]
        elif mode == "int6":
            layer.lo[start:end].copy_(packed[0])  # type: ignore[operator]
            layer.hi[start:end].copy_(packed[1])  # type: ignore[operator]
            layer.scale[start:end].copy_(packed[2])  # type: ignore[operator]
        elif mode == "int4":
            layer.packed[start:end].copy_(packed[0])  # type: ignore[operator]
            layer.scale[start:end].copy_(packed[1])  # type: ignore[operator]
            layer.mins[start:end].copy_(packed[2])  # type: ignore[operator]
        elif mode == "int4_sym":
            layer.packed[start:end].copy_(packed[0])  # type: ignore[operator]
            layer.scale[start:end].copy_(packed[1])  # type: ignore[operator]
        del packed


def _quantize_weight_on_gpu(
    weight_cpu: torch.Tensor, mode: str, device: torch.device
) -> tuple[torch.Tensor, ...]:
    w = weight_cpu.to(device=device, dtype=torch.bfloat16)
    if mode == "int8":
        result = quantize_int8(w)
    elif mode == "int6":
        result = quantize_int6(w)
    elif mode == "int4":
        result = quantize_int4_asym(w)
    elif mode == "int4_sym":
        result = quantize_int4_sym(w)
    else:
        raise ValueError(f"Unsupported quant mode: {mode}")
    del w
    return result


class CpuEmbeddingMethod(QuantizeMethodBase):
    """Stores an embedding table strictly in host RAM (0 bytes VRAM)."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        total_vocab = sum(output_partition_sizes)
        # Keep the full table as a plain attribute so model.to("cuda") leaves it on CPU.
        layer._cpu_weight = torch.zeros(  # type: ignore[attr-defined]
            (total_vocab, input_size_per_partition),
            dtype=params_dtype,
            device="cpu",
        )
        layer._output_dtype = params_dtype  # type: ignore[attr-defined]
        dummy = Parameter(
            torch.empty((0,), dtype=params_dtype),
            requires_grad=False,
        )

        def cpu_weight_loader(
            param: Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any
        ) -> None:
            del param, args, kwargs
            rows = int(loaded_weight.shape[0])
            layer._cpu_weight[:rows].copy_(  # type: ignore[attr-defined]
                loaded_weight.detach().to(device="cpu", dtype=params_dtype)
            )
            if rows < total_vocab:
                layer._cpu_weight[rows:].zero_()  # type: ignore[attr-defined]

        set_weight_attrs(
            dummy,
            {
                "output_dim": 0,
                "weight_loader": cpu_weight_loader,
            },
        )
        layer.register_parameter("weight", dummy)

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        out_device = input_.device
        ids_cpu = input_.detach().to(device="cpu", dtype=torch.long)
        rows = F.embedding(ids_cpu, layer._cpu_weight)  # type: ignore[attr-defined]
        return rows.to(device=out_device, dtype=layer._output_dtype)  # type: ignore[attr-defined]

    def apply(self, layer: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("CpuEmbeddingMethod only supports embedding lookup")


class LowMemLinearMethod(LinearMethodBase):
    """Streaming weight-only INT4/INT6/INT8 method for SGLang LinearBase and ParallelLMHead."""

    def __init__(self, mode: str, *, target_device: torch.device | None = None) -> None:
        self.mode = str(mode)
        self.target_device = target_device

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, extra_weight_attrs
        in_features = int(input_size_per_partition)
        out_features = int(sum(output_partition_sizes))
        mode = self.mode
        if mode in ("int4", "int4_sym", "int6") and in_features % GROUP_SIZE != 0:
            mode = "int8"

        layer._low_mem_mode = mode  # type: ignore[attr-defined]
        layer._low_mem_in = in_features  # type: ignore[attr-defined]
        layer._low_mem_out = out_features  # type: ignore[attr-defined]
        layer._low_mem_shard_sizes = [int(s) for s in output_partition_sizes]  # type: ignore[attr-defined]
        layer._low_mem_shards = {}  # type: ignore[attr-defined]
        layer._low_mem_quantized = False  # type: ignore[attr-defined]
        layer._low_mem_output_dtype = params_dtype  # type: ignore[attr-defined]

        # Tiny dummy weight keeps SGLang's hasattr(layer, "weight") and dtype checks happy.
        dummy = Parameter(
            torch.empty((0,), dtype=params_dtype),
            requires_grad=False,
        )

        # Pre-allocate packed GPU buffers directly so SGLang reports accurate memory.
        if mode == "int8":
            layer.register_buffer(
                "qweight",
                torch.empty((out_features, in_features), dtype=torch.int8),
                persistent=False,
            )
            layer.register_buffer(
                "scale",
                torch.empty((out_features,), dtype=torch.bfloat16),
                persistent=False,
            )
        elif mode == "int6":
            layer.register_buffer(
                "lo",
                torch.empty((out_features, in_features // 2), dtype=torch.uint8),
                persistent=False,
            )
            layer.register_buffer(
                "hi",
                torch.empty((out_features, in_features // 4), dtype=torch.uint8),
                persistent=False,
            )
            layer.register_buffer(
                "scale",
                torch.empty(
                    (out_features, in_features // GROUP_SIZE), dtype=torch.bfloat16
                ),
                persistent=False,
            )
        elif mode == "int4":
            layer.register_buffer(
                "packed",
                torch.empty((out_features, in_features // 2), dtype=torch.uint8),
                persistent=False,
            )
            layer.register_buffer(
                "scale",
                torch.empty(
                    (out_features, in_features // GROUP_SIZE), dtype=torch.bfloat16
                ),
                persistent=False,
            )
            layer.register_buffer(
                "mins",
                torch.empty(
                    (out_features, in_features // GROUP_SIZE), dtype=torch.bfloat16
                ),
                persistent=False,
            )
        elif mode == "int4_sym":
            layer.register_buffer(
                "packed",
                torch.empty((out_features, in_features // 2), dtype=torch.uint8),
                persistent=False,
            )
            layer.register_buffer(
                "scale",
                torch.empty(
                    (out_features, in_features // GROUP_SIZE), dtype=torch.bfloat16
                ),
                persistent=False,
            )
        else:
            raise ValueError(f"Unsupported quant mode: {mode}")

        num_shards = len(output_partition_sizes)

        def streaming_weight_loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: Any = None,
        ) -> None:
            del param
            if loaded_shard_id is None:
                shard_idx = 0
            elif isinstance(loaded_shard_id, str):
                shard_idx = _QKV_SHARD_ORDER[loaded_shard_id]
            else:
                shard_idx = int(loaded_shard_id)
            layer._low_mem_shards[shard_idx] = loaded_weight.detach().to(  # type: ignore[attr-defined]
                device="cpu", dtype=torch.bfloat16
            )
            if len(layer._low_mem_shards) == num_shards:  # type: ignore[attr-defined]
                self._finalize_layer(layer)

        set_weight_attrs(
            dummy,
            {
                "output_dim": 0,
                "input_dim": 1,
                "weight_loader": streaming_weight_loader,
            },
        )
        layer.register_parameter("weight", dummy)

    def _finalize_layer(self, layer: nn.Module) -> None:
        if layer._low_mem_quantized:  # type: ignore[attr-defined]
            return
        shards: dict[int, torch.Tensor] = layer._low_mem_shards  # type: ignore[attr-defined]
        if not shards:
            return
        shard_sizes: list[int] = layer._low_mem_shard_sizes  # type: ignore[attr-defined]
        out_features: int = layer._low_mem_out  # type: ignore[attr-defined]
        in_features: int = layer._low_mem_in  # type: ignore[attr-defined]
        mode: str = layer._low_mem_mode  # type: ignore[attr-defined]

        ordered = [shards[i] for i in range(len(shard_sizes))]
        full_cpu = ordered[0] if len(ordered) == 1 else torch.cat(ordered, dim=0)
        if full_cpu.shape[0] < out_features:
            pad = torch.zeros(
                (out_features - full_cpu.shape[0], in_features),
                dtype=full_cpu.dtype,
                device="cpu",
            )
            full_cpu = torch.cat([full_cpu, pad], dim=0)
        elif full_cpu.shape[0] > out_features:
            full_cpu = full_cpu[:out_features]

        device = self.target_device
        if device is None:
            buf_dev = layer.scale.device  # type: ignore[union-attr]
            device = buf_dev if buf_dev.type == "cuda" else torch.device("cpu")
        _quantize_chunked_into(
            layer,
            full_cpu,
            mode,
            device if device.type == "cuda" else torch.device("cpu"),
        )

        del ordered, full_cpu
        shards.clear()
        layer._low_mem_quantized = True  # type: ignore[attr-defined]

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        self._finalize_layer(layer)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        in_features: int = layer._low_mem_in  # type: ignore[attr-defined]
        out_features: int = layer._low_mem_out  # type: ignore[attr-defined]
        mode: str = layer._low_mem_mode  # type: ignore[attr-defined]
        x2 = x.reshape(-1, in_features)
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        if mode == "int8":
            buffers = (layer.qweight, layer.scale)
        elif mode == "int6":
            buffers = (layer.lo, layer.hi, layer.scale)
        elif mode == "int4":
            buffers = (layer.packed, layer.scale, layer.mins)
        elif mode == "int4_sym":
            buffers = (layer.packed, layer.scale)
        else:
            raise ValueError(f"Unsupported quant mode: {mode}")
        out = quantized_matmul(mode, x2, buffers, out_features)  # type: ignore[arg-type]
        if bias is not None:
            out = out + bias.to(out.dtype)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out.reshape(*orig_shape[:-1], out_features)


class LowMemQuantConfig(QuantizationConfig):
    """SGLang QuantizationConfig applying LowMemLinearMethod and optional CPU embeddings."""

    def __init__(
        self,
        quant_mode: str | None = None,
        *,
        cpu_embeddings: bool = False,
        target_device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.plan = load_quant_plan(quant_mode)
        self.cpu_embeddings = bool(cpu_embeddings)
        self.target_device = (
            None if target_device is None else torch.device(target_device)
        )
        self.counts: dict[str, int] = {
            "bf16": 0,
            "int8": 0,
            "int6": 0,
            "int4": 0,
            "int4_sym": 0,
            "cpu_embed": 0,
        }

    def get_name(self) -> str:
        return "amphionlive_low_mem"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "LowMemQuantConfig":
        return cls(
            quant_mode=config.get("quant_mode"),
            cpu_embeddings=bool(config.get("cpu_embeddings", False)),
        )

    def get_scaled_act_names(self) -> list[str]:
        return []

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        # Plain input embedding table (non-tied): keep in host RAM if requested.
        if type(layer) is VocabParallelEmbedding:
            if self.cpu_embeddings:
                self.counts["cpu_embed"] += 1
                return CpuEmbeddingMethod()
            return None

        # Only quantize LinearBase layers and ParallelLMHead; return None for
        # RadixAttention, MoE, norms, etc. so SGLang uses their own defaults.
        if not isinstance(layer, (LinearBase, ParallelLMHead)):
            return None

        mode = _resolve_layer_mode(self.plan, prefix)
        if mode == "bf16":
            self.counts["bf16"] += 1
            return UnquantizedLinearMethod()

        if isinstance(layer, ParallelLMHead):
            in_features = int(layer.embedding_dim)
            out_features = int(layer.num_embeddings_padded)
        else:
            # LinearBase calls get_quant_method before subclasses set *_per_partition.
            in_features = int(
                getattr(layer, "input_size_per_partition", 0)
                or getattr(layer, "input_size", 0)
            )
            out_features = int(
                getattr(layer, "output_size_per_partition", 0)
                or getattr(layer, "output_size", 0)
            )
            if out_features == 0:
                sizes = getattr(layer, "output_sizes", None)
                if sizes:
                    out_features = sum(int(s) for s in sizes)

        # Keep tiny gating/control projections (e.g. GDN in_proj_ba, out=64) in BF16.
        if in_features < 64 or out_features < 128:
            self.counts["bf16"] += 1
            return UnquantizedLinearMethod()

        self.counts[mode] = self.counts.get(mode, 0) + 1
        return LowMemLinearMethod(mode, target_device=self.target_device)

    def summary(self) -> str:
        return f"plan={self.plan} cpu_embeddings={self.cpu_embeddings} counts={self.counts}"


def log_model_memory_summary(model: nn.Module, label: str = "Thinker") -> None:
    seen: set[int] = set()
    gpu_bytes = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.numel() == 0 or t.device.type != "cuda":
            continue
        ptr = t.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        gpu_bytes += int(t.numel() * t.element_size())
    cpu_embed_bytes = 0
    embed = getattr(getattr(model, "model", None), "embed_tokens", None)
    if embed is not None and hasattr(embed, "_cpu_weight"):
        cw = embed._cpu_weight
        cpu_embed_bytes = int(cw.numel() * cw.element_size())
    logger.info(
        f"[{label}] GPU weights={format_mib(gpu_bytes)} "
        f"({gpu_bytes / (1024**3):.2f} GiB), CPU embed={format_mib(cpu_embed_bytes)}"
    )
