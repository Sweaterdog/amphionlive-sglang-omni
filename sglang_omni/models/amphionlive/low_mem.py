# SPDX-License-Identifier: Apache-2.0
"""Low-memory primitives for AmphionLive-1.0 serving (<= 12 GB 9B target).

Provides:
- Weight-only INT4 (group 64, symmetric or asymmetric), INT6 (group 64, 4+2 planes),
  and INT8 (per output channel) linear layers with fixed-launch-config Triton kernels
  (100% CUDA-graph safe, zero runtime autotuning, zero BF16 weight materialization).
- Fast streaming quantization so a BF16 9B checkpoint never needs to sit on GPU.
- CpuBackedEmbedding to move large non-tied embedding tables (Thinker 248k x 4096 =
  1.89 GiB, Talker 151k x 1536 = 0.43 GiB) to host RAM with zero quality loss.
- BF16-storage / FP32-compute weight upcast wrapper for Nemotron FastConformer
  (saves 1.125 GiB while keeping pre_encode and math in FP32).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

logger = logging.getLogger(__name__)

GROUP_SIZE = 64
CLIP_RATIOS: tuple[float, ...] = (
    1.0,
    0.97,
    0.94,
    0.91,
    0.88,
    0.85,
    0.82,
    0.79,
    0.76,
    0.73,
    0.68,
)
QuantMode = Literal["int4", "int4_sym", "int6", "int8", "bf16"]


def _search_sym_scale(
    grouped: torch.Tensor, qmax: int, qmin: int
) -> torch.Tensor:
    """Symmetric per-group/channel scale minimizing squared weight error."""
    amax = grouped.abs().amax(dim=-1).clamp(min=1e-8)
    best_err = torch.full_like(amax, float("inf"))
    best_scale = amax / float(qmax)
    for ratio in CLIP_RATIOS:
        scale = amax * ratio / float(qmax)
        q = torch.round(grouped / scale[..., None]).clamp(qmin, qmax)
        err = ((q * scale[..., None] - grouped) ** 2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)
    return best_scale


def _search_asym_params(
    grouped: torch.Tensor, qmax: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric [0, qmax] (scale, min_val) minimizing squared weight error."""
    vmin = grouped.amin(dim=-1)
    vmax = grouped.amax(dim=-1)
    center = 0.5 * (vmin + vmax)
    half = (0.5 * (vmax - vmin)).clamp(min=1e-8)
    best_err = torch.full_like(center, float("inf"))
    best_scale = (2.0 * half) / float(qmax)
    best_min = vmin
    for ratio in CLIP_RATIOS:
        c_min = center - half * ratio
        c_max = center + half * ratio
        scale = ((c_max - c_min) / float(qmax)).clamp(min=1e-8)
        q = torch.round((grouped - c_min[..., None]) / scale[..., None]).clamp(0, qmax)
        err = ((q * scale[..., None] + c_min[..., None] - grouped) ** 2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)
        best_min = torch.where(better, c_min, best_min)
    return best_scale, best_min


def quantize_int8(
    weight: torch.Tensor, chunk: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weight to symmetric int8 + per-channel BF16 scale."""
    out_features, in_features = weight.shape
    qweight = torch.empty(
        (out_features, in_features), dtype=torch.int8, device=weight.device
    )
    scales = torch.empty(out_features, dtype=torch.bfloat16, device=weight.device)
    for start in range(0, out_features, chunk):
        end = min(start + chunk, out_features)
        w = weight[start:end].float()
        sc = _search_sym_scale(w, 127, -127).to(torch.bfloat16)
        scales[start:end] = sc
        qweight[start:end] = (
            torch.round(w / sc.float()[:, None]).clamp(-127, 127).to(torch.int8)
        )
    return qweight, scales


def quantize_int6(
    weight: torch.Tensor, chunk: int = 8192
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] to group-64 symmetric 6-bit (4+2 planes) + BF16 scale."""
    out_features, in_features = weight.shape
    if in_features % GROUP_SIZE != 0:
        raise ValueError(f"int6 requires K divisible by {GROUP_SIZE}, got {in_features}")
    lo = torch.empty(
        (out_features, in_features // 2), dtype=torch.uint8, device=weight.device
    )
    hi = torch.empty(
        (out_features, in_features // 4), dtype=torch.uint8, device=weight.device
    )
    scales = torch.empty(
        (out_features, in_features // GROUP_SIZE),
        dtype=torch.bfloat16,
        device=weight.device,
    )
    for start in range(0, out_features, chunk):
        end = min(start + chunk, out_features)
        grouped = (
            weight[start:end]
            .float()
            .reshape(-1, in_features // GROUP_SIZE, GROUP_SIZE)
        )
        sc = _search_sym_scale(grouped, 31, -32).to(torch.bfloat16)
        scales[start:end] = sc
        u = (
            (torch.round(grouped / sc.float()[..., None]).clamp(-32, 31) + 32)
            .to(torch.uint8)
            .reshape(-1, in_features)
        )
        lo4 = u & 0xF
        hi2 = u >> 4
        lo[start:end] = lo4[:, 0::2] | (lo4[:, 1::2] << 4)
        hi[start:end] = (
            hi2[:, 0::4]
            | (hi2[:, 1::4] << 2)
            | (hi2[:, 2::4] << 4)
            | (hi2[:, 3::4] << 6)
        )
    return lo, hi, scales


def quantize_int4_asym(
    weight: torch.Tensor, chunk: int = 8192
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] to group-64 asymmetric uint4 + BF16 scale + BF16 min_val."""
    out_features, in_features = weight.shape
    if in_features % GROUP_SIZE != 0:
        raise ValueError(f"int4 requires K divisible by {GROUP_SIZE}, got {in_features}")
    packed = torch.empty(
        (out_features, in_features // 2), dtype=torch.uint8, device=weight.device
    )
    num_groups = in_features // GROUP_SIZE
    scales = torch.empty(
        (out_features, num_groups), dtype=torch.bfloat16, device=weight.device
    )
    mins = torch.empty(
        (out_features, num_groups), dtype=torch.bfloat16, device=weight.device
    )
    for start in range(0, out_features, chunk):
        end = min(start + chunk, out_features)
        grouped = weight[start:end].float().reshape(-1, num_groups, GROUP_SIZE)
        sc, mn = _search_asym_params(grouped, 15)
        sc_bf16 = sc.to(torch.bfloat16)
        mn_bf16 = mn.to(torch.bfloat16)
        scales[start:end] = sc_bf16
        mins[start:end] = mn_bf16
        u = (
            torch.round((grouped - mn_bf16.float()[..., None]) / sc_bf16.float()[..., None])
            .clamp(0, 15)
            .to(torch.uint8)
            .reshape(-1, in_features)
        )
        packed[start:end] = u[:, 0::2] | (u[:, 1::2] << 4)
    return packed, scales, mins


def quantize_int4_sym(
    weight: torch.Tensor, chunk: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] to group-64 symmetric int4 (stored as u=q+8) + BF16 scale."""
    out_features, in_features = weight.shape
    if in_features % GROUP_SIZE != 0:
        raise ValueError(
            f"int4_sym requires K divisible by {GROUP_SIZE}, got {in_features}"
        )
    packed = torch.empty(
        (out_features, in_features // 2), dtype=torch.uint8, device=weight.device
    )
    num_groups = in_features // GROUP_SIZE
    scales = torch.empty(
        (out_features, num_groups), dtype=torch.bfloat16, device=weight.device
    )
    for start in range(0, out_features, chunk):
        end = min(start + chunk, out_features)
        grouped = weight[start:end].float().reshape(-1, num_groups, GROUP_SIZE)
        sc = _search_sym_scale(grouped, 7, -8).to(torch.bfloat16)
        scales[start:end] = sc
        u = (
            (torch.round(grouped / sc.float()[..., None]).clamp(-8, 7) + 8)
            .to(torch.uint8)
            .reshape(-1, in_features)
        )
        packed[start:end] = u[:, 0::2] | (u[:, 1::2] << 4)
    return packed, scales


def unpack_int4_asym(
    packed: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor
) -> torch.Tensor:
    in_features = packed.shape[-1] * 2
    lead = packed.shape[:-1]
    u = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(*lead, in_features)
    return (
        u.float().reshape(*lead, in_features // GROUP_SIZE, GROUP_SIZE)
        * scales.float()[..., None]
        + mins.float()[..., None]
    ).reshape(*lead, in_features)


def unpack_int4_sym(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    in_features = packed.shape[-1] * 2
    lead = packed.shape[:-1]
    u = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(*lead, in_features)
    q = u.to(torch.int16) - 8
    return (
        q.float().reshape(*lead, in_features // GROUP_SIZE, GROUP_SIZE)
        * scales.float()[..., None]
    ).reshape(*lead, in_features)


def unpack_int6(
    lo: torch.Tensor, hi: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    in_features = lo.shape[-1] * 2
    lead = lo.shape[:-1]
    lo4 = torch.stack((lo & 0xF, lo >> 4), dim=-1).reshape(*lead, in_features)
    hi2 = torch.stack(
        (hi & 0x3, (hi >> 2) & 0x3, (hi >> 4) & 0x3, hi >> 6), dim=-1
    ).reshape(*lead, in_features)
    q = (lo4.to(torch.int16) | (hi2.to(torch.int16) << 4)) - 32
    return (
        q.float().reshape(*lead, in_features // GROUP_SIZE, GROUP_SIZE)
        * scales.float()[..., None]
    ).reshape(*lead, in_features)


if HAS_TRITON:

    @triton.jit
    def _w4a_gemv_kernel(
        x_ptr,
        p_ptr,
        s_ptr,
        m_ptr,
        y_ptr,
        N,
        K,
        BLOCK_N: tl.constexpr,
        GROUPS_PER_STEP: tl.constexpr,
        HAS_MIN: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_ok = offs_n < N
        num_groups = K // 64
        half_k = K // 2
        kp = tl.arange(0, 32)
        p_row = p_ptr + offs_n[:, None] * half_k
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(0, num_groups, GROUPS_PER_STEP):
            for u in tl.static_range(0, GROUPS_PER_STEP):
                gg = g + u
                if gg < num_groups:
                    x_even = tl.load(x_ptr + gg * 64 + kp * 2).to(tl.float32)
                    x_odd = tl.load(x_ptr + gg * 64 + kp * 2 + 1).to(tl.float32)
                    p = tl.load(
                        p_row + (gg * 32 + kp)[None, :], mask=n_ok[:, None], other=0
                    )
                    q_lo = (p & 0xF).to(tl.float32)
                    q_hi = (p >> 4).to(tl.float32)
                    if HAS_MIN:
                        sc = tl.load(
                            s_ptr + offs_n * num_groups + gg, mask=n_ok, other=0.0
                        ).to(tl.float32)
                        mn = tl.load(
                            m_ptr + offs_n * num_groups + gg, mask=n_ok, other=0.0
                        ).to(tl.float32)
                        dot = tl.sum(
                            q_lo * x_even[None, :] + q_hi * x_odd[None, :], axis=1
                        )
                        x_sum = tl.sum(x_even + x_odd)
                        acc += dot * sc + mn * x_sum
                    else:
                        sc = tl.load(
                            s_ptr + offs_n * num_groups + gg, mask=n_ok, other=0.0
                        ).to(tl.float32)
                        dot = tl.sum(
                            (q_lo - 8.0) * x_even[None, :]
                            + (q_hi - 8.0) * x_odd[None, :],
                            axis=1,
                        )
                        acc += dot * sc
        tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=n_ok)

    @triton.jit
    def _w4_mm_kernel(
        x_ptr,
        p_ptr,
        s_ptr,
        m_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_ym,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_MIN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_ok = offs_m < M
        n_ok = offs_n < N
        num_groups = K // 64
        half_k = K // 2
        kx = tl.arange(0, 64)
        kp = tl.arange(0, 32)
        p_row = p_ptr + offs_n[:, None] * half_k
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for g in range(0, num_groups):
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (g * 64 + kx)[None, :],
                mask=m_ok[:, None],
                other=0.0,
            )
            p = tl.load(
                p_row + (g * 32 + kp)[None, :], mask=n_ok[:, None], other=0
            )
            q_u = tl.interleave(p & 0xF, p >> 4)
            if HAS_MIN:
                sc = tl.load(
                    s_ptr + offs_n * num_groups + g, mask=n_ok, other=0.0
                ).to(tl.float32)
                mn = tl.load(
                    m_ptr + offs_n * num_groups + g, mask=n_ok, other=0.0
                ).to(tl.float32)
                w = (q_u.to(tl.float32) * sc[:, None] + mn[:, None]).to(tl.bfloat16)
                acc += tl.dot(x, tl.trans(w))
            else:
                q = (q_u.to(tl.int16) - 8).to(tl.bfloat16)
                sc = tl.load(
                    s_ptr + offs_n * num_groups + g, mask=n_ok, other=0.0
                ).to(tl.float32)
                acc += tl.dot(x, tl.trans(q)) * sc[None, :]
        ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :]
        tl.store(ptrs, acc.to(tl.bfloat16), mask=m_ok[:, None] & n_ok[None, :])

    @triton.jit
    def _w6_gemv_kernel(
        x_ptr,
        lo_ptr,
        hi_ptr,
        s_ptr,
        y_ptr,
        N,
        K,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_ok = offs_n < N
        num_groups = K // 64
        lo_row = lo_ptr + offs_n[:, None] * (K // 2)
        hi_row = hi_ptr + offs_n[:, None] * (K // 4)
        kh = tl.arange(0, 32)
        kq = tl.arange(0, 16)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(0, num_groups):
            lo = tl.load(lo_row + (g * 32 + kh)[None, :], mask=n_ok[:, None], other=0)
            hi = tl.load(hi_row + (g * 16 + kq)[None, :], mask=n_ok[:, None], other=0)
            l4 = tl.interleave(lo & 0xF, lo >> 4)
            h2 = tl.interleave(
                tl.interleave(hi & 0x3, (hi >> 4) & 0x3),
                tl.interleave((hi >> 2) & 0x3, hi >> 6),
            )
            q = ((l4.to(tl.int16) | (h2.to(tl.int16) << 4)) - 32).to(tl.float32)
            x = tl.load(x_ptr + g * 64 + tl.arange(0, 64)).to(tl.float32)
            sc = tl.load(
                s_ptr + offs_n * num_groups + g, mask=n_ok, other=0.0
            ).to(tl.float32)
            acc += tl.sum(q * x[None, :], axis=1) * sc
        tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=n_ok)

    @triton.jit
    def _w6_mm_kernel(
        x_ptr,
        lo_ptr,
        hi_ptr,
        s_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_ym,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_ok = offs_m < M
        n_ok = offs_n < N
        num_groups = K // 64
        kx = tl.arange(0, 64)
        kh = tl.arange(0, 32)
        kq = tl.arange(0, 16)
        lo_row = lo_ptr + offs_n[:, None] * (K // 2)
        hi_row = hi_ptr + offs_n[:, None] * (K // 4)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for g in range(0, num_groups):
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (g * 64 + kx)[None, :],
                mask=m_ok[:, None],
                other=0.0,
            )
            lo = tl.load(lo_row + (g * 32 + kh)[None, :], mask=n_ok[:, None], other=0)
            hi = tl.load(hi_row + (g * 16 + kq)[None, :], mask=n_ok[:, None], other=0)
            l4 = tl.interleave(lo & 0xF, lo >> 4)
            h2 = tl.interleave(
                tl.interleave(hi & 0x3, (hi >> 4) & 0x3),
                tl.interleave((hi >> 2) & 0x3, hi >> 6),
            )
            q = ((l4.to(tl.int16) | (h2.to(tl.int16) << 4)) - 32).to(tl.bfloat16)
            sc = tl.load(
                s_ptr + offs_n * num_groups + g, mask=n_ok, other=0.0
            ).to(tl.float32)
            acc += tl.dot(x, tl.trans(q)) * sc[None, :]
        ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :]
        tl.store(ptrs, acc.to(tl.bfloat16), mask=m_ok[:, None] & n_ok[None, :])

    @triton.jit
    def _w8_gemv_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        N,
        K,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_ok = offs_n < N
        kk = tl.arange(0, BLOCK_K)
        w_row = w_ptr + offs_n[:, None] * K
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + kk
            k_ok = k_idx < K
            x = tl.load(x_ptr + k_idx, mask=k_ok, other=0.0).to(tl.float32)
            w = tl.load(
                w_row + k_idx[None, :],
                mask=n_ok[:, None] & k_ok[None, :],
                other=0,
            ).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        sc = tl.load(s_ptr + offs_n, mask=n_ok, other=0.0).to(tl.float32)
        tl.store(y_ptr + offs_n, (acc * sc).to(tl.bfloat16), mask=n_ok)

    @triton.jit
    def _w8_mm_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_ym,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_ok = offs_m < M
        n_ok = offs_n < N
        kk = tl.arange(0, BLOCK_K)
        w_row = w_ptr + offs_n[:, None] * K
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + kk
            k_ok = k_idx < K
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :],
                mask=m_ok[:, None] & k_ok[None, :],
                other=0.0,
            )
            w = tl.load(
                w_row + k_idx[None, :],
                mask=n_ok[:, None] & k_ok[None, :],
                other=0,
            ).to(tl.bfloat16)
            acc += tl.dot(x, tl.trans(w))
        sc = tl.load(s_ptr + offs_n, mask=n_ok, other=0.0).to(tl.float32)
        ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :]
        tl.store(
            ptrs, (acc * sc[None, :]).to(tl.bfloat16), mask=m_ok[:, None] & n_ok[None, :]
        )


def quantized_matmul(
    mode: str,
    x2: torch.Tensor,
    buffers: tuple[torch.Tensor, ...],
    out_features: int,
) -> torch.Tensor:
    """Compute x2 [M, K] @ W[N, K]^T in BF16 without materializing full BF16 W."""
    m_rows, in_features = x2.shape
    if not HAS_TRITON or x2.device.type != "cuda":
        if mode == "int4":
            w = unpack_int4_asym(buffers[0], buffers[1], buffers[2])
        elif mode == "int4_sym":
            w = unpack_int4_sym(buffers[0], buffers[1])
        elif mode == "int6":
            w = unpack_int6(buffers[0], buffers[1], buffers[2])
        elif mode == "int8":
            w = buffers[0].float() * buffers[1].float()[:, None]
        else:
            raise ValueError(f"Unsupported quant mode: {mode}")
        return F.linear(x2.float(), w).to(torch.bfloat16)

    y = torch.empty((m_rows, out_features), dtype=torch.bfloat16, device=x2.device)
    if m_rows == 1:
        x1 = x2[0]
        if in_features % 64 == 0:
            from sglang_omni.models.amphionlive.low_mem_cuda import get_cuda_gemv_ext

            ext = get_cuda_gemv_ext()
            if ext is not None:
                if mode in ("int4", "int4_sym"):
                    has_min = mode == "int4"
                    packed, scale = buffers[0], buffers[1]
                    mins = buffers[2] if has_min else scale
                    ext.w4_gemv_out(
                        x1, packed, scale, mins, y[0], out_features, in_features, has_min
                    )
                    return y
                elif mode == "int6":
                    lo, hi, scale = buffers
                    ext.w6_gemv_out(x1, lo, hi, scale, y[0], out_features, in_features)
                    return y
                elif mode == "int8":
                    qw, scale = buffers
                    ext.w8_gemv_out(x1, qw, scale, y[0], out_features, in_features)
                    return y
        if mode in ("int4", "int4_sym"):
            has_min = mode == "int4"
            packed, scale = buffers[0], buffers[1]
            mins = buffers[2] if has_min else scale
            bn = 32 if out_features >= 8192 else 16
            _w4a_gemv_kernel[(triton.cdiv(out_features, bn),)](
                x1,
                packed,
                scale,
                mins,
                y[0],
                out_features,
                in_features,
                BLOCK_N=bn,
                GROUPS_PER_STEP=2,
                HAS_MIN=has_min,
                num_warps=4,
                num_stages=2,
            )
        elif mode == "int6":
            lo, hi, scale = buffers
            bn = 16
            _w6_gemv_kernel[(triton.cdiv(out_features, bn),)](
                x1,
                lo,
                hi,
                scale,
                y[0],
                out_features,
                in_features,
                BLOCK_N=bn,
                num_warps=4,
                num_stages=2,
            )
        elif mode == "int8":
            qw, scale = buffers
            bn = 32 if out_features >= 4096 else 16
            _w8_gemv_kernel[(triton.cdiv(out_features, bn),)](
                x1,
                qw,
                scale,
                y[0],
                out_features,
                in_features,
                BLOCK_N=bn,
                BLOCK_K=128,
                num_warps=4,
                num_stages=2,
            )
        else:
            raise ValueError(f"Unsupported quant mode: {mode}")
        return y

    bm = 16 if m_rows <= 16 else 64
    bn = 32 if m_rows <= 16 else 64
    grid = (triton.cdiv(m_rows, bm), triton.cdiv(out_features, bn))
    if mode in ("int4", "int4_sym"):
        has_min = mode == "int4"
        packed, scale = buffers[0], buffers[1]
        mins = buffers[2] if has_min else scale
        _w4_mm_kernel[grid](
            x2,
            packed,
            scale,
            mins,
            y,
            m_rows,
            out_features,
            in_features,
            x2.stride(0),
            y.stride(0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            HAS_MIN=has_min,
            num_warps=4,
            num_stages=3,
        )
    elif mode == "int6":
        lo, hi, scale = buffers
        _w6_mm_kernel[grid](
            x2,
            lo,
            hi,
            scale,
            y,
            m_rows,
            out_features,
            in_features,
            x2.stride(0),
            y.stride(0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            num_warps=4,
            num_stages=3,
        )
    elif mode == "int8":
        qw, scale = buffers
        _w8_mm_kernel[grid](
            x2,
            qw,
            scale,
            y,
            m_rows,
            out_features,
            in_features,
            x2.stride(0),
            y.stride(0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=64,
            num_warps=4,
            num_stages=3,
        )
    else:
        raise ValueError(f"Unsupported quant mode: {mode}")
    return y


class QuantLinear(nn.Module):
    """Drop-in quantized replacement for nn.Linear (BF16 activations, FP32 accum)."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        mode: str,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        out_features, in_features = weight.shape
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = str(mode)
        target_device = weight.device if device is None else torch.device(device)
        w = weight.detach().to(device=target_device)
        if self.mode == "int8":
            qw, sc = quantize_int8(w)
            self.register_buffer("qweight", qw)
            self.register_buffer("scale", sc)
        elif self.mode == "int6":
            lo, hi, sc = quantize_int6(w)
            self.register_buffer("lo", lo)
            self.register_buffer("hi", hi)
            self.register_buffer("scale", sc)
        elif self.mode == "int4":
            packed, sc, mn = quantize_int4_asym(w)
            self.register_buffer("packed", packed)
            self.register_buffer("scale", sc)
            self.register_buffer("mins", mn)
        elif self.mode == "int4_sym":
            packed, sc = quantize_int4_sym(w)
            self.register_buffer("packed", packed)
            self.register_buffer("scale", sc)
        else:
            raise ValueError(f"Unsupported quant mode: {self.mode}")
        if bias is not None:
            self.register_buffer(
                "bias", bias.detach().to(device=target_device, dtype=torch.bfloat16)
            )
        else:
            self.bias = None
        del w

    def packed_buffers(self) -> tuple[torch.Tensor, ...]:
        if self.mode == "int8":
            return (self.qweight, self.scale)
        elif self.mode == "int6":
            return (self.lo, self.hi, self.scale)
        elif self.mode == "int4":
            return (self.packed, self.scale, self.mins)
        elif self.mode == "int4_sym":
            return (self.packed, self.scale)
        raise ValueError(f"Unsupported quant mode: {self.mode}")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        orig_shape = inputs.shape
        orig_dtype = inputs.dtype
        x2 = inputs.reshape(-1, self.in_features)
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        out = quantized_matmul(self.mode, x2, self.packed_buffers(), self.out_features)
        if self.bias is not None:
            out = out + self.bias
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out.reshape(*orig_shape[:-1], self.out_features)

    def dequantized(self) -> torch.Tensor:
        if self.mode == "int8":
            return self.qweight.float() * self.scale.float()[:, None]
        elif self.mode == "int6":
            return unpack_int6(self.lo, self.hi, self.scale)
        elif self.mode == "int4":
            return unpack_int4_asym(self.packed, self.scale, self.mins)
        elif self.mode == "int4_sym":
            return unpack_int4_sym(self.packed, self.scale)
        raise ValueError(f"Unsupported quant mode: {self.mode}")

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}"


def quantize_linear_tree(
    root: nn.Module,
    mode: str | Mapping[str, str],
    *,
    device: torch.device | str | None = None,
    skip_names: tuple[str, ...] = (),
    min_in_features: int = 64,
    min_out_features: int = 128,
) -> dict[str, int]:
    """Replace eligible nn.Linear modules in place with QuantLinear.

    Accepts either a single mode string ('int4', 'int4_sym', 'int6', 'int8', 'bf16')
    or a mapping {'default': mode, '<module_name>': mode}.
    """
    plan_default = mode if isinstance(mode, str) else str(mode.get("default", "bf16"))
    counts: dict[str, int] = {"bf16": 0, "int8": 0, "int6": 0, "int4": 0, "int4_sym": 0}
    targets: list[tuple[str, nn.Linear, str]] = []
    for name, module in root.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(skip in name for skip in skip_names):
            counts["bf16"] += 1
            continue
        selected = (
            plan_default if isinstance(mode, str) else str(mode.get(name, plan_default))
        )
        if selected == "bf16":
            counts["bf16"] += 1
            continue
        if module.in_features < min_in_features or module.out_features < min_out_features:
            counts["bf16"] += 1
            continue
        if selected in ("int4", "int4_sym", "int6") and module.in_features % GROUP_SIZE != 0:
            selected = "int8"
        targets.append((name, module, selected))

    for name, old_linear, selected in targets:
        parent_name, _, leaf = name.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        qmod = QuantLinear(
            old_linear.weight.data,
            old_linear.bias.data if old_linear.bias is not None else None,
            selected,
            device=device,
        )
        setattr(parent, leaf, qmod)
        old_linear.weight = None
        old_linear.bias = None
        counts[selected] = counts.get(selected, 0) + 1
    return counts


class CpuBackedEmbedding(nn.Module):
    """Stores an nn.Embedding table in host RAM and returns slices on output_device."""

    def __init__(
        self,
        embedding: nn.Embedding,
        *,
        output_device: torch.device | str,
        output_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(embedding.num_embeddings)
        self.embedding_dim = int(embedding.embedding_dim)
        self.padding_idx = embedding.padding_idx
        self.output_device = torch.device(output_device)
        resolved_dtype = (
            embedding.weight.dtype if output_dtype is None else output_dtype
        )
        self.output_dtype = resolved_dtype
        # Keep the real table strictly on CPU (not registered as GPU param).
        self.cpu_weight = embedding.weight.detach().to(
            device="cpu", dtype=resolved_dtype
        ).contiguous()
        self.register_buffer(
            "weight",
            torch.empty(0, dtype=resolved_dtype, device="cpu"),
            persistent=False,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
        rows = F.embedding(ids_cpu, self.cpu_weight, padding_idx=self.padding_idx)
        return rows.to(device=self.output_device, dtype=self.output_dtype)

    def offload_bytes(self) -> int:
        return int(self.cpu_weight.numel() * self.cpu_weight.element_size())


class _UpcastToFloat32(nn.Module):
    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight.float()


def store_bf16_upcast(
    module: nn.Module,
    *,
    skip: tuple[str, ...] = ("pre_encode",),
) -> int:
    """Store FP32 Linear/Conv1d/Conv2d weights as BF16 and upcast transiently per layer.

    Returns bytes saved. Keeps norms, biases, and skipped submodules in FP32.
    """
    saved_bytes = 0
    for name, sub in module.named_modules():
        if any(token in name for token in skip):
            continue
        if (
            isinstance(sub, (nn.Linear, nn.Conv1d, nn.Conv2d))
            and sub.weight.dtype == torch.float32
            and not parametrize.is_parametrized(sub, "weight")
        ):
            saved_bytes += int(sub.weight.numel() * 2)
            sub.weight.data = sub.weight.data.to(torch.bfloat16)
            parametrize.register_parametrization(
                sub, "weight", _UpcastToFloat32(), unsafe=True
            )
    return saved_bytes


def module_bytes(module: nn.Module) -> int:
    """Count unique CUDA tensor bytes owned by a module's parameters and buffers."""
    seen: set[int] = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor.numel() == 0 or tensor.device.type != "cuda":
            continue
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += int(tensor.numel() * tensor.element_size())
    return total


def format_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024**2):.1f} MiB"
