# SPDX-License-Identifier: Apache-2.0
"""Unit tests for low_mem quantization, CPU embeddings, and BF16-storage upcast."""

from __future__ import annotations

import torch
import torch.nn as nn

from sglang_omni.models.amphionlive.low_mem import (
    CpuBackedEmbedding,
    QuantLinear,
    quantize_linear_tree,
    store_bf16_upcast,
)


def test_quant_linear_cpu_roundtrip_modes() -> None:
    torch.manual_seed(0)
    linear = nn.Linear(128, 256, bias=True, dtype=torch.float32)
    x = torch.randn(5, 128, dtype=torch.bfloat16)
    ref = linear(x.float())
    for mode, max_rel in (
        ("int8", 0.03),
        ("int6", 0.05),
        ("int4", 0.14),
        ("int4_sym", 0.16),
    ):
        q = QuantLinear(linear.weight.data, linear.bias.data, mode)
        out = q(x).float()
        rel = float((out - ref).norm() / ref.norm())
        assert rel < max_rel, f"{mode}: rel={rel:.4f} >= {max_rel}"
        out1 = q(x[:1]).float()
        rel1 = float((out1 - ref[:1]).norm() / ref[:1].norm())
        assert rel1 < max_rel, f"{mode} M=1: rel={rel1:.4f} >= {max_rel}"


def test_cpu_backed_embedding() -> None:
    emb = nn.Embedding(1024, 64, dtype=torch.bfloat16)
    ref = emb(torch.tensor([[1, 5, 100]]))
    wrapped = CpuBackedEmbedding(emb, output_device="cpu", output_dtype=torch.bfloat16)
    got = wrapped(torch.tensor([[1, 5, 100]]))
    assert torch.equal(ref, got)
    assert wrapped.cpu_weight.device.type == "cpu"
    assert wrapped.offload_bytes() == 1024 * 64 * 2


def test_quantize_linear_tree_skips_tiny_and_named() -> None:
    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.Linear(128, 32),  # tiny out_features -> kept bf16
        nn.Linear(128, 256),
    )
    counts = quantize_linear_tree(
        model, "int4", skip_names=("2",), min_in_features=64, min_out_features=128
    )
    assert isinstance(model[0], QuantLinear)
    assert isinstance(model[1], nn.Linear)
    assert isinstance(model[2], nn.Linear)
    assert counts["int4"] == 1
    assert counts["bf16"] == 2


def test_store_bf16_upcast_skips_pre_encode() -> None:
    class Dummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pre_encode = nn.Conv2d(1, 4, kernel_size=3)
            self.body = nn.Linear(64, 64)

    m = Dummy()
    x = torch.randn(2, 64)
    ref = m.body(x)
    saved = store_bf16_upcast(m, skip=("pre_encode",))
    assert saved == 64 * 64 * 2
    assert m.pre_encode.weight.dtype == torch.float32
    got = m.body(x)
    rel = float((got - ref).norm() / ref.norm())
    assert rel < 0.01
