from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import neon_kernels as nk
from helpers import assert_close_output, make_rope_frequencies, reference_qknorm_rope_attention


# -----------------------------------------------------------------------------
# Unified 4D (BHSD & BSHD) and 3D Attention Matrix
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["flash2", "sage2", "auto"])
@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
@pytest.mark.parametrize(
    ("batch", "heads_q", "heads_kv", "length_q", "length_kv", "head_dimension", "causal"),
    [
        (2, 8, 8, 512, 512, 128, False),
        (2, 8, 8, 512, 512, 64, True),
        (2, 16, 4, 300, 300, 128, True),    # batched GQA + tail_q + tail_kv + causal
        (1, 8, 8, 300, 77, 128, False),     # cross-attention
        (1, 8, 8, 1056, 1056, 128, False),  # swizzle_heads=False + tail_q=True + tail_kv=False
    ],
)
def test_attention_4d_matrix(
    backend: str,
    layout: str,
    batch: int,
    heads_q: int,
    heads_kv: int,
    length_q: int,
    length_kv: int,
    head_dimension: int,
    causal: bool,
):
    torch.manual_seed(3)
    if layout == "bshd":
        q = torch.randn(batch, length_q, heads_q, head_dimension, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        k = torch.randn(batch, length_kv, heads_kv, head_dimension, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        v = torch.randn(batch, length_kv, heads_kv, head_dimension, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        assert not q.is_contiguous() and q.transpose(1, 2).is_contiguous()
    else:
        q = torch.randn(batch, heads_q, length_q, head_dimension, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(batch, heads_kv, length_kv, head_dimension, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(batch, heads_kv, length_kv, head_dimension, device="cuda", dtype=torch.bfloat16)

    out = nk.attention(q, k, v, backend=backend, is_causal=causal, enable_gqa=(heads_q != heads_kv))  # type: ignore[arg-type]
    if layout == "bshd":
        assert out.transpose(1, 2).is_contiguous()
    expected = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=causal, enable_gqa=(heads_q != heads_kv)
    )
    minimum_cosine = 0.999 if backend == "sage2" else 0.9998
    assert_close_output(
        out,
        expected,
        minimum_cosine=minimum_cosine,
        label=f"{backend}/{layout}({batch},{heads_q}/{heads_kv},{length_q},{length_kv},D={head_dimension},causal={causal})",
    )


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["flash2", "sage2"])
@pytest.mark.parametrize("head_dimension", [64, 128])
def test_attention_3d_and_out_tiled(backend: str, head_dimension: int):
    torch.manual_seed(4)
    heads, length = 8, 256
    q = torch.randn(heads, length, head_dimension, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(heads, length, head_dimension, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(heads, length, head_dimension, device="cuda", dtype=torch.bfloat16)

    out_flat = nk.attention(q, k, v, backend=backend)  # type: ignore[arg-type]
    out_tiled = nk.attention(q, k, v, backend=backend, out_tiled=True)  # type: ignore[arg-type]
    assert out_tiled.ndim == 4 and out_tiled.shape[2] == 128
    unpacked = nk.unpack_tile128(out_tiled, length, heads * head_dimension)

    expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    expected_2d = expected.transpose(0, 1).reshape(length, heads * head_dimension)
    minimum_cosine = 0.999 if backend == "sage2" else 0.9998
    assert_close_output(out_flat, expected, minimum_cosine=minimum_cosine, label=f"{backend}_3d_flat")
    assert_close_output(unpacked, expected_2d, minimum_cosine=minimum_cosine, label=f"{backend}_3d_tiled")


@pytest.mark.gpu
def test_attention_head_dimension_padding_fallback_and_edge_cases():
    torch.manual_seed(5)
    # Zero-padded non-{64, 128} head dimensions (D=48 -> 64, D=80 -> 128) and D=192 PyTorch fallback
    for head_dimension in (48, 80, 192):
        q = torch.randn(1, 8, 256, head_dimension, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 8, 256, head_dimension, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 8, 256, head_dimension, device="cuda", dtype=torch.bfloat16)
        expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
        for backend, minimum_cosine in (("flash2", 0.9998), ("sage2", 0.999)):
            out = nk.attention(q, k, v, backend=backend)  # type: ignore[arg-type]
            assert_close_output(out, expected, minimum_cosine=minimum_cosine, label=f"{backend}_D={head_dimension}")

    # Explicit scale=0.0 must yield uniform mean of V (not default 1/sqrt(D))
    q0 = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.bfloat16)
    v0 = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.bfloat16)
    out_zero = nk.flash_attention(q0, k0, v0, scale=0.0)
    expected_zero = v0.float().mean(dim=-2, keepdim=True).expand_as(v0)
    assert_close_output(out_zero, expected_zero, minimum_cosine=0.9999, label="scale=0.0")

    # Zero-copy BSHD with fused-QKV strided V = qkv.chunk(3, dim=-1) (MOSS-Image / Flux pattern)
    qkv = torch.randn(1, 300, 3 * 1024, device="cuda", dtype=torch.bfloat16)
    q_raw, k_raw, v_strided = qkv.chunk(3, dim=-1)
    q_bhsd = q_raw.contiguous().reshape(1, 300, 8, 128).transpose(1, 2)
    k_bhsd = k_raw.contiguous().reshape(1, 300, 8, 128).transpose(1, 2)
    v_bhsd = v_strided.reshape(1, 300, 8, 128).transpose(1, 2)
    expected_strided = F.scaled_dot_product_attention(q_bhsd.float(), k_bhsd.float(), v_bhsd.float())
    out_strided = nk.flash_attention(q_bhsd, k_bhsd, v_bhsd)
    assert_close_output(out_strided, expected_strided, minimum_cosine=0.9998, label="bshd_strided_v")

    # Invalid out_tiled configurations must raise ValueError
    with pytest.raises(ValueError, match="out_tiled"):
        nk.attention(
            torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.bfloat16),
            out_tiled=True,
        )
    with pytest.raises(ValueError, match="out_tiled"):
        nk.attention(
            torch.randn(1, 4, 100, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 4, 100, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 4, 100, 64, device="cuda", dtype=torch.bfloat16),
            out_tiled=True,
        )


# -----------------------------------------------------------------------------
# Fused QK-Norm + RoPE + SageAttention-2
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("split_half", [True, False])
@pytest.mark.parametrize(
    ("batch", "heads_q", "heads_kv", "length", "head_dimension", "causal", "batched_frequencies"),
    [
        (1, 16, 16, 512, 128, False, False),
        (2, 8, 8, 512, 64, True, False),
        (2, 16, 4, 300, 128, False, False),
        (2, 4, 4, 256, 128, False, True),  # batched frequencies_cis with S_max > Sq
    ],
)
def test_qknorm_rope_sage2(
    split_half: bool,
    batch: int,
    heads_q: int,
    heads_kv: int,
    length: int,
    head_dimension: int,
    causal: bool,
    batched_frequencies: bool,
):
    torch.manual_seed(6)
    q = torch.randn(batch, length, heads_q, head_dimension, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, length, heads_kv, head_dimension, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(batch, length, heads_kv, head_dimension, device="cuda", dtype=torch.bfloat16)
    q_weight = torch.randn(head_dimension, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    k_weight = torch.randn(head_dimension, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    frequencies = make_rope_frequencies(
        length + 128 if batched_frequencies else length,
        head_dimension,
        q.device,
        batch=batch if batched_frequencies else None,
    )
    out = torch.ops.neon.sage_attention_4d_bshd_qknorm_rope.default(
        q, k, v, frequencies, q_weight, k_weight, 1e-6, split_half, causal, None
    )
    expected = reference_qknorm_rope_attention(
        q, k, v, frequencies, q_weight, k_weight, epsilon=1e-6, split_half=split_half, is_causal=causal
    )
    assert_close_output(
        out,
        expected,
        minimum_cosine=0.999,
        label=f"qknorm_rope_sage2(split={split_half},D={head_dimension},causal={causal},batched={batched_frequencies})",
    )


@pytest.mark.gpu
def test_qknorm_rope_sage2_validation_errors():
    q = torch.randn(1, 256, 4, 128, device="cuda", dtype=torch.bfloat16)
    k_short = torch.randn(1, 128, 4, 128, device="cuda", dtype=torch.bfloat16)
    v_short = torch.randn(1, 128, 4, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    frequencies = make_rope_frequencies(256, 128, q.device)

    with pytest.raises(ValueError, match="Sq == Skv"):
        torch.ops.neon.sage_attention_4d_bshd_qknorm_rope.default(
            q, k_short, v_short, frequencies, weight, weight, 1e-6, True, False, None
        )
    with pytest.raises(ValueError, match="norm weights"):
        torch.ops.neon.sage_attention_4d_bshd_qknorm_rope.default(
            q, q, q, frequencies, torch.ones(64, device="cuda", dtype=torch.bfloat16), weight, 1e-6, True, False, None
        )
    with pytest.raises(ValueError, match="sequence length"):
        short_frequencies = make_rope_frequencies(64, 128, q.device)
        torch.ops.neon.sage_attention_4d_bshd_qknorm_rope.default(
            q, q, q, short_frequencies, weight, weight, 1e-6, True, False, None
        )
