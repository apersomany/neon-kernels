from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import neon_kernels as nk
from helpers import assert_close_output, reference_rmsnorm


# -----------------------------------------------------------------------------
# Pure-CPU Tile128 Fallback & Hadamard64 Properties
# -----------------------------------------------------------------------------

def test_tile128_cpu_fallback_and_validation():
    torch.manual_seed(0)
    for rows, columns, dtype, tile_bytes in [
        (64, 128, torch.bfloat16, 64),
        (37, 90, torch.bfloat16, 64),
        (73, 140, torch.int8, 128),
    ]:
        x = (
            torch.randint(-120, 120, (rows, columns), dtype=dtype)
            if dtype == torch.int8
            else torch.randn(rows, columns, dtype=dtype)
        )
        packed = nk.pack_tile128(x, tile_bytes)
        assert packed.ndim == 4 and packed.shape[2] == 128
        unpacked = nk.unpack_tile128(packed, rows, columns)
        assert torch.equal(unpacked, x)

    with pytest.raises(ValueError, match="2D"):
        nk.pack_tile128(torch.randn(2, 4, 8))
    with pytest.raises(ValueError, match="4D"):
        nk.unpack_tile128(torch.randn(8, 8))


def test_hadamard64_transform_is_orthogonal_involution():
    torch.manual_seed(1)
    x = torch.randn(4, 128, dtype=torch.float32)
    transformed = nk.hadamard64_transform(x)
    # H_64 is symmetric orthogonal: H_64 @ H_64 = I and preserves L2 norm
    assert torch.allclose(nk.hadamard64_transform(transformed), x, atol=1e-5, rtol=1e-5)
    assert torch.allclose(transformed.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)

    with pytest.raises(ValueError, match="divisible by 64"):
        nk.hadamard64_transform(torch.randn(4, 72))


# -----------------------------------------------------------------------------
# GPU Tile128 Pack / Unpack
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize(
    ("rows", "columns", "dtype", "tile_bytes"),
    [
        (256, 256, torch.bfloat16, 64),
        (77, 192, torch.bfloat16, 64),
        (65, 134, torch.bfloat16, 64),   # k_bytes % 16 != 0 pad/slice path
        (256, 256, torch.int8, 128),
        (135, 300, torch.int8, 128),
        (65, 133, torch.int8, 128),      # k_bytes % 16 != 0 for INT8
        (0, 128, torch.bfloat16, 64),    # empty rows guard
    ],
)
def test_tile128_pack_unpack_gpu(rows: int, columns: int, dtype: torch.dtype, tile_bytes: int):
    torch.manual_seed(0)
    if dtype == torch.int8:
        x = torch.randint(-120, 120, (rows, columns), device="cuda", dtype=dtype)
    else:
        x = torch.randn(rows, columns, device="cuda", dtype=dtype)
    packed = nk.pack_tile128(x, tile_bytes)
    unpacked = nk.unpack_tile128(packed, rows, columns)
    assert torch.equal(unpacked, x)


# -----------------------------------------------------------------------------
# GPU Quantize INT8 (+ Hadamard64 + RMSNorm / LayerNorm + adaLN)
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("hidden", [2048, 3072, 8192, 12288, 14336])
@pytest.mark.parametrize("rotate", [True, False])
def test_quantize_int8_chunk_counts_and_fallback(hidden: int, rotate: bool):
    torch.manual_seed(2)
    rows = 135
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
    quantized_tiled, scale = nk.quantize_int8(x, rotate=rotate)
    # Tail rows beyond `rows` inside the 128-row tile must be zero-padded
    padded_rows = ((rows + 127) // 128) * 128
    unpacked_full = nk.unpack_tile128(quantized_tiled, padded_rows, hidden)
    assert torch.equal(unpacked_full[rows:], torch.zeros_like(unpacked_full[rows:]))

    dequantized = unpacked_full[:rows].float() * scale[:rows, None]
    expected = nk.hadamard64_transform(x) if rotate else x.float()
    assert_close_output(dequantized, expected, minimum_cosine=0.9995, label=f"quantize_int8(k={hidden},rot={rotate})")


@pytest.mark.gpu
@pytest.mark.parametrize("hidden", [2048, 3072])
@pytest.mark.parametrize(
    ("layernorm", "use_weight", "use_scale", "use_shift", "non_contiguous"),
    [
        (True, False, True, True, False),
        (False, True, False, False, False),
        (False, True, True, False, False),  # scale-only adaLN
        (False, True, True, True, True),    # non-contiguous weight/scale/shift regression
    ],
)
def test_quantize_int8_fused_normalization_variants(
    hidden: int,
    layernorm: bool,
    use_weight: bool,
    use_scale: bool,
    use_shift: bool,
    non_contiguous: bool,
):
    torch.manual_seed(3)
    rows = 135 if non_contiguous else 256
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 1.5 + 0.7

    def make_vector(offset: float) -> torch.Tensor:
        if non_contiguous:
            return (torch.randn(hidden, 2, device="cuda", dtype=torch.bfloat16) * 0.2 + offset)[:, 0]
        return torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.2 + offset

    weight = make_vector(1.0) if use_weight else None
    scale = make_vector(0.0) if use_scale else None
    shift = make_vector(0.0) if use_shift else None
    if non_contiguous:
        assert weight is not None and not weight.is_contiguous()
        assert scale is not None and not scale.is_contiguous()
        assert shift is not None and not shift.is_contiguous()

    epsilon = 1e-6 if layernorm or use_scale else 1e-5
    quantized_tiled, row_scale = nk.quantize_int8(
        x, weight, scale, shift, rotate=True, layernorm=layernorm, epsilon=epsilon
    )
    dequantized = nk.unpack_tile128(quantized_tiled, rows, hidden).float() * row_scale[:rows, None]

    if layernorm:
        normalized = F.layer_norm(x.float(), [hidden], eps=epsilon)
        if weight is not None:
            normalized = normalized * weight.float()
    else:
        normalized = reference_rmsnorm(x, weight, epsilon=epsilon)
    if scale is not None:
        normalized = normalized * (1.0 + scale.float())
    if shift is not None:
        normalized = normalized + shift.float()
    expected = nk.hadamard64_transform(normalized)
    assert_close_output(dequantized, expected, minimum_cosine=0.9995, label="fused_norm_quantize_int8")


# -----------------------------------------------------------------------------
# GPU Gated Activation + Quantize INT8 (SwiGLU / GeGLU)
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize(
    ("activation", "hidden", "rotate", "shared_stride"),
    [
        ("silu", 8192, True, True),
        ("silu", 14336, True, True),
        ("silu", 18432, True, True),     # streaming fallback (> 16384)
        ("gelu", 10240, True, True),
        ("silu", 2048, False, True),     # rotate=False
        ("gelu", 2048, True, False),     # independent contiguous gate & up tensors
    ],
)
def test_gated_quantize_int8(activation: str, hidden: int, rotate: bool, shared_stride: bool):
    torch.manual_seed(4)
    rows = 128
    if shared_stride:
        gate_up = torch.randn(rows, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 0.5
        gate, up = gate_up.chunk(2, dim=-1)
    else:
        gate = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
        up = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.5

    quantized_tiled, scale = nk.gated_quantize_int8(gate, up, activation=activation, rotate=rotate)
    dequantized = nk.unpack_tile128(quantized_tiled, rows, hidden).float() * scale[:rows, None]
    activated = F.silu(gate.float()) if activation == "silu" else F.gelu(gate.float(), approximate="tanh")
    expected = nk.hadamard64_transform(activated * up.float()) if rotate else (activated * up.float())
    assert_close_output(dequantized, expected, minimum_cosine=0.9995, label=f"gated_{activation}_{hidden}")


@pytest.mark.gpu
def test_gated_quantize_int8_empty_rows():
    empty = torch.empty((0, 512), device="cuda", dtype=torch.bfloat16)
    quantized_tiled, scale = nk.gated_quantize_int8(empty, empty, activation="silu", rotate=True)
    assert quantized_tiled.shape[0] == 0 and scale.shape[0] == 0
