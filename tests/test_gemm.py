from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import neon_kernels as nk
from neon_kernels.isa import Architecture
from neon_kernels.torch_ops import _should_pack_flat_a
from helpers import assert_close_output, quantize_weight_tile128


# -----------------------------------------------------------------------------
# Pure-CPU Analytic Aliasing Model & CPU / Validation Tests
# -----------------------------------------------------------------------------

def test_should_pack_flat_a_analytic_model(monkeypatch):
    monkeypatch.setattr("neon_kernels.torch_ops.detect_architecture", lambda _d: Architecture.GFX1200)
    # m < 256 never pays for packing
    assert _should_pack_flat_a(128, 4096, 8192, 2, torch.device("cuda")) is False
    # Power-of-two aliasing stride (K=8192 BF16 -> 16384 B, D=1, alpha=0.20) packs for wide N
    assert _should_pack_flat_a(512, 4096, 8192, 2, torch.device("cuda")) is True
    # Non-aliasing stride (K=3072 BF16 -> 6144 B, D=8, alpha=0.01) stays flat for moderate N
    assert _should_pack_flat_a(512, 3072, 3072, 2, torch.device("cuda")) is False
    # GFX1201 has double MALL half (32 MiB vs 16 MiB), shifting the ridge crossover for large M
    monkeypatch.setattr("neon_kernels.torch_ops.detect_architecture", lambda _d: Architecture.GFX1201)
    assert _should_pack_flat_a(2048, 2048, 8192, 2, torch.device("cuda")) is True


def test_bf16_linear_cpu_fallback_and_autograd():
    torch.manual_seed(0)
    x = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(128, 128, dtype=torch.bfloat16)
    bias = torch.randn(128, dtype=torch.bfloat16)
    weight_tiled = nk.pack_tile128(weight, 64)

    out = nk.linear(x, weight_tiled, bias, out_features=128, activation="gelu")
    expected = F.gelu(F.linear(x, weight, bias), approximate="tanh")
    assert torch.allclose(out, expected, atol=2e-2, rtol=2e-2)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# -----------------------------------------------------------------------------
# GPU BF16 Linear
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize(
    ("m", "n", "k", "use_bias", "activation", "use_residual", "use_gate", "pre_tiled_x", "out_tiled"),
    [
        (256, 256, 256, False, "none", False, False, False, False),
        (256, 512, 1152, True, "none", False, False, False, False),   # flat non-aliasing
        (256, 512, 2048, True, "gelu", False, False, False, False),   # aliasing auto-pack
        (256, 512, 512, True, "silu", False, False, False, False),
        (256, 512, 512, False, "none", True, True, False, False),     # residual + gate
        (256, 512, 512, False, "none", True, False, False, False),    # residual with gate=None
        (256, 256, 256, True, "none", False, False, True, True),      # 4D tiled x -> tiled output
        (77, 300, 256, True, "none", False, False, False, False),     # unaligned M & N
        (77, 2048, 1024, False, "none", False, False, False, False),  # flat-A V# OOB + group_n=True
        (512, 256, 256, False, "none", False, False, False, False),   # group_n=False
        (16, 256, 256, True, "none", False, False, False, False),     # M < 64 fallback
    ],
)
def test_bf16_linear_matrix(
    m: int,
    n: int,
    k: int,
    use_bias: bool,
    activation: str,
    use_residual: bool,
    use_gate: bool,
    pre_tiled_x: bool,
    out_tiled: bool,
):
    torch.manual_seed(1)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.5
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.1 if use_bias else None
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * 0.2 if use_residual else None
    gate = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.5 if use_gate else None

    weight_tiled = nk.pack_tile128(weight, 64)
    x_input = nk.pack_tile128(x, 64) if pre_tiled_x else x
    out = nk.linear(
        x_input,
        weight_tiled,
        bias,
        m=m if pre_tiled_x else None,
        out_features=n,
        activation=activation,  # type: ignore[arg-type]
        residual=residual,
        gate=gate,
        out_tiled=out_tiled,
    )
    if out_tiled:
        out = nk.unpack_tile128(out, m, n)

    expected = F.linear(x.float(), weight.float(), bias.float() if bias is not None else None)
    if activation == "gelu":
        expected = F.gelu(expected, approximate="tanh")
    elif activation == "silu":
        expected = F.silu(expected)
    if residual is not None:
        expected = residual.float() + (gate.float() * expected if gate is not None else expected)
    assert_close_output(out, expected, minimum_cosine=0.9995, label=f"bf16_linear({m}x{n}x{k})")


@pytest.mark.gpu
def test_bf16_linear_empty_and_autograd_fallback():
    weight_tiled = nk.pack_tile128(torch.randn(256, 256, device="cuda", dtype=torch.bfloat16), 64)
    empty_x = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    assert nk.linear(empty_x, weight_tiled, out_features=256).shape == (0, 256)

    x_grad = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = nk.linear(x_grad, weight_tiled, out_features=256)
    y.sum().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()


# -----------------------------------------------------------------------------
# GPU Quantized Linear (INT8 / FP8, Epilogues, Scale Modes, OOB, Validation)
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mode", "scalar_scale_a", "m", "n", "k", "output_dtype", "out_tiled", "use_residual", "use_gate"),
    [
        ("int8", False, 135, 300, 256, "bf16", False, True, True),        # OOB + residual + gate
        ("int8", False, 135, 300, 256, "bf16", True, False, False),       # OOB + tile128 output
        ("int8", False, 256, 256, 256, "bf16", False, True, False),       # residual with gate=None
        ("int8", True, 256, 256, 256, "bf16", False, False, False),       # INT8 scalar_col
        ("fp8", True, 256, 512, 256, "bf16", False, False, False),        # FP8 scalar_col + group_n=True
        ("fp8", False, 512, 256, 256, "bf16", False, False, False),       # FP8 row_col + group_n=False
        ("int8", False, 256, 256, 256, "int8", False, False, False),      # flat INT8 output
        ("int8", False, 256, 256, 256, "fp8_hadamard64", False, False, False),  # flat FP8 Hadamard output
    ],
)
def test_quantized_linear_modes_and_epilogues(
    mode: str,
    scalar_scale_a: bool,
    m: int,
    n: int,
    k: int,
    output_dtype: str,
    out_tiled: bool,
    use_residual: bool,
    use_gate: bool,
):
    torch.manual_seed(2)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.2
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.1
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * 0.2 if use_residual else None
    gate = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.5 if use_gate else None

    if mode == "int8":
        if scalar_scale_a:
            scale_a_value = float(x.float().abs().amax().clamp_min(1e-6).item() / 127.0)
            a_tiled = nk.pack_tile128((x.float() / scale_a_value).round().clamp(-127, 127).to(torch.int8), 128)
            scale_a: torch.Tensor | float = scale_a_value
            a_dequantized = nk.unpack_tile128(a_tiled, m, k).float() * scale_a_value
        else:
            a_tiled, scale_a_tensor = nk.quantize_int8(x, rotate=False)
            scale_a = scale_a_tensor[:m]
            a_dequantized = nk.unpack_tile128(a_tiled, m, k).float() * scale_a_tensor[:m, None]
    else:
        if scalar_scale_a:
            scale_a_value = 0.05
            a_tiled = nk.pack_tile128((x.float() / scale_a_value).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), 128)
            scale_a = scale_a_value
            a_dequantized = nk.unpack_tile128(a_tiled, m, k).float() * scale_a_value
        else:
            scale_a_tensor = x.float().abs().amax(dim=1).clamp_min(1e-6) / 448.0
            a_tiled = nk.pack_tile128(
                (x.float() / scale_a_tensor[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), 128
            )
            scale_a = scale_a_tensor
            a_dequantized = nk.unpack_tile128(a_tiled, m, k).float() * scale_a_tensor[:, None]

    weight_tiled, scale_b = quantize_weight_tile128(weight, mode=mode, hadamard=False)
    w_dequantized = nk.unpack_tile128(weight_tiled, n, k).float() * scale_b[:, None]

    inverse_scale_out = 10.0 if output_dtype in ("int8", "fp8_hadamard64") else 1.0
    out = nk.quantized_linear(
        a_tiled,
        weight_tiled,
        scale_a,
        scale_b,
        m=m,
        n=n,
        bias=bias,
        residual=residual,
        gate=gate,
        out_tiled=out_tiled,
        output_dtype=output_dtype,  # type: ignore[arg-type]
        inverse_scale_out=inverse_scale_out,
    )

    expected = a_dequantized @ w_dequantized.T + bias.float()
    if residual is not None:
        expected = residual.float() + (gate.float() * expected if gate is not None else expected)

    if output_dtype == "int8":
        assert out.dtype == torch.int8
        actual = out.float() / inverse_scale_out
        assert_close_output(actual, expected, minimum_cosine=0.995, label="quantized_linear_int8_out")
    elif output_dtype == "fp8_hadamard64":
        assert out.dtype == torch.float8_e4m3fn
        actual = out.float() / inverse_scale_out
        assert_close_output(actual, nk.hadamard64_transform(expected), minimum_cosine=0.99, label="quantized_linear_fp8_flat")
    else:
        if out_tiled:
            out = nk.unpack_tile128(out, m, n)
        assert_close_output(out, expected, minimum_cosine=0.998, label=f"quantized_linear_{mode}")


@pytest.mark.gpu
def test_quantized_convrot_mlp_chain():
    torch.manual_seed(2)
    m, dimension, hidden = 256, 2048, 2048
    x = torch.randn(m, dimension, device="cuda", dtype=torch.bfloat16) * 0.5
    w1 = torch.randn(hidden, dimension, device="cuda", dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(dimension, hidden, device="cuda", dtype=torch.bfloat16) * 0.1

    w1_tiled, scale_w1 = quantize_weight_tile128(w1, mode="int8", hadamard=True)
    w2_tiled, scale_w2 = quantize_weight_tile128(w2, mode="fp8", hadamard=True)

    a1_tiled, scale_a1 = nk.quantize_int8(x)
    fp8_scale = 0.05
    hidden_fp8 = nk.quantized_linear(
        a1_tiled,
        w1_tiled,
        scale_a1,
        scale_w1,
        activation="gelu",
        out_tiled=True,
        output_dtype="fp8_hadamard64",
        inverse_scale_out=1.0 / fp8_scale,
    )
    out = nk.quantized_linear(hidden_fp8, w2_tiled, fp8_scale, scale_w2)
    expected = F.linear(F.gelu(F.linear(x.float(), w1.float()), approximate="tanh"), w2.float())
    assert_close_output(out, expected, minimum_cosine=0.998, label="convrot_mlp_chain")


@pytest.mark.gpu
def test_quantized_linear_empty_and_validation_errors():
    empty_a = torch.empty((1, 0, 128, 128), device="cuda", dtype=torch.int8)
    empty_b = torch.empty((1, 0, 128, 128), device="cuda", dtype=torch.int8)
    zero_out = nk.quantized_linear(
        empty_a,
        empty_b,
        torch.ones(128, device="cuda", dtype=torch.float32),
        torch.ones(128, device="cuda", dtype=torch.float32),
        m=128,
        n=128,
    )
    assert zero_out.shape == (128, 128) and torch.equal(zero_out, torch.zeros_like(zero_out))

    # Unsupported BF16 dtype
    with pytest.raises(ValueError, match="int8 or float8_e4m3fn"):
        nk.quantized_linear(
            torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16),
            1.0,
            torch.ones(128, device="cuda"),
        )

    # Mismatched a/b dtypes
    with pytest.raises(ValueError, match="matching input and weight dtypes"):
        nk.quantized_linear(
            torch.zeros(1, 2, 128, 128, device="cuda", dtype=torch.int8),
            torch.zeros(1, 2, 128, 128, device="cuda", dtype=torch.float8_e4m3fn),
            1.0,
            torch.ones(128, device="cuda"),
        )

    # Wrong gate length
    with pytest.raises(ValueError, match="gate"):
        nk.quantized_linear(
            torch.zeros(1, 2, 128, 128, device="cuda", dtype=torch.int8),
            torch.zeros(1, 2, 128, 128, device="cuda", dtype=torch.int8),
            1.0,
            torch.ones(128, device="cuda"),
            residual=torch.zeros(128, 128, device="cuda", dtype=torch.bfloat16),
            gate=torch.zeros(64, device="cuda", dtype=torch.bfloat16),
        )
