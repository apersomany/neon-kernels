from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

from .isa import Architecture
from .kernels import (
    AttentionConfiguration,
    GemmConfiguration,
    build_attention_kernel,
    build_gated_quantize_int8_kernel,
    build_gemm_kernel,
    build_quantize_int8_kernel,
    build_sage_k_mean_kernel,
    build_sage_quantize_qk_kernel,
    build_sage_quantize_v_maximum_kernel,
    build_sage_quantize_v_pack_kernel,
    build_tile128_pack_kernel,
)
from .runtime import detect_architecture, get_runtime

LOG2_E = 1.4426950408889634
# Capture original PyTorch SDPA at import time so fallback paths never recurse through sdpa_context()
_ORIGINAL_SDPA = F.scaled_dot_product_attention


def is_rdna4_available(device: torch.device | int | None = None) -> bool:
    return detect_architecture(device) is not None


def hadamard64_transform(x: torch.Tensor) -> torch.Tensor:
    """Orthogonal 64x64 Regular Hadamard transform H_64 = H_4 (x) H_4 (x) H_4 along last dimension."""
    shape = x.shape
    if shape[-1] % 64 != 0:
        raise ValueError(f"hadamard64_transform requires last dimension divisible by 64, got {shape[-1]}")
    h = x.float().reshape(*shape[:-1], shape[-1] // 64, 4, 4, 4)
    h = 0.5 * h.sum(dim=-3, keepdim=True) - h
    h = 0.5 * h.sum(dim=-2, keepdim=True) - h
    h = 0.5 * h.sum(dim=-1, keepdim=True) - h
    return h.reshape(shape)


def _should_pack_flat_a(m: int, n: int, k: int, element_bytes: int, device: torch.device) -> bool:
    """
    Analytic RDNA 4 stride-aliasing + roofline model (zero runtime probes).
    On gfx1200, GL2/MALL bank hashing covers addr[13:8] (16 banks, 256 B tags, period W = 16384 B;
    see https://github.com/apersomany/rdna-4-cache-indexing).
    Active L2 bank diversity D(S) = 2^max(0, 14 - v2(S)) (capped at 16) determines flat-A slowdown
    alpha(D); packing A pays off iff alpha(D) * N > ridge = (element_bytes * F_eff) / BW_pack.
    """
    if m < 256:
        return False
    stride_bytes = k * element_bytes
    trailing_zeros = (stride_bytes & -stride_bytes).bit_length() - 1
    bucket_diversity = 1 << max(0, 14 - trailing_zeros)
    if bucket_diversity == 1:
        aliasing_fraction = 0.20
    elif bucket_diversity == 2:
        aliasing_fraction = 0.03
    else:
        aliasing_fraction = 0.01
    architecture = detect_architecture(device)
    mall_half_bytes = (32 if architecture is Architecture.GFX1201 else 16) * 1024 * 1024
    ridge = 187.0 if (m * stride_bytes <= mall_half_bytes) else 373.0
    return (aliasing_fraction * n) > ridge


def _pack_tile128_fallback(x: torch.Tensor, tile_bytes: int) -> torch.Tensor:
    rows, columns = x.shape
    element_bytes = x.element_size()
    tile_columns = tile_bytes // element_bytes
    padded_rows = ((rows + 127) // 128) * 128
    padded_columns = ((columns + tile_columns - 1) // tile_columns) * tile_columns
    padded = x
    if padded_rows != rows or padded_columns != columns:
        padded = F.pad(x, (0, padded_columns - columns, 0, padded_rows - rows))
    return (
        padded.reshape(padded_rows // 128, 128, padded_columns // tile_columns, tile_columns)
        .permute(0, 2, 1, 3)
        .contiguous()
    )


def _unpack_tile128_fallback(x: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    full_rows = x.shape[0] * 128
    full_columns = x.shape[1] * x.shape[3]
    flat = x.permute(0, 2, 1, 3).reshape(full_rows, full_columns)
    if rows == full_rows and columns == full_columns:
        return flat.contiguous()
    return flat[:rows, :columns].contiguous()


# -----------------------------------------------------------------------------
# Tile128 Pack / Unpack Custom Ops
# -----------------------------------------------------------------------------

@torch.library.custom_op("neon::tile128_pack", mutates_args=())
def _tile128_pack_operation(x: torch.Tensor, tile_bytes: int) -> torch.Tensor:
    x = x.contiguous()
    rows, columns = x.shape
    element_bytes = x.element_size()
    k_bytes = columns * element_bytes
    if k_bytes % 16 != 0:
        pad_elements = (16 - (k_bytes % 16)) // element_bytes
        x = F.pad(x, (0, pad_elements))
        k_bytes = x.shape[1] * element_bytes

    padded_rows = ((rows + 127) // 128) * 128
    padded_k_bytes = ((k_bytes + tile_bytes - 1) // tile_bytes) * tile_bytes
    output = torch.empty(
        (padded_rows // 128, padded_k_bytes // tile_bytes, 128, tile_bytes // element_bytes),
        device=x.device,
        dtype=x.dtype,
    )
    if rows == 0 or columns == 0:
        return output
    runtime = get_runtime()
    compiled = runtime.get_or_compile(
        ("tile128_pack", tile_bytes, False),
        lambda: build_tile128_pack_kernel(tile_bytes, unpack=False),
        x.device.index,
    )
    grid = ((padded_k_bytes + 255) // 256, padded_rows // 64, 1)
    runtime.launch(compiled, grid, x.data_ptr(), output.data_ptr(), rows, k_bytes, padded_k_bytes)
    return output


@_tile128_pack_operation.register_fake
def _(x: torch.Tensor, tile_bytes: int) -> torch.Tensor:
    rows, columns = x.shape
    element_bytes = x.element_size()
    padded_rows = ((rows + 127) // 128) * 128
    padded_k_bytes = ((columns * element_bytes + tile_bytes - 1) // tile_bytes) * tile_bytes
    return torch.empty(
        (padded_rows // 128, padded_k_bytes // tile_bytes, 128, tile_bytes // element_bytes),
        device=x.device,
        dtype=x.dtype,
    )


@torch.library.custom_op("neon::tile128_unpack", mutates_args=())
def _tile128_unpack_operation(x: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    x = x.contiguous()
    element_bytes = x.element_size()
    tile_bytes = x.shape[3] * element_bytes
    k_bytes = columns * element_bytes
    aligned_k_bytes = ((k_bytes + 15) // 16) * 16
    aligned_columns = aligned_k_bytes // element_bytes
    padded_k_bytes = x.shape[1] * tile_bytes
    output = torch.empty((rows, aligned_columns), device=x.device, dtype=x.dtype)
    if rows == 0 or columns == 0:
        return output[:, :columns].contiguous() if aligned_columns != columns else output
    runtime = get_runtime()
    compiled = runtime.get_or_compile(
        ("tile128_pack", tile_bytes, True),
        lambda: build_tile128_pack_kernel(tile_bytes, unpack=True),
        x.device.index,
    )
    grid = ((padded_k_bytes + 255) // 256, x.shape[0] * 2, 1)
    runtime.launch(compiled, grid, x.data_ptr(), output.data_ptr(), rows, aligned_k_bytes, padded_k_bytes)
    return output[:, :columns].contiguous() if aligned_columns != columns else output


@_tile128_unpack_operation.register_fake
def _(x: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    return torch.empty((rows, columns), device=x.device, dtype=x.dtype)


def pack_tile128(x: torch.Tensor, tile_bytes: int | None = None) -> torch.Tensor:
    """Pack [Rows, Columns] into LayoutTile128<tile_bytes> (zero-pads partial edges if unaligned)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(x.shape)}")
    element_bytes = x.element_size()
    if tile_bytes is None:
        tile_bytes = 64 if element_bytes == 2 else 128
    if not is_rdna4_available(x.device):
        return _pack_tile128_fallback(x, tile_bytes)
    rows, columns = x.shape
    k_bytes = columns * element_bytes
    # Under torch.compile, pure PyTorch permute fuses into adjacent Inductor ops (0-27 us)
    if torch.compiler.is_compiling() and (rows % 128 == 0) and (k_bytes % tile_bytes == 0):
        tile_columns = tile_bytes // element_bytes
        return x.view(rows // 128, 128, columns // tile_columns, tile_columns).permute(0, 2, 1, 3).contiguous()
    return _tile128_pack_operation(x, tile_bytes)


def unpack_tile128(x: torch.Tensor, rows: int | None = None, columns: int | None = None) -> torch.Tensor:
    """Unpack LayoutTile128 [bm, bk, 128, tile_columns] -> [rows, columns]."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D LayoutTile128 tensor, got shape {tuple(x.shape)}")
    full_rows = x.shape[0] * 128
    full_columns = x.shape[1] * x.shape[3]
    target_rows = full_rows if rows is None else rows
    target_columns = full_columns if columns is None else columns
    if not is_rdna4_available(x.device):
        return _unpack_tile128_fallback(x, target_rows, target_columns)
    if torch.compiler.is_compiling() and target_rows == full_rows and target_columns == full_columns:
        return x.permute(0, 2, 1, 3).reshape(full_rows, full_columns)
    return _tile128_unpack_operation(x, target_rows, target_columns)


# -----------------------------------------------------------------------------
# Unified GEMM Custom Op
# -----------------------------------------------------------------------------

def _allocate_gemm_output(
    m: int,
    n: int,
    output_layout: str,
    output_dtype: str,
    device: torch.device,
) -> torch.Tensor:
    torch_out_dtype = (
        torch.bfloat16
        if output_dtype == "bf16"
        else (torch.float8_e4m3fn if output_dtype == "fp8_hadamard64" else torch.int8)
    )
    if output_layout == "tile128":
        tile_bytes = 64 if output_dtype == "bf16" else 128
        element_bytes = 2 if output_dtype == "bf16" else 1
        grid_m = (m + 127) // 128
        grid_n = (n + 127) // 128
        return torch.empty(
            (grid_m, (grid_n * 128 * element_bytes) // tile_bytes, 128, tile_bytes // element_bytes),
            device=device,
            dtype=torch_out_dtype,
        )
    return torch.empty((m, n), device=device, dtype=torch_out_dtype)


@torch.library.custom_op("neon::gemm", mutates_args=())
def _gemm_operation(
    a: torch.Tensor,
    b_tiled: torch.Tensor,
    m: int,
    n: int,
    k: int,
    dtype: str,
    a_layout: str,
    output_layout: str,
    output_dtype: str,
    scale_mode: str,
    activation: str,
    scale_a: torch.Tensor | None = None,
    scale_a_scalar: float = 1.0,
    scale_b: torch.Tensor | None = None,
    inverse_scale_out: float = 1.0,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    if m == 0 or n == 0 or k == 0:
        output = _allocate_gemm_output(m, n, output_layout, output_dtype, a.device)
        if m > 0 and n > 0 and k == 0:
            output.zero_()
        return output

    if output_layout == "flat":
        if output_dtype == "bf16" and (n % 2 != 0):
            raise ValueError(f"Flat BF16 GEMM requires n % 2 == 0, got n={n}")
        if output_dtype == "int8" and (n % 4 != 0):
            raise ValueError(f"Flat INT8 GEMM requires n % 4 == 0, got n={n}")
        if output_dtype == "fp8_hadamard64" and (n % 64 != 0):
            raise ValueError(f"Flat FP8 Hadamard64 GEMM requires n % 64 == 0, got n={n}")
    elif output_dtype == "fp8_hadamard64" and (n % 64 != 0):
        raise ValueError(f"FP8 Hadamard64 GEMM requires n % 64 == 0, got n={n}")

    a = a.contiguous()
    b_tiled = b_tiled.contiguous()
    if scale_a is not None:
        scale_a = scale_a.to(dtype=torch.float32).contiguous()
    if scale_b is not None:
        scale_b = scale_b.to(dtype=torch.float32).contiguous()
    if bias is not None:
        bias = bias.to(dtype=torch.bfloat16).contiguous()
    if residual is not None:
        residual = residual.to(dtype=torch.bfloat16).contiguous()
    if gate is not None:
        if gate.numel() != n:
            raise ValueError(f"GEMM gate must have {n} elements, got {gate.numel()}")
        gate = gate.to(dtype=torch.bfloat16).contiguous()

    grid_m = (m + 127) // 128
    grid_n = (n + 127) // 128
    group_n = grid_m < grid_n
    bounds_check = (m % 128 != 0) or (n % 128 != 0)

    configuration = GemmConfiguration(
        dtype=dtype,  # type: ignore[arg-type]
        a_layout=a_layout,  # type: ignore[arg-type]
        output_layout=output_layout,  # type: ignore[arg-type]
        output_dtype=output_dtype,  # type: ignore[arg-type]
        scale_mode=scale_mode,  # type: ignore[arg-type]
        bias=(bias is not None),
        activation=activation,  # type: ignore[arg-type]
        residual_gate=(residual is not None),
        group_n=group_n,
        bounds_check=bounds_check,
    )
    c = _allocate_gemm_output(m, n, output_layout, output_dtype, a.device)

    values: list[int | float] = [a.data_ptr(), b_tiled.data_ptr(), c.data_ptr()]
    if scale_mode == "row_col":
        if scale_a is None or scale_b is None:
            raise ValueError("row_col scale_mode requires both scale_a and scale_b")
        values.extend([scale_a.data_ptr(), scale_b.data_ptr()])
    elif scale_mode == "scalar_col":
        if scale_b is None:
            raise ValueError("scalar_col scale_mode requires scale_b")
        values.extend([float(scale_a_scalar), scale_b.data_ptr()])
    if output_dtype in ("int8", "fp8_hadamard64"):
        values.append(float(inverse_scale_out))
    if bias is not None:
        values.append(bias.data_ptr())
    if residual is not None:
        values.extend([residual.data_ptr(), gate.data_ptr() if gate is not None else 0])
    values.extend([m, n, k, grid_m, grid_n])

    runtime = get_runtime()
    compiled = runtime.get_or_compile(
        configuration,
        lambda: build_gemm_kernel(configuration),
        a.device.index,
    )
    grid = (grid_m * 4, (grid_n + 3) // 4, 1) if group_n else (grid_n * 4, (grid_m + 3) // 4, 1)
    runtime.launch(compiled, grid, *values)
    return c


@_gemm_operation.register_fake
def _(
    a: torch.Tensor,
    b_tiled: torch.Tensor,
    m: int,
    n: int,
    k: int,
    dtype: str,
    a_layout: str,
    output_layout: str,
    output_dtype: str,
    scale_mode: str,
    activation: str,
    scale_a: torch.Tensor | None = None,
    scale_a_scalar: float = 1.0,
    scale_b: torch.Tensor | None = None,
    inverse_scale_out: float = 1.0,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    return _allocate_gemm_output(m, n, output_layout, output_dtype, a.device)


def _linear_fallback(
    x_2d: torch.Tensor,
    weight_tiled: torch.Tensor,
    bias: torch.Tensor | None,
    n: int,
    k: int,
    activation: str,
    residual: torch.Tensor | None,
    gate: torch.Tensor | None,
    out_tiled: bool,
) -> torch.Tensor:
    weight_flat = unpack_tile128(weight_tiled, n, k).to(device=x_2d.device, dtype=x_2d.dtype)
    bias_cast = bias.to(device=x_2d.device, dtype=x_2d.dtype) if bias is not None else None
    out = F.linear(x_2d, weight_flat, bias_cast)
    if activation == "gelu":
        out = F.gelu(out, approximate="tanh")
    elif activation == "silu":
        out = F.silu(out)
    if residual is not None:
        residual_2d = residual.reshape(-1, n).to(device=out.device, dtype=out.dtype)
        out = residual_2d + (gate.to(device=out.device, dtype=out.dtype) * out if gate is not None else out)
    return pack_tile128(out, 64) if out_tiled else out


def _needs_autograd(*tensors: torch.Tensor | None) -> bool:
    return torch.is_grad_enabled() and any(tensor is not None and tensor.requires_grad for tensor in tensors)


def linear(
    x: torch.Tensor,
    weight_tiled: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    m: int | None = None,
    out_features: int | None = None,
    activation: Literal["none", "gelu", "silu"] = "none",
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    out_tiled: bool = False,
) -> torch.Tensor:
    """
    BF16 linear y = x @ weight^T (+ bias, activation, residual+gate).
    Accepts either flat [..., K] or pre-tiled [bm, bk, 128, 32] BF16 input x,
    and LayoutTile128<64> weight_tiled [bn, bk, 128, 32].
    """
    requires_grad = _needs_autograd(x, weight_tiled, bias, residual, gate)
    if x.ndim == 4:
        rows = x.shape[0] * 128 if m is None else m
        k = x.shape[1] * 32
        n = out_features if out_features is not None else weight_tiled.shape[0] * 128
        if (
            requires_grad
            or not is_rdna4_available(x.device)
            or x.dtype != torch.bfloat16
            or rows == 0
            or n == 0
            or k == 0
            or (not out_tiled and n % 2 != 0)
            or (out_tiled and (rows % 128 != 0 or n % 128 != 0))
        ):
            x_2d = unpack_tile128(x, rows, k)
            return _linear_fallback(x_2d, weight_tiled, bias, n, k, activation, residual, gate, out_tiled)
        residual_2d = residual.reshape(-1, n) if residual is not None else None
        return _gemm_operation(
            x,
            weight_tiled,
            rows,
            n,
            k,
            "bf16",
            "tile128",
            "tile128" if out_tiled else "flat",
            "bf16",
            "none",
            activation,
            bias=bias,
            residual=residual_2d,
            gate=gate,
        )

    lead_shape = x.shape[:-1]
    k = x.shape[-1]
    x_2d = x.reshape(-1, k)
    rows = x_2d.shape[0]
    n = out_features if out_features is not None else weight_tiled.shape[0] * 128
    padded_k = weight_tiled.shape[1] * 32

    if (
        requires_grad
        or not is_rdna4_available(x.device)
        or x.dtype != torch.bfloat16
        or rows < 64
        or k == 0
        or n == 0
        or n % 2 != 0
        or (out_tiled and (rows % 128 != 0 or n % 128 != 0))
    ):
        out = _linear_fallback(x_2d, weight_tiled, bias, n, k, activation, residual, gate, out_tiled)
        return out if out_tiled else out.reshape(*lead_shape, n)

    needs_pack = (k != padded_k) or (k % 32 != 0) or _should_pack_flat_a(rows, n, k, 2, x.device)
    a_in = pack_tile128(x_2d, 64) if needs_pack else x_2d
    a_layout = "tile128" if needs_pack else "flat"
    k_run = padded_k if needs_pack else k

    residual_2d = residual.reshape(-1, n) if residual is not None else None
    out = _gemm_operation(
        a_in,
        weight_tiled,
        rows,
        n,
        k_run,
        "bf16",
        a_layout,
        "tile128" if out_tiled else "flat",
        "bf16",
        "none",
        activation,
        bias=bias,
        residual=residual_2d,
        gate=gate,
    )
    return out if out_tiled else out.reshape(*lead_shape, n)


def quantized_linear(
    a_tiled: torch.Tensor,
    b_tiled: torch.Tensor,
    scale_a: torch.Tensor | float,
    scale_b: torch.Tensor,
    *,
    m: int | None = None,
    n: int | None = None,
    bias: torch.Tensor | None = None,
    activation: Literal["none", "gelu", "silu"] = "none",
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    out_tiled: bool = False,
    output_dtype: Literal["bf16", "int8", "fp8_hadamard64"] = "bf16",
    inverse_scale_out: float = 1.0,
) -> torch.Tensor:
    """INT8 or FP8 E4M3 tiled GEMM with optional fused bias, activation, Hadamard64+FP8, or residual_gate."""
    if a_tiled.dtype == torch.int8:
        dtype = "int8"
    elif a_tiled.dtype == torch.float8_e4m3fn:
        dtype = "fp8"
    else:
        raise ValueError(f"quantized_linear expects int8 or float8_e4m3fn inputs, got {a_tiled.dtype}")
    if b_tiled.dtype != a_tiled.dtype:
        raise ValueError(
            f"quantized_linear expects matching input and weight dtypes, got {a_tiled.dtype} and {b_tiled.dtype}"
        )
    rows = m if m is not None else a_tiled.shape[0] * 128
    columns = n if n is not None else b_tiled.shape[0] * 128
    k = a_tiled.shape[1] * 128
    if isinstance(scale_a, torch.Tensor):
        scale_mode = "row_col"
        scale_a_tensor: torch.Tensor | None = scale_a
        scale_a_scalar = 1.0
    else:
        scale_mode = "scalar_col"
        scale_a_tensor = None
        scale_a_scalar = float(scale_a)

    return _gemm_operation(
        a_tiled,
        b_tiled,
        rows,
        columns,
        k,
        dtype,
        "tile128",
        "tile128" if out_tiled else "flat",
        output_dtype,
        scale_mode,
        activation,
        scale_a=scale_a_tensor,
        scale_a_scalar=scale_a_scalar,
        scale_b=scale_b,
        inverse_scale_out=inverse_scale_out,
        bias=bias,
        residual=residual,
        gate=gate,
    )


# -----------------------------------------------------------------------------
# Fused Wave-Local Hadamard64 + Per-Row INT8 + LayoutTile128<128>
# -----------------------------------------------------------------------------

def _allocate_tile128_int8_buffers(
    rows: int,
    hidden: int,
    device: torch.device,
    *,
    initialize_tail: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    padded_rows = ((rows + 127) // 128) * 128
    out_q = torch.empty((padded_rows // 128, hidden // 128, 128, 128), device=device, dtype=torch.int8)
    out_scale = torch.empty((padded_rows,), device=device, dtype=torch.float32)
    if initialize_tail and rows > 0 and padded_rows != rows:
        out_q[-1, :, rows % 128 :, :].zero_()
        out_scale[rows:].fill_(1.0)
    return out_q, out_scale


@torch.library.custom_op("neon::quantize_int8", mutates_args=())
def quantize_int8(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    rotate: bool = True,
    layernorm: bool = False,
    epsilon: float = 1e-6,
    rmsnorm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.to(dtype=torch.bfloat16).contiguous()
    rows, hidden = x.shape
    if hidden % 128 != 0:
        raise ValueError(f"hidden dimension must be a multiple of 128, got {hidden}")
    out_q, out_scale = _allocate_tile128_int8_buffers(rows, hidden, x.device, initialize_tail=True)
    if rows == 0:
        return out_q, out_scale

    weight_contiguous = weight.to(dtype=torch.bfloat16).contiguous() if weight is not None else None
    scale_contiguous = scale.to(dtype=torch.bfloat16).contiguous() if scale is not None else None
    shift_contiguous = shift.to(dtype=torch.bfloat16).contiguous() if (scale is not None and shift is not None) else None

    use_layernorm = bool(layernorm)
    use_rmsnorm = (not use_layernorm) and (bool(rmsnorm) or (weight_contiguous is not None))
    has_norm_weight = weight_contiguous is not None
    use_adaln = scale_contiguous is not None
    use_adaln_shift = use_adaln and (shift_contiguous is not None)
    chunks = (hidden + 2047) // 2048
    chunk_count = chunks if chunks <= 6 else 0

    runtime = get_runtime()
    compiled = runtime.get_or_compile(
        ("quantize_int8", use_rmsnorm, use_layernorm, has_norm_weight, use_adaln, use_adaln_shift, rotate, chunk_count),
        lambda: build_quantize_int8_kernel(
            use_rmsnorm=use_rmsnorm,
            use_layernorm=use_layernorm,
            has_norm_weight=has_norm_weight,
            use_adaln=use_adaln,
            use_adaln_shift=use_adaln_shift,
            use_hadamard=rotate,
            chunk_count=chunk_count,
        ),
        x.device.index,
    )
    values: list[int | float] = [x.data_ptr()]
    if weight_contiguous is not None:
        values.append(weight_contiguous.data_ptr())
    if scale_contiguous is not None:
        values.append(scale_contiguous.data_ptr())
        if shift_contiguous is not None:
            values.append(shift_contiguous.data_ptr())
    values.extend([out_q.data_ptr(), out_scale.data_ptr(), hidden, 1.0 / hidden])
    if use_rmsnorm or use_layernorm:
        values.append(float(epsilon))
    runtime.launch(compiled, (rows, 1, 1), *values)
    return out_q, out_scale


@quantize_int8.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    rotate: bool = True,
    layernorm: bool = False,
    epsilon: float = 1e-6,
    rmsnorm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = x.shape
    return _allocate_tile128_int8_buffers(rows, hidden, x.device, initialize_tail=False)


@torch.library.custom_op("neon::gated_quantize_int8", mutates_args=())
def gated_quantize_int8(
    gate: torch.Tensor,
    up: torch.Tensor,
    activation: str = "silu",
    rotate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if gate.dtype != torch.bfloat16:
        gate = gate.to(dtype=torch.bfloat16)
    if up.dtype != torch.bfloat16:
        up = up.to(dtype=torch.bfloat16)
    rows, hidden = gate.shape
    if tuple(up.shape) != (rows, hidden) or hidden % 128 != 0:
        raise ValueError(
            f"Expected gate and up with matching shape (rows, hidden) where hidden % 128 == 0, "
            f"got {tuple(gate.shape)} and {tuple(up.shape)}"
        )
    out_q, out_scale = _allocate_tile128_int8_buffers(rows, hidden, gate.device, initialize_tail=True)
    if rows == 0:
        return out_q, out_scale

    # Zero-copy strided path when gate & up share row stride (e.g., gate_up.chunk(2, dim=-1))
    if gate.stride(1) == 1 and up.stride(1) == 1 and gate.stride(0) == up.stride(0) and gate.stride(0) >= hidden:
        row_stride_bytes = gate.stride(0) * 2
    else:
        gate = gate.contiguous()
        up = up.contiguous()
        row_stride_bytes = hidden * 2

    chunks = (hidden + 2047) // 2048
    chunk_count = chunks if chunks <= 8 else 0
    runtime = get_runtime()
    compiled = runtime.get_or_compile(
        ("gated_quantize_int8", activation, rotate, chunk_count),
        lambda: build_gated_quantize_int8_kernel(
            activation=activation, use_hadamard=rotate, chunk_count=chunk_count
        ),
        gate.device.index,
    )
    runtime.launch(
        compiled,
        (rows, 1, 1),
        gate.data_ptr(),
        up.data_ptr(),
        out_q.data_ptr(),
        out_scale.data_ptr(),
        hidden,
        row_stride_bytes,
    )
    return out_q, out_scale


@gated_quantize_int8.register_fake
def _(
    gate: torch.Tensor,
    up: torch.Tensor,
    activation: str = "silu",
    rotate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = gate.shape
    return _allocate_tile128_int8_buffers(rows, hidden, gate.device, initialize_tail=False)


# -----------------------------------------------------------------------------
# FlashAttention-2 (BF16) and SageAttention-2 (INT8 QK^T + FP8 PV) Custom Ops
# -----------------------------------------------------------------------------

def _allocate_attention_output(
    heads_q: int,
    length_q: int,
    head_dimension: int,
    out_tiled: bool,
    device: torch.device,
) -> torch.Tensor:
    if out_tiled:
        return torch.empty(
            (length_q // 128, heads_q * (head_dimension // 32), 128, 32),
            device=device,
            dtype=torch.bfloat16,
        )
    return torch.empty((heads_q, length_q, head_dimension), device=device, dtype=torch.bfloat16)


def _resolve_scale_log2e(scale: float | None, head_dimension: int) -> float:
    effective_scale = (1.0 / math.sqrt(head_dimension)) if scale is None else float(scale)
    return effective_scale * LOG2_E


def _gqa_magic(heads_q: int, heads_kv: int) -> int:
    group_size = heads_q // heads_kv
    if group_size < 2 or heads_q % heads_kv != 0:
        raise ValueError(f"Invalid GQA head counts: heads_q={heads_q}, heads_kv={heads_kv}")
    return ((1 << 32) + group_size - 1) // group_size


def _quantize_sage_v(
    v: torch.Tensor,
    *,
    batch: int,
    heads_kv: int,
    length_kv: int,
    head_dimension: int,
    in_bshd: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    runtime = get_runtime()
    device_index = v.device.index
    flat_heads_kv = batch * heads_kv if in_bshd else heads_kv
    splits = min(8, max(1, (length_kv + 255) // 256))
    chunk = (length_kv + splits - 1) // splits
    sv_maximum = torch.zeros((flat_heads_kv, head_dimension), device=v.device, dtype=torch.float32)
    sv = torch.empty((flat_heads_kv, head_dimension), device=v.device, dtype=torch.float32)
    v_fp8 = torch.empty((flat_heads_kv, length_kv, head_dimension), device=v.device, dtype=torch.float8_e4m3fn)

    compiled_v_maximum = runtime.get_or_compile(
        ("sage_v_maximum", head_dimension, in_bshd),
        lambda: build_sage_quantize_v_maximum_kernel(head_dimension, in_bshd=in_bshd),
        device_index,
    )
    maximum_arguments: list[int] = [v.data_ptr(), sv_maximum.data_ptr(), length_kv, chunk]
    if in_bshd:
        maximum_arguments.append(heads_kv)
    maximum_grid = (heads_kv, splits, batch) if in_bshd else (splits, heads_kv, 1)
    runtime.launch(compiled_v_maximum, maximum_grid, *maximum_arguments)

    rows_per_v_pack_workgroup = 64 if head_dimension == 128 else 128
    compiled_v_pack = runtime.get_or_compile(
        ("sage_v_pack", head_dimension, in_bshd),
        lambda: build_sage_quantize_v_pack_kernel(head_dimension, in_bshd=in_bshd),
        device_index,
    )
    pack_arguments: list[int] = [v.data_ptr(), sv_maximum.data_ptr(), sv.data_ptr(), v_fp8.data_ptr(), length_kv]
    if in_bshd:
        pack_arguments.append(heads_kv)
    v_pack_blocks = (length_kv + rows_per_v_pack_workgroup - 1) // rows_per_v_pack_workgroup
    pack_grid = (heads_kv, v_pack_blocks, batch) if in_bshd else (v_pack_blocks, heads_kv, 1)
    runtime.launch(compiled_v_pack, pack_grid, *pack_arguments)
    return v_fp8, sv


def _launch_sage_attention_kernel(
    q_i8: torch.Tensor,
    k_i8: torch.Tensor,
    v_fp8: torch.Tensor,
    sq: torch.Tensor,
    sk: torch.Tensor,
    sv: torch.Tensor,
    *,
    batch: int,
    heads_q: int,
    heads_kv: int,
    length_q: int,
    length_kv: int,
    head_dimension: int,
    is_causal: bool,
    out_tiled: bool,
    out_bshd: bool,
) -> torch.Tensor:
    gqa = heads_q != heads_kv
    configuration = AttentionConfiguration(
        mode="sage2",
        head_dimension=head_dimension,  # type: ignore[arg-type]
        causal=is_causal,
        gqa=gqa,
        out_tiled=out_tiled,
        swizzle_heads=(length_kv < 1024),
        tail_q=(length_q % 256 != 0),
        tail_kv=(length_kv % 32 != 0),
        in_bshd=False,
        out_bshd=out_bshd,
    )
    output = (
        torch.empty((batch, length_q, heads_q, head_dimension), device=q_i8.device, dtype=torch.bfloat16)
        if out_bshd
        else _allocate_attention_output(heads_q, length_q, head_dimension, out_tiled, q_i8.device)
    )
    runtime = get_runtime()
    compiled = runtime.get_or_compile(
        configuration,
        lambda: build_attention_kernel(configuration),
        q_i8.device.index,
    )
    values: list[int] = [
        q_i8.data_ptr(),
        k_i8.data_ptr(),
        v_fp8.data_ptr(),
        sq.data_ptr(),
        sk.data_ptr(),
        sv.data_ptr(),
        output.data_ptr(),
        length_q,
        length_kv,
        heads_q,
    ]
    if out_bshd:
        values.append(heads_kv)
    if gqa:
        values.append(_gqa_magic(heads_q, heads_kv))
    q_blocks = (length_q + 255) // 256
    grid_z = batch if out_bshd else 1
    grid = (heads_q, q_blocks, grid_z) if configuration.swizzle_heads else (q_blocks, heads_q, grid_z)
    runtime.launch(compiled, grid, *values)
    return output


def _is_valid_frequencies_shape(
    shape: tuple[int, ...],
    batch: int,
    length_q: int,
    head_dimension: int,
) -> bool:
    half_dimension = head_dimension // 2
    if len(shape) < 4 or tuple(shape[-3:]) != (half_dimension, 2, 2):
        return False
    leading = tuple(shape[:-3])
    if len(leading) == 1:
        sequence_length = leading[0]
    elif len(leading) == 2:
        batch_extent, sequence_length = leading
        if batch_extent not in (1, batch):
            return False
    elif len(leading) == 3:
        batch_extent, axis1, axis2 = leading
        if batch_extent not in (1, batch) or (axis1 != 1 and axis2 != 1):
            return False
        sequence_length = axis2 if axis1 == 1 else axis1
    else:
        return False
    return isinstance(sequence_length, int) and sequence_length >= length_q


def _normalize_frequencies_cis(
    frequencies_cis: torch.Tensor,
    batch: int,
    length_q: int,
    head_dimension: int,
) -> tuple[torch.Tensor, int]:
    half_dimension = head_dimension // 2
    if frequencies_cis.ndim < 4 or tuple(frequencies_cis.shape[-3:]) != (half_dimension, 2, 2):
        raise ValueError(
            f"Expected frequencies_cis trailing shape ({half_dimension}, 2, 2), got {tuple(frequencies_cis.shape)}"
        )
    leading = tuple(frequencies_cis.shape[:-3])
    if len(leading) == 1:
        sequence_length = leading[0]
        per_batch = False
    elif len(leading) == 2:
        batch_extent, sequence_length = leading
        if batch_extent == 1:
            per_batch = False
        elif batch_extent == batch:
            per_batch = batch > 1
        else:
            raise ValueError(f"Incompatible frequencies_cis leading shape {leading} for batch={batch}")
    elif len(leading) == 3:
        batch_extent, axis1, axis2 = leading
        if batch_extent not in (1, batch):
            raise ValueError(f"Incompatible frequencies_cis leading shape {leading} for batch={batch}")
        if axis1 == 1:
            sequence_length = axis2
        elif axis2 == 1:
            sequence_length = axis1
        else:
            raise ValueError(f"Expected singleton head axis in frequencies_cis shape {tuple(frequencies_cis.shape)}")
        per_batch = (batch_extent == batch) and (batch > 1)
    else:
        raise ValueError(f"Unsupported frequencies_cis rank {frequencies_cis.ndim}: {tuple(frequencies_cis.shape)}")

    if sequence_length < length_q:
        raise ValueError(f"frequencies_cis sequence length {sequence_length} < query length {length_q}")

    frequencies = frequencies_cis.to(dtype=torch.float32)
    if per_batch:
        frequencies = frequencies.reshape(batch, sequence_length, half_dimension, 2, 2)[:, :length_q].contiguous()
        return frequencies, length_q * half_dimension * 16
    frequencies = frequencies.reshape(sequence_length, half_dimension, 2, 2)[:length_q].contiguous()
    return frequencies, 0


def _launch_flash_attention_kernel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    batch: int,
    heads_q: int,
    heads_kv: int,
    length_q: int,
    length_kv: int,
    head_dimension: int,
    is_causal: bool,
    scale: float | None,
    out_tiled: bool,
    in_bshd: bool,
) -> torch.Tensor:
    gqa = heads_q != heads_kv
    configuration = AttentionConfiguration(
        mode="bf16",
        head_dimension=head_dimension,  # type: ignore[arg-type]
        causal=is_causal,
        gqa=gqa,
        out_tiled=out_tiled,
        swizzle_heads=(length_kv < 1024),
        tail_q=(length_q % 256 != 0),
        tail_kv=(length_kv % 32 != 0),
        in_bshd=in_bshd,
        out_bshd=in_bshd,
    )
    output = (
        torch.empty((batch, length_q, heads_q, head_dimension), device=q.device, dtype=torch.bfloat16)
        if in_bshd
        else _allocate_attention_output(heads_q, length_q, head_dimension, out_tiled, q.device)
    )
    runtime = get_runtime()
    compiled = runtime.get_or_compile(
        configuration,
        lambda: build_attention_kernel(configuration),
        q.device.index,
    )
    values: list[int | float] = [
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        output.data_ptr(),
        length_q,
        length_kv,
        _resolve_scale_log2e(scale, head_dimension),
        heads_q,
    ]
    if in_bshd:
        values.append(heads_kv)
    if gqa:
        values.append(_gqa_magic(heads_q, heads_kv))
    q_blocks = (length_q + 255) // 256
    grid_z = batch if in_bshd else 1
    grid = (heads_q, q_blocks, grid_z) if configuration.swizzle_heads else (q_blocks, heads_q, grid_z)
    runtime.launch(compiled, grid, *values)
    return output


def _quantize_sage_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    batch: int,
    heads_q: int,
    heads_kv: int,
    length_q: int,
    length_kv: int,
    head_dimension: int,
    scale_log2e: float,
    in_bshd: bool,
    frequencies: torch.Tensor | None = None,
    frequencies_batch_stride_bytes: int = 0,
    q_weight: torch.Tensor | None = None,
    k_weight: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    split_half: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    runtime = get_runtime()
    device_index = q.device.index
    with_rmsnorm_rope = frequencies is not None
    flat_heads_q = batch * heads_q if in_bshd else heads_q
    flat_heads_kv = batch * heads_kv if in_bshd else heads_kv
    q_blocks = (length_q + 31) // 32
    kv_blocks = (length_kv + 31) // 32

    q_i8 = torch.empty((flat_heads_q, length_q, head_dimension), device=q.device, dtype=torch.int8)
    sq = torch.empty((flat_heads_q, length_q), device=q.device, dtype=torch.float32)
    q_key = (
        ("sage_qknorm_rope_q", head_dimension, split_half, in_bshd)
        if with_rmsnorm_rope
        else ("sage_quantize_q", head_dimension, in_bshd)
    )
    compiled_q = runtime.get_or_compile(
        q_key,
        lambda: build_sage_quantize_qk_kernel(
            head_dimension, is_key=False, in_bshd=in_bshd, with_rmsnorm_rope=with_rmsnorm_rope, split_half=split_half
        ),
        device_index,
    )
    q_values: list[int | float] = [q.data_ptr()]
    if with_rmsnorm_rope:
        assert frequencies is not None and q_weight is not None
        q_values.extend([frequencies.data_ptr(), q_weight.data_ptr()])
    q_values.extend([q_i8.data_ptr(), sq.data_ptr(), length_q, scale_log2e])
    if with_rmsnorm_rope:
        q_values.extend([float(epsilon), frequencies_batch_stride_bytes])
    if in_bshd:
        q_values.append(heads_q)
    q_grid = (heads_q, q_blocks, batch) if in_bshd else (q_blocks, heads_q, 1)
    runtime.launch(compiled_q, q_grid, *q_values)

    if with_rmsnorm_rope:
        assert frequencies is not None and k_weight is not None
        splits = min(8, max(1, (length_kv + 255) // 256))
        chunk = (length_kv + splits - 1) // splits
        k_partials = torch.empty((splits, flat_heads_kv, head_dimension), device=k.device, dtype=torch.float32)
        compiled_k_mean = runtime.get_or_compile(
            ("sage_k_mean", head_dimension, split_half, in_bshd),
            lambda: build_sage_k_mean_kernel(head_dimension, split_half=split_half, in_bshd=in_bshd),
            device_index,
        )
        mean_values: list[int | float] = [
            k.data_ptr(),
            frequencies.data_ptr(),
            k_weight.data_ptr(),
            k_partials.data_ptr(),
            length_kv,
            chunk,
            flat_heads_kv,
            float(epsilon),
            frequencies_batch_stride_bytes,
        ]
        if in_bshd:
            mean_values.append(heads_kv)
        mean_grid = (heads_kv, splits, batch) if in_bshd else (splits, heads_kv, 1)
        runtime.launch(compiled_k_mean, mean_grid, *mean_values)
        k_mean = (k_partials.sum(dim=0) * (1.0 / length_kv)).contiguous()
    else:
        k_mean = k.mean(dim=1, dtype=torch.float32).contiguous()

    k_i8 = torch.empty((flat_heads_kv, length_kv, head_dimension), device=k.device, dtype=torch.int8)
    sk = torch.empty((flat_heads_kv, kv_blocks), device=k.device, dtype=torch.float32)
    k_key = (
        ("sage_qknorm_rope_k", head_dimension, split_half, in_bshd)
        if with_rmsnorm_rope
        else ("sage_quantize_k", head_dimension, in_bshd)
    )
    compiled_k = runtime.get_or_compile(
        k_key,
        lambda: build_sage_quantize_qk_kernel(
            head_dimension, is_key=True, in_bshd=in_bshd, with_rmsnorm_rope=with_rmsnorm_rope, split_half=split_half
        ),
        device_index,
    )
    k_values: list[int | float] = [k.data_ptr()]
    if with_rmsnorm_rope:
        assert frequencies is not None and k_weight is not None
        k_values.extend([frequencies.data_ptr(), k_weight.data_ptr()])
    k_values.extend([k_i8.data_ptr(), sk.data_ptr(), k_mean.data_ptr(), length_kv, 1.0])
    if with_rmsnorm_rope:
        k_values.extend([float(epsilon), frequencies_batch_stride_bytes])
    if in_bshd:
        k_values.append(heads_kv)
    k_grid = (heads_kv, kv_blocks, batch) if in_bshd else (kv_blocks, heads_kv, 1)
    runtime.launch(compiled_k, k_grid, *k_values)
    return q_i8, k_i8, sq, sk


@torch.library.custom_op("neon::flash_attention_3d", mutates_args=())
def _flash_attention_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
    out_tiled: bool = False,
) -> torch.Tensor:
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    heads_q, length_q, head_dimension = q.shape
    heads_kv, length_kv, _ = k.shape
    return _launch_flash_attention_kernel(
        q,
        k,
        v,
        batch=1,
        heads_q=heads_q,
        heads_kv=heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        is_causal=is_causal,
        scale=scale,
        out_tiled=out_tiled,
        in_bshd=False,
    )


@_flash_attention_3d.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
    out_tiled: bool = False,
) -> torch.Tensor:
    heads_q, length_q, head_dimension = q.shape
    return _allocate_attention_output(heads_q, length_q, head_dimension, out_tiled, q.device)


@torch.library.custom_op("neon::sage_attention_3d", mutates_args=())
def _sage_attention_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
    out_tiled: bool = False,
) -> torch.Tensor:
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    heads_q, length_q, head_dimension = q.shape
    heads_kv, length_kv, _ = k.shape
    q_i8, k_i8, sq, sk = _quantize_sage_qk(
        q,
        k,
        batch=1,
        heads_q=heads_q,
        heads_kv=heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        scale_log2e=_resolve_scale_log2e(scale, head_dimension),
        in_bshd=False,
    )
    v_fp8, sv = _quantize_sage_v(
        v, batch=1, heads_kv=heads_kv, length_kv=length_kv, head_dimension=head_dimension, in_bshd=False
    )
    return _launch_sage_attention_kernel(
        q_i8,
        k_i8,
        v_fp8,
        sq,
        sk,
        sv,
        batch=1,
        heads_q=heads_q,
        heads_kv=heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        is_causal=is_causal,
        out_tiled=out_tiled,
        out_bshd=False,
    )


@_sage_attention_3d.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
    out_tiled: bool = False,
) -> torch.Tensor:
    heads_q, length_q, head_dimension = q.shape
    return _allocate_attention_output(heads_q, length_q, head_dimension, out_tiled, q.device)


@torch.library.custom_op("neon::flash_attention_4d_bshd", mutates_args=())
def _flash_attention_4d_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    batch, length_q, heads_q, head_dimension = q.shape
    _, length_kv, heads_kv, _ = k.shape
    return _launch_flash_attention_kernel(
        q,
        k,
        v,
        batch=batch,
        heads_q=heads_q,
        heads_kv=heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        is_causal=is_causal,
        scale=scale,
        out_tiled=False,
        in_bshd=True,
    )


@_flash_attention_4d_bshd.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    return torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)


@torch.library.custom_op("neon::sage_attention_4d_bshd", mutates_args=())
def _sage_attention_4d_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    batch, length_q, heads_q, head_dimension = q.shape
    _, length_kv, heads_kv, _ = k.shape
    q_i8, k_i8, sq, sk = _quantize_sage_qk(
        q,
        k,
        batch=batch,
        heads_q=heads_q,
        heads_kv=heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        scale_log2e=_resolve_scale_log2e(scale, head_dimension),
        in_bshd=True,
    )
    v_fp8, sv = _quantize_sage_v(
        v, batch=batch, heads_kv=heads_kv, length_kv=length_kv, head_dimension=head_dimension, in_bshd=True
    )
    return _launch_sage_attention_kernel(
        q_i8,
        k_i8,
        v_fp8,
        sq,
        sk,
        sv,
        batch=batch,
        heads_q=heads_q,
        heads_kv=heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        is_causal=is_causal,
        out_tiled=False,
        out_bshd=True,
    )


@_sage_attention_4d_bshd.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    return torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)


@torch.library.custom_op("neon::sage_attention_4d_bshd_qknorm_rope", mutates_args=())
def _sage_attention_4d_bshd_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    frequencies_cis: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    epsilon: float = 1e-6,
    split_half: bool = True,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    q_weight = q_weight.to(dtype=torch.bfloat16).contiguous()
    k_weight = k_weight.to(dtype=torch.bfloat16).contiguous()
    batch, length_q, heads_q, head_dimension = q.shape
    _, length_kv, heads_kv, _ = k.shape
    if length_q != length_kv:
        raise ValueError(f"Fused QK-Norm+RoPE Sage2 requires Sq == Skv, got {length_q} and {length_kv}")
    if q_weight.numel() != head_dimension or k_weight.numel() != head_dimension:
        raise ValueError(f"Expected 1D per-head norm weights of length {head_dimension}")
    frequencies, frequencies_batch_stride_bytes = _normalize_frequencies_cis(
        frequencies_cis, batch, length_q, head_dimension
    )
    q_i8, k_i8, sq, sk = _quantize_sage_qk(
        q,
        k,
        batch=batch,
        heads_q=heads_q,
        heads_kv=heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        scale_log2e=_resolve_scale_log2e(scale, head_dimension),
        in_bshd=True,
        frequencies=frequencies,
        frequencies_batch_stride_bytes=frequencies_batch_stride_bytes,
        q_weight=q_weight,
        k_weight=k_weight,
        epsilon=epsilon,
        split_half=split_half,
    )
    v_fp8, sv = _quantize_sage_v(
        v, batch=batch, heads_kv=heads_kv, length_kv=length_kv, head_dimension=head_dimension, in_bshd=True
    )
    return _launch_sage_attention_kernel(
        q_i8,
        k_i8,
        v_fp8,
        sq,
        sk,
        sv,
        batch=batch,
        heads_q=heads_q,
        heads_kv=heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        is_causal=is_causal,
        out_tiled=False,
        out_bshd=True,
    )


@_sage_attention_4d_bshd_qknorm_rope.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    frequencies_cis: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    epsilon: float = 1e-6,
    split_half: bool = True,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    return torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)


def _use_bshd_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out_tiled: bool) -> bool:
    if out_tiled or q.ndim != 4:
        return False
    if q.is_contiguous() and k.is_contiguous() and v.is_contiguous():
        return False
    # Stay on zero-copy BSHD whenever Q (or Q & K) is BSHD-contiguous (e.g. fused_qkv chunk(3) where only V is strided)
    return q.transpose(1, 2).is_contiguous() and (k.transpose(1, 2).is_contiguous() or v.transpose(1, 2).is_contiguous())


def _dispatch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: Literal["flash2", "sage2", "auto"],
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    out_tiled: bool = False,
) -> torch.Tensor:
    head_dimension = q.shape[-1] if q.ndim in (3, 4) else 0
    if out_tiled:
        valid_tiled_shape = (
            q.ndim in (3, 4)
            and (q.ndim == 3 or q.shape[0] == 1)
            and q.shape[-2] % 128 == 0
            and head_dimension in (64, 128)
        )
        if not valid_tiled_shape:
            raise ValueError(
                f"out_tiled=True requires 3D or batch=1 4D query with length_q % 128 == 0 and "
                f"head_dimension in (64, 128), got shape {tuple(q.shape)}"
            )

    can_run = (
        not _needs_autograd(q, k, v)
        and is_rdna4_available(q.device)
        and q.device == k.device == v.device
        and attn_mask is None
        and dropout_p == 0.0
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and q.ndim in (3, 4)
        and k.ndim == q.ndim
        and v.ndim == q.ndim
        and 1 <= head_dimension <= 128
        and k.shape[-1] == head_dimension
        and v.shape[-1] == head_dimension
        and q.shape[-2] >= 1
        and k.shape[-2] >= 1
        and k.shape[:-1] == v.shape[:-1]
    )
    if can_run and q.ndim == 4:
        batch, heads_q, length_q, _ = q.shape
        heads_kv = k.shape[1]
        if k.shape[0] != batch or heads_kv <= 0 or heads_q % heads_kv != 0 or (heads_q != heads_kv and not enable_gqa):
            can_run = False
    elif can_run and q.ndim == 3:
        heads_q, length_q, _ = q.shape
        heads_kv = k.shape[0]
        if heads_kv <= 0 or heads_q % heads_kv != 0 or (heads_q != heads_kv and not enable_gqa):
            can_run = False

    if not can_run:
        out = _ORIGINAL_SDPA(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        if out_tiled:
            out_3d = out.squeeze(0) if out.ndim == 4 else out
            heads_q, length_q, d = out_3d.shape
            return pack_tile128(out_3d.transpose(0, 1).reshape(length_q, heads_q * d), 64)
        return out

    length_q = q.shape[-2]
    length_kv = k.shape[-2]
    selected = ("flash2" if (length_kv < 1536 or length_q < 64) else "sage2") if backend == "auto" else backend

    # Zero-pad non-{64, 128} head dimensions (e.g., SigLIP D=72, Qwen2.5-VL D=80) while preserving unpadded softmax scale
    pad_dimension = 0
    if head_dimension not in (64, 128):
        target_dimension = 64 if head_dimension < 64 else 128
        pad_dimension = target_dimension - head_dimension
        scale_argument = (1.0 / math.sqrt(head_dimension)) if scale is None else float(scale)
        q = F.pad(q, (0, pad_dimension))
        k = F.pad(k, (0, pad_dimension))
        v = F.pad(v, (0, pad_dimension))
    else:
        scale_argument = None if scale is None else float(scale)

    if pad_dimension == 0 and _use_bshd_attention(q, k, v, out_tiled):
        bshd_operation = _flash_attention_4d_bshd if selected == "flash2" else _sage_attention_4d_bshd
        out_bshd = bshd_operation(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal, scale_argument)
        return out_bshd.transpose(1, 2)

    operation = _flash_attention_3d if selected == "flash2" else _sage_attention_3d

    if q.ndim == 3:
        out = operation(q, k, v, is_causal, scale_argument, out_tiled)
        return out[..., :head_dimension] if pad_dimension else out

    batch, heads_q, length_q, padded_head_dimension = q.shape
    heads_kv = k.shape[1]
    q_3d = q.reshape(batch * heads_q, length_q, padded_head_dimension)
    k_3d = k.reshape(batch * heads_kv, length_kv, padded_head_dimension)
    v_3d = v.reshape(batch * heads_kv, length_kv, padded_head_dimension)
    out = operation(q_3d, k_3d, v_3d, is_causal, scale_argument, out_tiled)
    if out_tiled:
        return out
    out = out.reshape(batch, heads_q, length_q, padded_head_dimension)
    return out[..., :head_dimension] if pad_dimension else out


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: Literal["auto", "flash2", "sage2"] = "auto",
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    out_tiled: bool = False,
) -> torch.Tensor:
    return _dispatch_attention(
        q,
        k,
        v,
        backend=backend,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        out_tiled=out_tiled,
    )


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    out_tiled: bool = False,
) -> torch.Tensor:
    return _dispatch_attention(
        q,
        k,
        v,
        backend="flash2",
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        out_tiled=out_tiled,
    )


def _sage_attention_release_inputs(
    inputs: list[torch.Tensor | None],
    *,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """
    Run SageAttention-2 on [q, k, v] (4D BHSD BF16, D in {64, 128}) and clear input slots
    immediately after quantization so callers holding single-owner containers free BF16 VRAM early.
    """
    q, k, v = inputs[0], inputs[1], inputs[2]
    assert q is not None and k is not None and v is not None
    batch, heads_q, length_q, head_dimension = q.shape
    _, heads_kv, length_kv, _ = k.shape
    use_bshd = _use_bshd_attention(q, k, v, out_tiled=False)
    scale_log2e = _resolve_scale_log2e(scale, head_dimension)

    if use_bshd:
        q_source = q.transpose(1, 2).contiguous()
        k_source = k.transpose(1, 2).contiguous()
        v_source = v.transpose(1, 2).contiguous()
    else:
        q_source = q.reshape(batch * heads_q, length_q, head_dimension).contiguous()
        k_source = k.reshape(batch * heads_kv, length_kv, head_dimension).contiguous()
        v_source = v.reshape(batch * heads_kv, length_kv, head_dimension).contiguous()
    inputs[0] = inputs[1] = inputs[2] = None
    del q, k, v

    q_i8, k_i8, sq, sk = _quantize_sage_qk(
        q_source,
        k_source,
        batch=batch if use_bshd else 1,
        heads_q=heads_q if use_bshd else batch * heads_q,
        heads_kv=heads_kv if use_bshd else batch * heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        scale_log2e=scale_log2e,
        in_bshd=use_bshd,
    )
    del q_source, k_source
    v_fp8, sv = _quantize_sage_v(
        v_source,
        batch=batch if use_bshd else 1,
        heads_kv=heads_kv if use_bshd else batch * heads_kv,
        length_kv=length_kv,
        head_dimension=head_dimension,
        in_bshd=use_bshd,
    )
    del v_source
    output = _launch_sage_attention_kernel(
        q_i8,
        k_i8,
        v_fp8,
        sq,
        sk,
        sv,
        batch=batch if use_bshd else 1,
        heads_q=heads_q if use_bshd else batch * heads_q,
        heads_kv=heads_kv if use_bshd else batch * heads_kv,
        length_q=length_q,
        length_kv=length_kv,
        head_dimension=head_dimension,
        is_causal=is_causal,
        out_tiled=False,
        out_bshd=use_bshd,
    )
    return output.transpose(1, 2) if use_bshd else output.reshape(batch, heads_q, length_q, head_dimension)


def sage_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    out_tiled: bool = False,
) -> torch.Tensor:
    return _dispatch_attention(
        q,
        k,
        v,
        backend="sage2",
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        out_tiled=out_tiled,
    )
