# neon-kernels

Direct RDNA 4 (`gfx1200` / `gfx1201`) GEMM and SDPA kernels for PyTorch, ComfyUI, Diffusers, and HuggingFace Transformers.

Pure Python, zero external compiler toolchain (`hipcc`, `clang`, `ld.lld` are not required at runtime), and zero prebuilt binary blobs. Kernels are emitted directly from a Python RDNA 4 ISA builder into standalone AMDHSA COV6 `.hsaco` binaries in under a millisecond and launched on PyTorch's active HIP stream (`torch.compile(fullgraph=True)` and HIP Graph compatible).

## Features

- **Direct Python to `.hsaco` backend** (`gfx1200` RX 9060 / 9060 XT and `gfx1201` RX 9070 / 9070 XT), verified bit-for-bit against ROCm `clang`.
- **Anti-aliased `Tile128` GEMM** (BF16, INT8, FP8 E4M3) using a closed-form analytic RDNA 4 stride-aliasing + roofline model (period `16384 B`), eliminating L0/L2 cache-set collisions with 0% extra VRAM on aligned shapes and fused epilogues (`bias`, `gelu`, `silu`, `residual + gate`, wave-local `H_64` Hadamard + FP8, dynamic group-64 INT8, `Tile128` or flat row-major output, arbitrary `M`/`N`).
- **FlashAttention-2 (BF16) and SageAttention-2 (INT8 `QK^T` + FP8 E4M3 `PV`)** supporting native zero-copy BSHD and BHSD layouts, any `1 <= D <= 128` (native `D = 64`/`128`, zero-padded otherwise), causal masking, GQA, arbitrary `Sq` / `Skv`, and direct `Tile128` output.
- **Wave-local `H_64` Hadamard + INT8 + `Tile128` quantization** (single-pass up to `K = 12288`, optional fused `RMSNorm`/`LayerNorm` + full or scale-only `adaLN`), fused `SwiGLU`/`GeGLU -> H_64 + INT8 Tile128` (single-pass up to `K = 16384`, zero-copy `chunk(2)`), fused ConvRot `INT8 -> Act -> H_64 -> FP8 -> fc2` MLP chaining, and zero-copy BSHD SageAttention-2 + fused `QK-Norm + RoPE` quantizers.
- **Drop-in integrations** for PyTorch (`patch_model`, `sdpa_context`, `refresh_neon_caches`, `release_neon_caches`, automatic Inductor FX passes in `fx_passes.py` with `dynamic=True` SymInt support for Q/K/V/GateUp CSE, `GEMM + residual/gate`, `RMSNorm/LayerNorm/GemmaRMSNorm + adaLN -> Hadamard64`, `SwiGLU/GeGLU -> Hadamard64`, and `QK-Norm + RoPE + Sage2`), ComfyUI (`patch_comfyui_model`, `comfyui_attention` with `AttentionTensorContainer` early-free, `comfyui_operations` with `CastBiasWeightContext`, `ModelPatcherDynamic` VBAR + LoRA/WeightHook refresh, and offload cache release), Diffusers (`register_diffusers_attention_backends`, `DiffusersAttentionProcessor`), and HuggingFace Transformers (`register_transformers_attention` for `ALL_ATTENTION_FUNCTIONS`).

## Installation

### ComfyUI Custom Node (Self-Contained, No `pip install` Needed)

Clone the repository directly into `ComfyUI/custom_nodes/`:

```bash
git clone https://github.com/apersomany/neon-kernels ComfyUI/custom_nodes/ComfyUI-Neon-Kernels
```

Restart ComfyUI and wire **Patch Model (Neon RDNA 4)** (`NeonPatchModel`) between your model/LoRA loader and sampler (`compile_blocks=True` uses compacted resident VRAM + Inductor FX fusion; `compile_blocks=False` stays on Dynamic VRAM with in-place AIMDO VBAR packing).

### Standalone Python / Diffusers / Transformers

```bash
pip install git+https://github.com/apersomany/neon-kernels.git
# or editable local checkout:
pip install -e .
```

Requires PyTorch with ROCm on an AMD RDNA 4 GPU (`gfx1200` or `gfx1201`).

## Quickstart

```python
import torch
import neon_kernels as nk

# 1. Patch any PyTorch / Diffusers / Transformers model
nk.patch_model(model, linear_mode="bf16")  # or linear_mode="int8", hadamard=True

with torch.no_grad(), nk.sdpa_context("auto"):  # or "flash2" / "sage2"
    output = model(x)

# 2. Direct attention calls (drop-in for F.scaled_dot_product_attention)
out_auto = nk.attention(q, k, v, backend="auto", is_causal=False)
out_fa = nk.flash_attention(q, k, v, is_causal=False)
out_sage = nk.sage_attention(q, k, v, is_causal=False)

# 3. Native HuggingFace Transformers & Diffusers attention backend registration
nk.register_transformers_attention()  # enables attn_implementation="neon" | "neon_flash2" | "neon_sage2"
# nk.register_diffusers_attention_backends()  # registers "neon" | "neon_flash2" | "neon_sage2"

# 4. ComfyUI ModelPatcher (attention + linear) or custom_operations
patched = nk.patch_comfyui_model(model_patcher, attention="auto", linear_mode="int8", hadamard=True)
model_options["custom_operations"] = nk.comfyui_operations(comfy.ops.manual_cast)
```

## Benchmarks (AMD Radeon RX 9060 XT 16 GB, `gfx1200`)

Measured with `python benchmarks/bench_rdna4.py` using Gaussian `N(0, 1)` inputs, cold rotating pools (>128 MiB, exceeding the 32 MiB Infinity Cache), and live `hwmon` SCLK polling (`BF16 peak = 32.768 TF/GHz`, `INT8 peak = 65.536 TOP/s/GHz`):

### GEMM (Cold Pool)

| Shape (`M × N × K`) | PyTorch BF16 (`hipBLASLt`) | Neon BF16 (`Tile128`) | Neon INT8 (`Tile128`) |
| --- | --- | --- | --- |
| `4096 × 4096 × 4096` | `3.916 ms` (40.4% peak) | `2.519 ms` (**91.3% peak**, 1.55×) | `1.315 ms` (**79.1% peak**, 2.98×) |
| `8192 × 2048 × 8192` | `10.542 ms` (27.1% peak) | `4.912 ms` (**93.8% peak**, 2.15×) | `2.713 ms` (**87.3% peak**, 3.89×) |
| `4096 × 2048 × 2048` | `0.644 ms` (75.2% peak) | `0.580 ms` (**86.0% peak**, 1.11×) | `0.347 ms` (**75.7% peak**, 1.86×) |
| `4096 × 3072 × 3072` | `1.422 ms` (88.1% peak) | `1.321 ms` (**90.6% peak**, 1.08×) | `0.746 ms` (**79.4% peak**, 1.91×) |

### Attention (`B = 1, H = 16, S = 4096`)

| Variant | PyTorch SDPA | Neon FlashAttention-2 | Neon SageAttention-2 (incl. quant) |
| --- | --- | --- | --- |
| `D = 128`, non-causal | `42.722 ms` (3.22 TF) | `2.415 ms` (**56.90 TF**, 17.7×) | `1.905 ms` (**72.14 eff TF**, 22.4×) |
| `D = 128`, causal | `53.496 ms` (1.28 TF) | `1.352 ms` (**50.82 TF**, 39.6×) | `1.273 ms` (**53.99 eff TF**, 42.0×) |
| `D = 64`, non-causal | `34.172 ms` (2.01 TF) | `1.345 ms` (**51.10 TF**, 25.4×) | `1.156 ms` (**59.44 eff TF**, 29.6×) |

## Verification

```bash
pytest -m "not gpu"                # Fast CPU unit tests + bit-exact gfx1200/gfx1201 clang checks
HIP_VISIBLE_DEVICES=0 pytest       # Full GPU, FX fusion, and framework integration suite
python benchmarks/bench_rdna4.py
```
