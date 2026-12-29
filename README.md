# neon-kernels

Fast GEMM and attention kernels for AMD RDNA 4 GPUs (`gfx1200` / `gfx1201`), built for ComfyUI, PyTorch, Diffusers, and HuggingFace Transformers.

Pure Python with zero build step and zero runtime compiler toolchain (`hipcc` and `clang` are not required). Kernels are emitted directly into RDNA 4 machine code at runtime and launched on PyTorch's active HIP stream.

**Requirements:** Linux, ROCm PyTorch (`>=2.4`), AMD RDNA 4 GPU (`RX 9060 / 9060 XT` or `RX 9070 / 9070 XT`), inference only (`bfloat16`). Non-RDNA 4 GPUs and unsupported inputs fall back cleanly to PyTorch.

---

## ComfyUI

Clone directly into `ComfyUI/custom_nodes/` — no `pip install` needed:

```bash
git clone https://github.com/apersomany/neon-kernels ComfyUI/custom_nodes/ComfyUI-Neon-Kernels
```

Restart ComfyUI and place **Patch Model (Neon RDNA 4)** (`NeonPatchModel`) between your model or LoRA loader and your sampler. Importing the node also registers `neon_auto`, `neon_flash2`, and `neon_sage2` in ComfyUI's global attention registry.

### Node Settings

| Widget | Default | Guidance |
| --- | --- | --- |
| `attention` | `auto` | Picks `flash2` for short sequences (`Skv < 1536` or `Sq < 64`) and `sage2` for long ones. Use `flash2` for exact BF16, `sage2` to force INT8/FP8, or `none` to skip. |
| `linear_mode` | `int8` | `int8` + `hadamard` is fastest (`cos > 0.999`). Use `bf16` for exact weights or `none` for attention only. Standalone `fp8` is currently unfused and slower. |
| `hadamard` | `True` | Wave-local `H_64` rotation before INT8 quantization to suppress outliers. Keep on with `int8`. |
| `compile_blocks` | `True` | `True` compiles blocks and compacts packed weights into resident VRAM (few-second warmup on first shape). Set `False` for Dynamic VRAM or instant startup. |

Pre-quantized checkpoints (FP8, GGUF, `comfy_kitchen` INT8) are detected automatically: linear patching skips their quantized layers while Neon attention still accelerates them.

---

## PyTorch, Diffusers, and Transformers

```bash
pip install git+https://github.com/apersomany/neon-kernels.git
```

### PyTorch Models

```python
import torch
import neon_kernels as nk

nk.patch_model(model, linear_mode="int8", hadamard=True)  # or linear_mode="bf16"

with torch.no_grad(), nk.sdpa_context("auto"):  # "auto", "flash2", or "sage2"
    output = model(x)
```

Call `nk.refresh_neon_caches(model)` after fusing or modifying LoRA weights in place, and `nk.release_neon_caches(model)` to free packed GPU weights before offloading. Pass `drop_weight=True` to `patch_model` if you do not need the original weights afterward (cuts VRAM to `1×` in `bf16` and `0.5×` in `int8`).

### Diffusers

```python
import neon_kernels as nk

nk.register_diffusers_attention_backends()  # registers "neon", "neon_flash2", "neon_sage2"
pipe.transformer.set_attention_backend("neon")
nk.patch_model(pipe.transformer, linear_mode="int8", hadamard=True)
```

`nk.sdpa_context("auto")` also works on any Diffusers pipeline without touching Diffusers' internal attention registry. `DiffusersAttentionProcessor` is available for non-RoPE UNet blocks only (RoPE and joint/MMDiT models such as Flux, SD3, and Wan should use `register_diffusers_attention_backends()` or `sdpa_context()`).

### HuggingFace Transformers

```python
from transformers import AutoModelForCausalLM
import neon_kernels as nk

nk.register_transformers_attention()  # registers "neon", "neon_flash2", "neon_sage2"
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16", attn_implementation="neon").cuda()
nk.patch_model(model, linear_mode="bf16")
```

### Direct Attention Calls

`nk.attention(q, k, v, backend="auto", is_causal=False)`, `nk.flash_attention(...)`, and `nk.sage_attention(...)` follow `F.scaled_dot_product_attention` semantics for `bfloat16` inputs (BSHD or BHSD, `1 <= D <= 128`, GQA supported).

---

## Benchmarks

Measured on an **AMD Radeon RX 9060 XT 16 GB (`gfx1200`)** with PyTorch `2.15.0+rocm10.2.0` on Linux.

### End-to-End DiT Step Time in ComfyUI (`1024 × 1024`)

Measured through ComfyUI's `ModelPatcher` / `ModelPatcherDynamic` and `load_models_gpu` (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` for AOTriton). Lower ms / higher `it/s` is better.

| Configuration | Anima 2B (`b=1`) | Anima 2B (`b=2` CFG) | Z-Image 6.15B | MOSS 5.08B |
| --- | ---: | ---: | ---: | ---: |
| AOTriton Flash + BF16 | 524 ms (1.91 it/s) | 1060 ms (0.94 it/s) | 1260 ms (0.79 it/s) | 1243 ms (0.80 it/s) |
| ComfyUI `--use-ck-attention` (BF16) | 480 ms (2.08 it/s) | 976 ms (1.02 it/s) | 1158 ms (0.86 it/s) | 1138 ms (0.88 it/s) |
| `comfy_kitchen` INT8 `convrot` | 363 ms (2.75 it/s) | 748 ms (1.34 it/s) | 710 ms (1.41 it/s) | 642 ms (1.56 it/s) |
| Neon Dynamic (`int8+had`, eager) | 297 ms (3.37 it/s) | 606 ms (1.65 it/s) | 629 ms (1.59 it/s) | 731 ms (1.37 it/s) |
| Neon Compiled (`bf16`) | 323 ms (3.10 it/s) | 657 ms (1.52 it/s) | 847 ms (1.18 it/s) | 807 ms (1.24 it/s) |
| **Neon Compiled (`int8+had`)** | **264 ms (3.78 it/s)** | **522 ms (1.91 it/s)** | **556 ms (1.80 it/s)** | **543 ms (1.84 it/s)** |
| *Speedup vs. CK BF16 / CK INT8* | *1.82× / 1.37×* | *1.87× / 1.43×* | *2.08× / 1.28×* | *2.09× / 1.18×* |

With resident weight compaction (`compile_blocks=True`), `int8+had` stays above `0.999` cosine similarity vs. BF16, fits Z-Image-Turbo in `6.25 GB` VRAM and MOSS-Image-Turbo in `5.42 GB` VRAM, and adds ~1 ms on Anima with a 56-layer LoRA attached.

### Raw Kernel Microbenchmarks

Measured with `python benchmarks/bench_rdna4.py` using cold rotating tensor pools (>128 MiB, exceeding the 32 MiB Infinity Cache) and live `hwmon` SCLK polling (`BF16 peak = 32.768 TF/GHz`, `INT8 peak = 65.536 TOP/s/GHz`).

**GEMM** (kernel-only; inputs and weights pre-packed in `Tile128` outside the timed loop):

| Shape (`M×N×K`) | PyTorch BF16 (`hipBLASLt`) | Neon BF16 (`Tile128`) | Neon INT8 (`Tile128`) |
| --- | ---: | ---: | ---: |
| `4096×4096×4096` | 3.92 ms (40.4%) | **2.52 ms (91.3%, 1.55×)** | **1.32 ms (79.1%, 2.98×)** |
| `8192×2048×8192` | 10.54 ms (27.1%) | **4.91 ms (93.8%, 2.15×)** | **2.71 ms (87.3%, 3.89×)** |
| `4096×2048×2048` | 0.64 ms (75.2%) | **0.58 ms (86.0%, 1.11×)** | **0.35 ms (75.7%, 1.86×)** |
| `4096×3072×3072` | 1.42 ms (88.1%) | **1.32 ms (90.6%, 1.08×)** | **0.75 ms (79.4%, 1.91×)** |

**Attention** (`B=1, H=16, S=4096`; PyTorch baseline is default math SDPA fallback; SageAttention-2 includes online Q/K quantization):

| Variant | PyTorch SDPA (math) | Neon FlashAttention-2 | Neon SageAttention-2 |
| --- | ---: | ---: | ---: |
| `D=128`, non-causal | 42.72 ms (3.2 TF) | **2.42 ms (56.9 TF)** | **1.91 ms (72.1 eff TF)** |
| `D=128`, causal | 53.50 ms (1.3 TF) | **1.35 ms (50.8 TF)** | **1.27 ms (54.0 eff TF)** |
| `D=64`, non-causal | 34.17 ms (2.0 TF) | **1.35 ms (51.1 TF)** | **1.16 ms (59.4 eff TF)** |

---

## Limitations and Automatic Fallbacks

- **RDNA 4 + Linux ROCm only:** Loads `libamdhip64.so` directly; Windows, RDNA 3 (`gfx11xx`), CDNA, and NVIDIA GPUs are not supported and fall back to PyTorch.
- **Inference only:** Any tensor with `requires_grad=True` falls back to PyTorch.
- **Attention constraints:** Uses PyTorch SDPA if `attn_mask` is provided, `dropout_p > 0`, `D > 128`, or input dtype is not `bfloat16`.
- **Linear shape constraints:** Quantized (`int8`/`fp8`) GEMM requires `in_features % 128 == 0`, `out_features % 2 == 0`, and `rows >= 64`; smaller batches or unaligned shapes fall back automatically.

---

## How It Works

- **Anti-aliased `Tile128` layout:** Standard row-major matrices with power-of-two `K` strides (`2048`, `4096`, `8192`) alias heavily in RDNA 4's L0 and L2 caches. Packing weights (and strided activations) into contiguous 128-row tiles removes stride-induced cache-set collisions deterministically across all shapes.
- **Direct Python to `.hsaco` codegen:** A lightweight RDNA 4 ISA builder emits `.hsaco` kernels with scheduled `v_wmma`, VOPD dual-issue, and LDS double-buffering, verified bit-for-bit against ROCm `clang`.
- **Fused quantization and Inductor FX passes:** Online `H_64` Hadamard + INT8 quantization, MLP activation chaining (`INT8 -> act + H_64 + FP8 -> fc2`), and PyTorch Inductor FX rewrites fuse adjacent norms, adaLN modulations, gated activations, and residual/gate epilogues into the custom ops.

---

## Verification

```bash
pytest -m "not gpu"                # CPU unit tests (also runs clang ISA checks if ROCm clang is installed)
HIP_VISIBLE_DEVICES=0 pytest       # Full GPU, FX fusion, and integration suite (ComfyUI tests run if COMFYUI_PATH or ~/ComfyUI exists)
python benchmarks/bench_rdna4.py
```
