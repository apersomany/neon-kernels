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
| `attention` | `auto` | `auto` picks FlashAttention-2 for short sequences (`Skv < 1536` or `Sq < 64`) and SageAttention-2 for long sequences. Use `flash2` for exact BF16 attention, `sage2` to force INT8/FP8 attention, or `none` to leave attention untouched. |
| `linear_mode` | `int8` | `int8` with `hadamard=True` is the fastest mode and stays near-lossless (`cos > 0.999`). Use `bf16` for exact BF16 weights, or `none` for attention-only patching. Standalone `fp8` currently uses an unfused dynamic quantization path and is slower than `bf16` and `int8`. |
| `hadamard` | `True` | Applies wave-local `H_64` Hadamard rotation before INT8 quantization to suppress outlier channels. Keep enabled with `int8`. |
| `compile_blocks` | `True` | `True` compiles transformer blocks (`torch.compile` + fused norm/quantize/epilogue passes) and compacts packed weights into resident VRAM (one-time warmup of a few seconds on first shape). Set `False` to stay on ComfyUI Dynamic VRAM with instant startup or when running models that exceed VRAM. |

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

Measured through ComfyUI's real `ModelPatcher` / `ModelPatcherDynamic` and `load_models_gpu` with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` enabled for the AOTriton baseline.

| Model (1024×1024) | AOTriton Flash + BF16 | ComfyUI `--use-ck-attention` (BF16) | `comfy_kitchen` INT8 `convrot` + `ck-attn` | Neon Dynamic VRAM (`int8+had`, eager) | Neon Resident + Compile (`bf16`) | Neon Resident + Compile (`int8+had`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Anima 2B** (`batch=1`, 4096 tok) | 523.8 ms (`1.91 it/s`) | 479.7 ms (`2.08 it/s`) | 363.0 ms (`2.75 it/s`) | 297.1 ms (`3.37 it/s`) | 322.7 ms (`3.10 it/s`) | **264.3 ms (`3.78 it/s`, 1.82× vs CK BF16)** |
| **Anima 2B** (`batch=2` CFG) | 1060.2 ms (`0.94 it/s`) | 975.8 ms (`1.02 it/s`) | 747.5 ms (`1.34 it/s`) | 605.7 ms (`1.65 it/s`) | 656.6 ms (`1.52 it/s`) | **522.4 ms (`1.91 it/s`, 1.87× vs CK BF16)** |
| **Z-Image-Turbo 6.15B** (`batch=1`) | 1259.8 ms (`0.79 it/s`) | 1158.2 ms (`0.86 it/s`) | 710.0 ms (`1.41 it/s`) | 629.0 ms (`1.59 it/s`) | 847.3 ms (`1.18 it/s`) | **555.7 ms (`1.80 it/s`, 2.08× vs CK BF16)** |
| **MOSS-Image-Turbo 5.08B** (`batch=1`) | 1242.8 ms (`0.80 it/s`) | 1137.8 ms (`0.88 it/s`) | 642.2 ms (`1.56 it/s`) | 730.5 ms (`1.37 it/s`) | 806.5 ms (`1.24 it/s`) | **543.4 ms (`1.84 it/s`, 2.09× vs CK BF16)** |

With resident weight compaction (`compile_blocks=True`), `int8+had` stays above `0.999` cosine similarity vs. BF16, fits Z-Image-Turbo in `6.25 GB` VRAM and MOSS-Image-Turbo in `5.42 GB` VRAM, and adds ~1 ms on Anima with a 56-layer LoRA attached.

### Raw Kernel Microbenchmarks

Measured with `python benchmarks/bench_rdna4.py` using cold rotating tensor pools (>128 MiB, exceeding the 32 MiB Infinity Cache) and live `hwmon` SCLK polling (`BF16 peak = 32.768 TF/GHz`, `INT8 peak = 65.536 TOP/s/GHz`).

**GEMM (kernel-only throughput; inputs and weights pre-packed in `Tile128` outside the timed loop):**

| Shape (`M × N × K`) | PyTorch BF16 (`hipBLASLt`) | Neon BF16 (`Tile128`) | Neon INT8 (`Tile128`) |
| --- | ---: | ---: | ---: |
| `4096 × 4096 × 4096` | `3.916 ms` (40.4% peak) | `2.519 ms` (**91.3% peak**, 1.55×) | `1.315 ms` (**79.1% peak**, 2.98×) |
| `8192 × 2048 × 8192` | `10.542 ms` (27.1% peak) | `4.912 ms` (**93.8% peak**, 2.15×) | `2.713 ms` (**87.3% peak**, 3.89×) |
| `4096 × 2048 × 2048` | `0.644 ms` (75.2% peak) | `0.580 ms` (**86.0% peak**, 1.11×) | `0.347 ms` (**75.7% peak**, 1.86×) |
| `4096 × 3072 × 3072` | `1.422 ms` (88.1% peak) | `1.321 ms` (**90.6% peak**, 1.08×) | `0.746 ms` (**79.4% peak**, 1.91×) |

**Attention (`B = 1, H = 16, S = 4096`, SageAttention-2 includes online Q/K quantization):**

| Variant | PyTorch SDPA (default math fallback) | Neon FlashAttention-2 | Neon SageAttention-2 |
| --- | ---: | ---: | ---: |
| `D = 128`, non-causal | `42.722 ms` (3.22 TF) | `2.415 ms` (**56.90 TF**) | `1.905 ms` (**72.14 eff TF**) |
| `D = 128`, causal | `53.496 ms` (1.28 TF) | `1.352 ms` (**50.82 TF**) | `1.273 ms` (**53.99 eff TF**) |
| `D = 64`, non-causal | `34.172 ms` (2.01 TF) | `1.345 ms` (**51.10 TF**) | `1.156 ms` (**59.44 eff TF**) |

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
