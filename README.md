# neon-kernels

Fast GEMM and attention kernels for AMD RDNA 4 GPUs (`gfx1200` / `gfx1201`), built for PyTorch, ComfyUI, Diffusers, and Transformers.

Pure Python with no build step and no runtime compiler toolchain (`hipcc` and `clang` are not required). Kernels are emitted directly into RDNA 4 machine code at runtime and launched on PyTorch's active HIP stream.

**Requirements:** Linux, ROCm PyTorch (`>=2.4`), AMD RDNA 4 GPU (`RX 9060 / 9060 XT` or `RX 9070 / 9070 XT`), inference only (`bfloat16`). Unsupported devices, dtypes, shapes, and autograd calls fall back automatically to PyTorch.

---

## Key Finding: RDNA 4 L2/MALL Bank Aliasing

Direct silicon probing ([rdna-4-cache-indexing](https://github.com/apersomany/rdna-4-cache-indexing)) shows that while RDNA 4's L0 vector cache XOR-hashes across `addr[22:7]` (`8` sets × `32` ways), its 16-bank L2/MALL channel hash (`gfx1200`) only covers `addr[13:8]` and stops at bit 13 (`16 KiB` period). On standard row-major layouts, row strides divisible by large powers of two collapse onto a fraction of L2/MALL banks (`16 KiB` hits **1/16** banks, `8 KiB` hits **2/16**, `4 KiB` / `K=14336` hits **4/16**, `2 KiB` / `K=5120` hits **8/16**).

Repacking weights (and strided activations) into contiguous 128-row tiles eliminates stride-induced bank aliasing and intra-wave scatter across all shapes, pushing GEMM into the `~88–94%` clock-normalized WMMA range and consistently squeezing out `10–20%+` more throughput than prior RDNA 4 kernels.

**Note for implementors:** Weights are static and only need to be repacked once at load time, but repacking activations in a standalone pass adds an extra memory round-trip that eats into the GEMM gain on narrow-bus RDNA 4 cards. To realize full end-to-end throughput, fuse activation repacking and layout transforms into adjacent pointwise ops between GEMM and SDPA (norms, gated activations, QK-norm/RoPE, quantization) or emit tiled output directly from the preceding kernel's epilogue; for lightly aliased BF16 shapes, keeping activations flat and tiling only weights is faster.

---

## ComfyUI

Clone into `ComfyUI/custom_nodes/` — no `pip install` needed:

```bash
git clone https://github.com/apersomany/neon-kernels ComfyUI/custom_nodes/ComfyUI-Neon-Kernels
```

Restart ComfyUI and insert **Patch Model (Neon RDNA 4)** (`NeonPatchModel`) between your model or LoRA loader and your sampler. The node also registers `neon_auto`, `neon_flash2`, and `neon_sage2` in ComfyUI's global attention registry.

| Widget | Default | Guidance |
| --- | --- | --- |
| `attention` | `auto` | Uses `flash2` for short sequences (`Skv < 1536` or `Sq < 64`) and `sage2` for long ones. Pick `flash2` for exact BF16, `sage2` to force INT8/FP8, or `none` to skip. |
| `linear_mode` | `int8` | `int8` + `hadamard` is fastest (`cos > 0.999`). Pick `bf16` for exact weights or `none` for attention only. Standalone `fp8` is currently unfused and slower. |
| `hadamard` | `True` | Applies wave-local `H_64` rotation before INT8 quantization to suppress outliers. Keep on with `int8`. |
| `compile_blocks` | `True` | Compiles transformer blocks and compacts packed weights into resident VRAM (few-second warmup on first shape). Set `False` for Dynamic VRAM or instant startup. |

Pre-quantized checkpoints (FP8, GGUF, `comfy_kitchen` INT8) are detected automatically: linear patching skips their quantized weights while Neon attention still accelerates them.

---

## PyTorch, Diffusers, and Transformers

```bash
pip install git+https://github.com/apersomany/neon-kernels.git
```

### PyTorch

```python
import torch
import neon_kernels as nk

nk.patch_model(model, linear_mode="int8", hadamard=True, drop_weight=True)

with torch.no_grad(), nk.sdpa_context("auto"):  # "auto", "flash2", or "sage2"
    output = model(x)
```

Omit `drop_weight=True` if you plan to move the model back to CPU or fuse LoRAs later (`nk.refresh_neon_caches(model)` repacks after in-place weight edits; `nk.release_neon_caches(model)` frees packed GPU buffers). Direct ops `nk.attention`, `nk.flash_attention`, and `nk.sage_attention` follow `F.scaled_dot_product_attention` semantics for `bfloat16` inputs (BSHD or BHSD, `1 <= D <= 128`, GQA supported).

### Diffusers

```python
import neon_kernels as nk

nk.register_diffusers_attention_backends()  # "neon", "neon_flash2", "neon_sage2"
pipe.transformer.set_attention_backend("neon")
nk.patch_model(pipe.transformer, linear_mode="int8", hadamard=True, drop_weight=True)
```

`nk.sdpa_context("auto")` also works on any Diffusers pipeline without using Diffusers' internal registry. `DiffusersAttentionProcessor` is for non-RoPE UNet blocks only (RoPE and joint/MMDiT models such as Flux, SD3, and Wan should use `register_diffusers_attention_backends()` or `sdpa_context()`).

### Transformers

```python
from transformers import AutoModelForCausalLM
import neon_kernels as nk

nk.register_transformers_attention()  # "neon" (auto), "neon_bf16" (flash2), "neon_sage2"
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16", attn_implementation="neon").cuda()
nk.patch_model(model, linear_mode="int8", hadamard=True, drop_weight=True)
```

Use `attn_implementation="neon_bf16"` (not `"neon_flash2"`) on Transformers 5.x when forcing exact BF16 FlashAttention-2, since Transformers routes any name containing `"flash"` to its external flash-attn loader.

---

## Benchmarks

Measured on an **AMD Radeon RX 9060 XT 16 GB (`gfx1200`, power-limited to 120W)** with PyTorch `2.15.0+rocm10.2.0` on Linux and `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` enabled for AOTriton baselines. Stock-TDP 9060 XT and 9070 / 9070 XT cards likely have additional headroom.

### End-to-End DiT in ComfyUI (`1024 × 1024`, `batch=1`)

Measured through ComfyUI's `ModelPatcher` / `ModelPatcherDynamic` and `load_models_gpu`.

| Configuration | Anima 2B | Z-Image 6.15B | MOSS 5.08B |
| --- | ---: | ---: | ---: |
| AOTriton Flash + BF16 | 524 ms (1.91 it/s) | 1260 ms (0.79 it/s) | 1243 ms (0.80 it/s) |
| ComfyUI `--use-ck-attention` (BF16) | 480 ms (2.08 it/s) | 1158 ms (0.86 it/s) | 1138 ms (0.88 it/s) |
| `comfy_kitchen` INT8 `convrot` | 363 ms (2.75 it/s) | 710 ms (1.41 it/s) | 642 ms (1.56 it/s) |
| Neon Dynamic (`int8+had`, eager) | 297 ms (3.37 it/s) | 629 ms (1.59 it/s) | 731 ms (1.37 it/s) |
| Neon Compiled (`bf16`) | 323 ms (3.10 it/s) | 847 ms (1.18 it/s) | 807 ms (1.24 it/s) |
| **Neon Compiled (`int8+had`)** | **264 ms (3.78 it/s)** | **556 ms (1.80 it/s)** | **543 ms (1.84 it/s)** |
| *Speedup vs. CK BF16 / CK INT8* | *1.82× / 1.37×* | *2.08× / 1.28×* | *2.09× / 1.18×* |

With resident weight compaction (`compile_blocks=True`), `int8+had` stays above `0.999` cosine vs. BF16, fits Z-Image-Turbo in `6.25 GB` VRAM and MOSS-Image-Turbo in `5.42 GB` VRAM, and adds ~1 ms on Anima with a 56-layer LoRA attached.

### End-to-End LLM Prefill in Transformers (`Qwen3-4B`, `S=4096`, causal)

36 layers, `d=2560`, `ffn=9728`, GQA `32Q/8KV`, `D=128`, `bfloat16`.

| Configuration | Prefill Latency | Throughput | Speedup |
| --- | ---: | ---: | ---: |
| PyTorch AOTriton + BF16 (eager) | 1132 ms | 3,618 tok/s | 1.00× |
| PyTorch AOTriton + BF16 (compiled) | 899 ms | 4,558 tok/s | 1.26× |
| Neon BF16 + Flash2 (compiled) | 672 ms | 6,100 tok/s | **1.69×** (1.34× vs. compiled) |
| **Neon INT8+Had + Auto (compiled)** | **412 ms** | **9,936 tok/s** | **2.75×** (2.18× vs. compiled) |

`drop_weight=True` reduces Qwen3-4B `int8+had` weights from `7.35 GB` to `3.75 GB` VRAM.

### Raw GEMM (Cold Rotating Pools > 128 MiB)

`CK INT8 convrot` and `Neon INT8+Had` both include online activation rotation and quantization. Neon BF16 times pre-packed tiled inputs; kernel-only Neon INT8 (pre-quantized) runs in `1.29 / 2.59 / 0.35 / 0.77 ms` across these four shapes.

| Shape (`M×N×K`) | `hipBLASLt` BF16 | Neon BF16 | `CK` INT8 `convrot` | Neon INT8+Had |
| --- | ---: | ---: | ---: | ---: |
| `4096×4096×4096` | 3.92 ms | 2.31 ms (1.70×) | 1.76 ms | **1.52 ms (2.58×)** |
| `8192×2048×8192` | 10.37 ms | 5.23 ms (1.98×) | 3.58 ms | **3.18 ms (3.26×)** |
| `4096×2048×2048` | 0.71 ms | 0.60 ms (1.18×) | 0.73 ms | **0.43 ms (1.65×)** |
| `4096×3072×3072` | 1.28 ms | 1.37 ms (0.93×) | 1.05 ms | **0.90 ms (1.42×)** |

### Raw Attention (`B=1, H=16, S=4096`)

Compared against AOTriton Flash SDPA and `comfy_kitchen` INT8 attention (non-causal only). Neon SageAttention-2 includes online Q/K quantization.

| Variant | AOTriton Flash | `CK` INT8 | Neon Flash2 | Neon Sage2 |
| --- | ---: | ---: | ---: | ---: |
| `D=128`, non-causal | 3.88 ms (35.4 TF) | 2.06 ms (66.9 TF) | 2.48 ms (55.5 TF) | **1.81 ms (75.9 TF)** |
| `D=128`, causal | 2.67 ms (25.7 TF) | — | 1.40 ms (48.9 TF) | **1.28 ms (53.8 TF)** |
| `D=64`, non-causal | 1.83 ms (37.5 TF) | 1.29 ms (53.1 TF) | 1.41 ms (48.7 TF) | **1.13 ms (60.8 TF)** |
| `D=64`, causal | 1.74 ms (19.8 TF) | — | 0.81 ms (42.4 TF) | **0.79 ms (43.8 TF)** |

---

## How It Works and Limitations

- **Anti-aliased tiled layout:** Weights (and strided activations) are packed into contiguous 128-row tiles so global loads stay sequential instead of collapsing onto aliased L2/MALL banks (see [rdna-4-cache-indexing](https://github.com/apersomany/rdna-4-cache-indexing)).
- **Direct Python to `.hsaco` codegen:** A Python RDNA 4 ISA builder emits `.hsaco` kernels with scheduled `v_wmma`, VOPD dual-issue, and LDS double-buffering, verified bit-for-bit against ROCm `clang`.
- **Fused quantization and Inductor FX passes:** Online `H_64` Hadamard + INT8 quantization, MLP activation chaining (`INT8 -> act + H_64 + FP8 -> fc2`), and PyTorch Inductor FX rewrites fuse adjacent norms, adaLN modulations, gated activations, and residual/gate epilogues.
- **Automatic fallbacks:** Linux + ROCm + RDNA 4 only (no Windows, RDNA 3, CDNA, or NVIDIA); inference only (`requires_grad=True` falls back); attention falls back on `attn_mask`, `dropout_p > 0`, `D > 128`, or non-`bfloat16`; quantized linear requires `in_features % 128 == 0`, `out_features % 2 == 0`, and `rows >= 64`.

---

## Verification

```bash
pytest -m "not gpu"                # CPU unit tests (plus clang ISA checks when ROCm clang is installed)
HIP_VISIBLE_DEVICES=0 pytest       # Full GPU, FX fusion, and integration suite (ComfyUI tests run if COMFYUI_PATH or ~/ComfyUI exists)
python benchmarks/bench_rdna4.py
```
