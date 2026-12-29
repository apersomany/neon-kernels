from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import neon_kernels as nk
from neon_kernels import modules as modules_module
from neon_kernels.torch_ops import _ORIGINAL_SDPA
from helpers import FakeMixedPrecisionLinear, assert_close_output


# -----------------------------------------------------------------------------
# Pure-CPU Module Patching, Sensitive Layer Exclusions, and Context Safety
# -----------------------------------------------------------------------------

def test_is_quantized_module_and_offload_hook_guards():
    plain = nn.Linear(256, 256, dtype=torch.bfloat16)
    assert not modules_module.is_quantized_module(plain)

    for attribute in ("_combined_linear", "scale_weight", "weight_scale", "quant_format"):
        flagged = nn.Linear(256, 256, dtype=torch.bfloat16)
        setattr(flagged, attribute, object())
        assert modules_module.is_quantized_module(flagged)

    int8_weight_linear = nn.Linear(256, 256, bias=False)
    int8_weight_linear.weight = nn.Parameter(torch.zeros(256, 256, dtype=torch.int8), requires_grad=False)
    assert modules_module.is_quantized_module(int8_weight_linear)

    offloaded = nn.Module()
    offloaded.proj = nn.Linear(256, 256, dtype=torch.bfloat16)
    offloaded.proj._hf_hook = object()  # type: ignore[attr-defined]
    nk.patch_model(offloaded, linear_mode="bf16")
    assert not isinstance(offloaded.proj, nk.NeonLinear)


def test_patch_model_discovery_exclusions_include_exclude_and_idempotency():
    class FakeMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            self.experts = nn.ModuleList([nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)])

    class FakeTextEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            block = nn.Module()
            block.qkv = nn.Linear(256, 768, bias=False, dtype=torch.bfloat16)
            self.blocks = nn.ModuleList([block])

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.text_embedder = FakeTextEmbedder()
            self.lm_head = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            layer = nn.Module()
            layer.q_proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            layer.k_proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            layer.lora_A = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            layer.mixed = FakeMixedPrecisionLinear(256, 256, quantized=True)
            layer.moe = FakeMoE()
            self.layers = nn.ModuleDict({"stream": nn.ModuleList([layer])})

    model = FakeModel()
    nk.patch_model(model, linear_mode="int8", hadamard=True, exclude=["*.k_proj"])
    layer = model.layers["stream"][0]
    assert isinstance(layer.q_proj, nk.NeonLinear)
    assert isinstance(layer.moe.experts[0], nk.NeonLinear)
    assert not isinstance(layer.k_proj, nk.NeonLinear)
    assert not isinstance(layer.lora_A, nk.NeonLinear)
    assert not isinstance(layer.moe.gate, nk.NeonLinear)
    assert not isinstance(model.lm_head, nk.NeonLinear)
    assert not isinstance(model.text_embedder.proj, nk.NeonLinear)
    assert not isinstance(model.text_embedder.blocks[0].qkv, nk.NeonLinear)

    # Idempotency: second patch_model call leaves already-patched NeonLinear instances intact
    q_proj_before = layer.q_proj
    nk.patch_model(model, linear_mode="int8", hadamard=True)
    assert layer.q_proj is q_proj_before

    # include filter restricts patching strictly to matching paths
    selective = nn.Module()
    selective.keep = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
    selective.skip = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
    nk.patch_model(selective, linear_mode="bf16", include=["keep"])
    assert isinstance(selective.keep, nk.NeonLinear)
    assert not isinstance(selective.skip, nk.NeonLinear)


def test_patch_model_mlp_variants_and_custom_sequential_guard():
    class GELU(nn.Module):
        def __init__(self, dim_in: int, dim_out: int, approximate: str = "tanh"):
            super().__init__()
            self.proj = nn.Linear(dim_in, dim_out, dtype=torch.bfloat16)
            self.approximate = approximate

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.gelu(self.proj(x), approximate=self.approximate)

    class DiffusersFeedForward(nn.Module):
        def __init__(self, approximate: str = "tanh"):
            super().__init__()
            self.net = nn.ModuleList(
                [GELU(256, 512, approximate=approximate), nn.Dropout(0.0), nn.Linear(512, 256, dtype=torch.bfloat16)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.net:
                x = layer(x)
            return x

    class Gpt2Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Linear(256, 512, dtype=torch.bfloat16)
            self.activation = nn.SiLU()
            self.layer2 = nn.Linear(512, 256, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layer2(self.activation(self.layer1(x)))

    class CustomSequential(nn.Sequential):
        def __init__(self):
            super().__init__(
                nn.Linear(256, 512, bias=False, dtype=torch.bfloat16),
                nn.GELU(approximate="tanh"),
                nn.Linear(512, 256, bias=False, dtype=torch.bfloat16),
            )
            self.called_custom = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.called_custom = True
            return self[2](F.gelu(self[0](x), approximate="tanh")) * 0.5

    container = nn.Module()
    container.diffusers_tanh = DiffusersFeedForward(approximate="tanh")
    container.diffusers_erf = DiffusersFeedForward(approximate="none")
    container.gpt2 = Gpt2Mlp()
    container.sequential_erf = nn.Sequential(
        nn.Linear(256, 512, dtype=torch.bfloat16),
        nn.GELU(approximate="none"),
        nn.Linear(512, 256, dtype=torch.bfloat16),
    )
    container.custom_seq = CustomSequential()

    original_diffusers_keys = set(container.diffusers_tanh.state_dict().keys())
    nk.patch_model(container, linear_mode="int8", hadamard=True)

    assert isinstance(container.diffusers_tanh, nk.NeonMLP)
    assert set(container.diffusers_tanh.state_dict().keys()) == original_diffusers_keys
    assert container.diffusers_tanh.fc2.mode == "fp8"
    assert not isinstance(container.diffusers_erf, nk.NeonMLP)
    assert isinstance(container.gpt2, nk.NeonMLP)
    assert not isinstance(container.sequential_erf, nk.NeonMLP)
    assert isinstance(container.custom_seq, CustomSequential)
    assert isinstance(container.custom_seq[0], nk.NeonLinear) and isinstance(container.custom_seq[2], nk.NeonLinear)
    with torch.no_grad():
        _ = container.custom_seq(torch.randn(16, 256, dtype=torch.bfloat16))
    assert container.custom_seq.called_custom


def test_sdpa_context_nesting_exception_restore_and_cpu_fallback():
    q = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
    expected = F.scaled_dot_product_attention(q, k, v)

    assert F.scaled_dot_product_attention is _ORIGINAL_SDPA
    with nk.sdpa_context("auto"):
        assert F.scaled_dot_product_attention is not _ORIGINAL_SDPA
        out_outer = F.scaled_dot_product_attention(q, k, v)
        with nk.sdpa_context("sage2"):
            out_inner = F.scaled_dot_product_attention(q, k, v)
    assert F.scaled_dot_product_attention is _ORIGINAL_SDPA
    assert torch.allclose(out_outer, expected, atol=1e-2)
    assert torch.allclose(out_inner, expected, atol=1e-2)

    with pytest.raises(RuntimeError, match="boom"):
        with nk.sdpa_context("flash2"):
            raise RuntimeError("boom")
    assert F.scaled_dot_product_attention is _ORIGINAL_SDPA


def test_input_cache_guard_and_thread_isolation():
    guard_active = False
    modules_module.register_input_cache_guard(lambda: guard_active)
    x = torch.randn(128, 256, dtype=torch.bfloat16)

    calls = 0

    def compute():
        nonlocal calls
        calls += 1
        return torch.ones(4), None

    first = modules_module._get_or_pack_input(x, ("unit",), compute)
    second = modules_module._get_or_pack_input(x, ("unit",), compute)
    assert calls == 1 and first[0] is second[0]

    # Guard active disables both cache read and write
    guard_active = True
    third = modules_module._get_or_pack_input(x, ("unit",), compute)
    assert calls == 2 and third[0] is not first[0]
    guard_active = False

    # Separate thread has its own thread-local input cache
    def worker():
        return modules_module._get_or_pack_input(x, ("unit",), compute)[0]

    with ThreadPoolExecutor(max_workers=1) as executor:
        worker_tensor = executor.submit(worker).result()
    assert calls == 3 and worker_tensor is not first[0]


# -----------------------------------------------------------------------------
# GPU NeonLinear Lifecycle, Input Cache, SDPA Context, Compile & HIPGraph
# -----------------------------------------------------------------------------

@pytest.mark.gpu
def test_neon_linear_lifecycle_dtypes_drop_weight_refresh_and_autograd():
    torch.manual_seed(77)
    device = torch.device("cuda", 0)
    base = nn.Linear(256, 256, bias=True, device=device, dtype=torch.bfloat16)
    linear_fp8 = nk.NeonLinear.from_linear(base, mode="fp8", hadamard=True)

    assert isinstance(linear_fp8, nn.Linear)
    assert linear_fp8._cache.weight_tiled is None
    x_small = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        _ = linear_fp8(x_small)
    assert linear_fp8._cache.weight_tiled is None

    x_fp16 = torch.randn(128, 256, device=device, dtype=torch.float16)
    x_fp32 = torch.randn(128, 256, device=device, dtype=torch.float32)
    with torch.no_grad():
        y_fp16 = linear_fp8(x_fp16)
        y_fp32 = linear_fp8(x_fp32)
        expected_fp16 = F.linear(x_fp16, base.weight.half(), base.bias.half())
    assert linear_fp8._cache.weight_tiled is not None
    assert y_fp16.dtype == torch.float16 and y_fp32.dtype == torch.float32
    assert_close_output(y_fp16, expected_fp16, minimum_cosine=0.99, label="neon_linear_fp16_preserve")

    # .bfloat16() invalidates cache instead of casting FP8 tiled bytes to BF16
    linear_fp8.bfloat16()
    assert linear_fp8._cache.weight_tiled is None
    with torch.no_grad():
        y_bf16 = linear_fp8(x_fp16.bfloat16())
        expected_bf16 = base(x_fp16.bfloat16())
    assert_close_output(y_bf16, expected_bf16, minimum_cosine=0.99, label="neon_linear_after_bfloat16")

    # refresh_packed preserves cached buffer data_ptr in-place (for CUDA/HIPGraph replay)
    pointer_before = linear_fp8._cache.weight_tiled.data_ptr()
    with torch.no_grad():
        linear_fp8.weight.data.mul_(2.0)
    nk.refresh_neon_caches(linear_fp8, device)
    assert linear_fp8._cache.weight_tiled.data_ptr() == pointer_before
    with torch.no_grad():
        y_refreshed = linear_fp8(x_fp16.bfloat16())
        expected_refreshed = F.linear(x_fp16.bfloat16(), linear_fp8.weight, linear_fp8.bias)
    assert_close_output(y_refreshed, expected_refreshed, minimum_cosine=0.99, label="neon_linear_refresh_inplace")

    nk.release_neon_caches(linear_fp8)
    assert linear_fp8._cache.weight_tiled is None

    # drop_weight=True works for both rows >= 64 and rows < 64 fallback
    base_for_drop = nn.Linear(256, 256, bias=True, device=device, dtype=torch.bfloat16)
    linear_dropped = nk.NeonLinear.from_linear(base_for_drop, mode="int8", hadamard=True, drop_weight=True)
    assert linear_dropped.weight is None and linear_dropped._cache.weight_tiled is not None
    with torch.no_grad():
        assert_close_output(
            linear_dropped(x_fp16.bfloat16()),
            base_for_drop(x_fp16.bfloat16()),
            minimum_cosine=0.99,
            label="drop_weight_big",
        )
        assert_close_output(
            linear_dropped(x_small),
            base_for_drop(x_small),
            minimum_cosine=0.99,
            label="drop_weight_small",
        )

    # Autograd guard preserves gradients cleanly
    linear_train = nk.NeonLinear.from_linear(
        nn.Linear(256, 256, device=device, dtype=torch.bfloat16), mode="int8", hadamard=True
    )
    linear_train.weight.requires_grad_(True)
    x_grad = torch.randn(128, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    linear_train(x_grad).sum().backward()
    assert x_grad.grad is not None and linear_train.weight.grad is not None


@pytest.mark.gpu
def test_inference_mode_inplace_mutation_does_not_hit_stale_input_cache():
    torch.manual_seed(9)
    device = torch.device("cuda", 0)
    linear1 = nn.Linear(512, 512, bias=False, device=device, dtype=torch.bfloat16)
    linear2 = nn.Linear(512, 512, bias=False, device=device, dtype=torch.bfloat16)
    neon1 = nk.NeonLinear.from_linear(linear1, mode="int8", hadamard=True)
    neon2 = nk.NeonLinear.from_linear(linear2, mode="int8", hadamard=True)

    with torch.inference_mode():
        z = torch.randn(1, 256, 512, device=device, dtype=torch.bfloat16)
        z_reference = z.clone()
        _ = linear1(z_reference)
        z_reference.addcmul_(torch.randn_like(z_reference) * 5.0, torch.ones(512, device=device, dtype=torch.bfloat16))
        expected = linear2(z_reference)

        _ = neon1(z)
        z.copy_(z_reference)
        actual = neon2(z)
    assert_close_output(actual, expected, minimum_cosine=0.999, label="inference_mode_inplace_mutation")


@pytest.mark.gpu
def test_sdpa_context_gpu_fallbacks_never_recurse():
    torch.manual_seed(11)
    device = torch.device("cuda", 0)
    q = torch.randn(1, 4, 64, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 4, 64, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 4, 64, 64, device=device, dtype=torch.bfloat16)
    mask = torch.zeros(1, 1, 64, 64, device=device, dtype=torch.bfloat16)
    expected_masked = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    with nk.sdpa_context("auto"):
        out_masked = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out_fp16 = F.scaled_dot_product_attention(q.half(), k.half(), v.half())
        out_d192 = F.scaled_dot_product_attention(
            torch.randn(1, 2, 32, 192, device=device, dtype=torch.bfloat16),
            torch.randn(1, 2, 32, 192, device=device, dtype=torch.bfloat16),
            torch.randn(1, 2, 32, 192, device=device, dtype=torch.bfloat16),
        )
        with nk.sdpa_context("sage2"):
            out_nested = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    assert torch.allclose(out_masked, expected_masked, atol=1e-2)
    assert torch.allclose(out_nested, expected_masked, atol=1e-2)
    assert out_fp16.dtype == torch.float16 and out_d192.shape[-1] == 192


@pytest.mark.gpu
@pytest.mark.slow
def test_patched_block_lora_invalidation_compile_and_hipgraph():
    torch.manual_seed(4)

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(512, 1536, bias=True)
            self.mlp = nn.Sequential(nn.Linear(512, 1024), nn.GELU(approximate="tanh"), nn.Linear(1024, 512))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch, length, dimension = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(batch, length, 4, 128).transpose(1, 2)
            k = k.view(batch, length, 4, 128).transpose(1, 2)
            v = v.view(batch, length, 4, 128).transpose(1, 2)
            attention_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, length, dimension)
            return x + self.mlp(attention_out)

    model = TinyBlock().to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(1, 256, 512, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        expected = model(x)

    nk.patch_model(model, linear_mode="bf16")
    assert isinstance(model.qkv, nk.NeonLinear) and isinstance(model.mlp, nk.NeonMLP)

    with torch.no_grad(), nk.sdpa_context("flash2"):
        assert_close_output(model(x), expected, minimum_cosine=0.9995, label="patched_eager")

    # In-place weight update invalidates cached Tile128 weight via _version
    with torch.no_grad():
        model.qkv.weight.add_(0.05)
        expected_after = F.linear(x, model.qkv.weight, model.qkv.bias)
        assert_close_output(model.qkv(x), expected_after, minimum_cosine=0.9995, label="lora_invalidation")

    # torch.compile(fullgraph=True)
    with torch.no_grad(), nk.sdpa_context("flash2"):
        compiled = torch.compile(model, fullgraph=True)
        assert_close_output(compiled(x), model(x), minimum_cosine=0.9995, label="compile_fullgraph")

    # HIPGraph capture and replay
    graph = torch.cuda.CUDAGraph()
    static_x = x.clone()
    with torch.no_grad(), nk.sdpa_context("sage2"):
        _ = model(static_x)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            static_out = model(static_x)
        graph.replay()
        torch.cuda.synchronize()
        assert_close_output(static_out, model(static_x), minimum_cosine=0.9999, label="hipgraph_replay")
