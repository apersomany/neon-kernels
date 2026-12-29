from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import neon_kernels as nk
from neon_kernels import comfyui as comfyui_module
from helpers import (
    FakeComfyWrapper,
    FakeDiffusersAttention,
    FakeMixedPrecisionLinear,
    FakeModelPatcher,
    TinyTransformerBlock,
    assert_close_output,
    is_module_compiled,
)


# -----------------------------------------------------------------------------
# Diffusers Integration (CPU + GPU)
# -----------------------------------------------------------------------------

def test_diffusers_attention_processor_guards_and_happy_paths():
    torch.manual_seed(0)
    processor = nk.DiffusersAttentionProcessor(backend="auto")

    class JointStub:
        add_q_proj = object()

    with pytest.raises(ValueError, match="rotary"):
        processor(JointStub(), torch.randn(1, 16, 64), image_rotary_emb=(1, 2))
    with pytest.raises(ValueError, match="rotary"):
        processor(JointStub(), torch.randn(1, 16, 64), rotary_emb=(1, 2))
    with pytest.raises(ValueError, match="joint"):
        processor(JointStub(), torch.randn(1, 16, 64))

    bad_qk_norm = FakeDiffusersAttention(dimension=128, heads=2, with_qk_norm=True, qk_norm_shape=128)
    with pytest.raises(ValueError, match="per-head QK norm"):
        processor(bad_qk_norm, torch.randn(1, 16, 128, dtype=torch.bfloat16))

    # 3D self-attention with QK-norm, residual, rescale_output_factor, and attention_mask
    attn_self = FakeDiffusersAttention(
        dimension=128, heads=2, with_qk_norm=True, residual_connection=True, rescale_output_factor=2.0
    ).eval()
    x = torch.randn(2, 16, 128, dtype=torch.bfloat16)
    mask = torch.zeros(2, 16, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        out_self = processor(attn_self, x, attention_mask=mask)
    assert out_self.shape == x.shape and out_self.dtype == x.dtype

    # 4D spatial input + cross-attention + to_out=None
    attn_cross = FakeDiffusersAttention(dimension=128, heads=2, cross_dimension=64, with_to_out=False).eval()
    x_4d = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    context = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        out_4d = processor(attn_cross, x_4d, encoder_hidden_states=context)
    assert out_4d.shape == x_4d.shape


def test_register_diffusers_attention_backends_mock_registry(monkeypatch):
    fake_registry = types.SimpleNamespace(_backends={})
    fake_dispatch = types.ModuleType("diffusers.models.attention_dispatch")
    fake_dispatch._AttentionBackendRegistry = fake_registry  # type: ignore[attr-defined]
    fake_models = types.ModuleType("diffusers.models")
    fake_models.attention_dispatch = fake_dispatch  # type: ignore[attr-defined]
    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.models = fake_models  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.models", fake_models)
    monkeypatch.setitem(sys.modules, "diffusers.models.attention_dispatch", fake_dispatch)

    registered = nk.register_diffusers_attention_backends()
    assert registered == ["neon", "neon_flash2", "neon_sage2"]
    assert set(fake_registry._backends.keys()) == {"neon", "neon_flash2", "neon_sage2"}

    # Registered backend accepts BSHD [B, S, H, D] and returns BSHD [B, S, H, D]
    q = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16)
    out = fake_registry._backends["neon"](q, q, q)
    assert out.shape == q.shape


# -----------------------------------------------------------------------------
# HuggingFace Transformers Integration (CPU Mock + Live GPU)
# -----------------------------------------------------------------------------

def test_register_transformers_attention_mock_paths(monkeypatch):
    fake_registry: dict[str, object] = {}
    fake_modeling = types.ModuleType("transformers.modeling_utils")
    fake_modeling.ALL_ATTENTION_FUNCTIONS = fake_registry  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.modeling_utils = fake_modeling  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", fake_modeling)
    monkeypatch.delitem(sys.modules, "transformers.integrations.sdpa_attention", raising=False)

    registered = nk.register_transformers_attention()
    assert registered == ["neon", "neon_bf16", "neon_flash2", "neon_sage2"]
    fn = fake_registry["neon"]

    module = nn.Module()
    module.is_causal = True

    # 1. Decode step (Sq=1, Skv=8): must be non-causal and NOT slice K/V
    q_decode = torch.randn(1, 4, 1, 64, dtype=torch.bfloat16)
    k_decode = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16)
    v_decode = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16)
    out_decode, weights = fn(module, q_decode, k_decode, v_decode, attention_mask=None)
    expected_decode = F.scaled_dot_product_attention(q_decode, k_decode, v_decode, is_causal=False, enable_gqa=True).transpose(1, 2)
    assert weights is None and torch.allclose(out_decode, expected_decode, atol=1e-2)

    # 2. Empty-cache causal prefill with Skv > Sq slices K/V to Sq
    q_prefill = torch.randn(1, 4, 6, 64, dtype=torch.bfloat16)
    k_prefill = torch.randn(1, 4, 10, 64, dtype=torch.bfloat16)
    v_prefill = torch.randn(1, 4, 10, 64, dtype=torch.bfloat16)
    out_prefill, _ = fn(module, q_prefill, k_prefill, v_prefill, attention_mask=None)
    expected_prefill = F.scaled_dot_product_attention(
        q_prefill, k_prefill[:, :, :6], v_prefill[:, :, :6], is_causal=True
    ).transpose(1, 2)
    assert torch.allclose(out_prefill, expected_prefill, atol=1e-2)

    # 3. position_bias fallback path
    position_bias = torch.randn(1, 4, 6, 6, dtype=torch.bfloat16) * 0.1
    out_bias, _ = fn(module, q_prefill, k_prefill[:, :, :6], v_prefill[:, :, :6], attention_mask=None, position_bias=position_bias)
    assert out_bias.shape == (1, 6, 4, 64)


@pytest.mark.gpu
def test_transformers_live_gqa_attention():
    transformers_modeling = pytest.importorskip("transformers.modeling_utils")
    registered = nk.register_transformers_attention()
    assert "neon" in registered and "neon" in transformers_modeling.ALL_ATTENTION_FUNCTIONS

    device = torch.device("cuda", 0)
    module = nn.Module()
    module.is_causal = True
    q = torch.randn(1, 8, 128, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 128, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 128, 64, device=device, dtype=torch.bfloat16)
    out, weights = transformers_modeling.ALL_ATTENTION_FUNCTIONS["neon"](module, q, k, v, attention_mask=None)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).transpose(1, 2)
    assert weights is None
    assert_close_output(out, expected, minimum_cosine=0.999, label="transformers_live_gqa")


# -----------------------------------------------------------------------------
# ComfyUI Pure-CPU Unit Tests (No ComfyUI Checkout Required)
# -----------------------------------------------------------------------------

def test_comfyui_node_schema_and_mappings():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    for module_name, init_path in (
        ("neon_comfyui_node_test", os.path.join(repo_root, "comfyui_node", "__init__.py")),
        ("neon_comfyui_root_test", os.path.join(repo_root, "__init__.py")),
    ):
        spec = importlib.util.spec_from_file_location(
            module_name,
            init_path,
            submodule_search_locations=[os.path.dirname(init_path)],
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(module_name, None)

        assert "NeonPatchModel" in module.NODE_CLASS_MAPPINGS
        required = module.NeonPatchModel.INPUT_TYPES()["required"]
        assert set(required["attention"][0]) == {"auto", "sage2", "flash2", "none"}
        assert set(required["linear_mode"][0]) == {"int8", "fp8", "bf16", "none"}


def test_comfyui_patcher_guards_dynamic_lowvram_embedder_and_guard_filter(monkeypatch):
    monkeypatch.setattr(comfyui_module, "is_rdna4_available", lambda _d=None: True)

    # 1. Volatile transformer_options guard filter strips only volatile keys
    entries = [
        types.SimpleNamespace(name="transformer_options['block_index']"),
        types.SimpleNamespace(name="transformer_options['sigmas']"),
        types.SimpleNamespace(name="transformer_options['torus']"),
        types.SimpleNamespace(name="transformer_options['patches_replace']"),
    ]
    assert comfyui_module._skip_volatile_transformer_options_guards(entries) == [False, False, True, True]

    # 2. Quantized model with BF16 text_embedder/llm_adapter blocks must NOT downgrade ModelPatcherDynamic
    class QuantizedWithTextEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.text_embedder = nn.Module()
            self.text_embedder.blocks = nn.ModuleList([TinyTransformerBlock(256)])
            self.llm_adapter = nn.Module()
            self.llm_adapter.blocks = nn.ModuleList([TinyTransformerBlock(256)])
            quantized_block = nn.Module()
            quantized_block.proj = FakeMixedPrecisionLinear(256, 256, quantized=True)
            self.layers = nn.ModuleList([quantized_block])

    dynamic_quantized = FakeModelPatcher(
        FakeComfyWrapper(QuantizedWithTextEmbedder()),
        dynamic=True,
        cached_patcher_init=(object, ()),
    )
    patched_q = nk.patch_comfyui_model(
        dynamic_quantized, attention="auto", linear_mode="int8", hadamard=True, compile_blocks=True
    )
    assert dynamic_quantized.clone_disable_dynamic_calls == [False]
    assert patched_q.is_dynamic() is True
    assert len(patched_q.object_patches) == 0

    # 3. BF16 dynamic model with compilable blocks requests disable_dynamic=True
    class PlainModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([TinyTransformerBlock(256)])

    dynamic_bf16 = FakeModelPatcher(
        FakeComfyWrapper(PlainModel()),
        dynamic=True,
        cached_patcher_init=(object, ()),
    )
    patched_bf16 = nk.patch_comfyui_model(
        dynamic_bf16, attention="none", linear_mode="int8", hadamard=True, compile_blocks=True
    )
    assert dynamic_bf16.clone_disable_dynamic_calls == [True]
    assert patched_bf16.is_dynamic() is False

    # 4. _can_compile_patcher blocks dynamic and model_lowvram patchers
    assert comfyui_module._can_compile_patcher(dynamic_bf16) is False
    lowvram_patcher = FakeModelPatcher(FakeComfyWrapper(PlainModel(), lowvram=True), dynamic=False)
    assert comfyui_module._can_compile_patcher(lowvram_patcher) is False
    normal_patcher = FakeModelPatcher(FakeComfyWrapper(PlainModel(), lowvram=False), dynamic=False)
    assert comfyui_module._can_compile_patcher(normal_patcher) is True

    # 5. Re-patching deduplicates callbacks under key "neon_kernels"
    first_patched = nk.patch_comfyui_model(normal_patcher, attention="none", linear_mode="bf16", compile_blocks=False)
    second_patched = nk.patch_comfyui_model(first_patched, attention="none", linear_mode="bf16", compile_blocks=False)
    for event_callbacks in second_patched.callbacks.values():
        assert len(event_callbacks.get("neon_kernels", [])) <= 1


def test_comfyui_operations_wraps_plain_and_skips_quantized():
    class BaseOperations:
        Linear = nn.Linear

    operations = nk.comfyui_operations(BaseOperations, linear_mode="bf16", hadamard=False)
    layer = operations.Linear(256, 256, dtype=torch.bfloat16)
    x = torch.randn(32, 256, dtype=torch.bfloat16)
    with torch.no_grad():
        out = layer(x)
    assert out.shape == x.shape

    # Pre-quantized layer must bypass Neon cleanly
    layer.quant_format = "int8_tensorwise"
    assert layer._can_use_neon(x) is False


# -----------------------------------------------------------------------------
# ComfyUI GPU Attention & Operations Tests
# -----------------------------------------------------------------------------

@pytest.mark.gpu
def test_comfyui_attention_gpu_paths_and_container_early_free():
    torch.manual_seed(18)
    device = torch.device("cuda", 0)
    attention_function = nk.comfyui_attention("auto")

    # 1. Truly non-contiguous input (chunk(3) strided) + FP32 attn_precision + float mask
    qkv = torch.randn(1, 256, 3 * 512, device=device, dtype=torch.bfloat16)
    q_s, k_s, v_s = qkv.chunk(3, dim=-1)
    assert not q_s.is_contiguous()
    mask_bf16 = torch.zeros(1, 256, 256, device=device, dtype=torch.bfloat16)
    out_fp32 = attention_function(q_s, k_s, v_s, heads=4, mask=mask_bf16, attn_precision=torch.float32)
    expected_fp32 = F.scaled_dot_product_attention(
        q_s.reshape(1, 256, 4, 128).transpose(1, 2).float(),
        k_s.reshape(1, 256, 4, 128).transpose(1, 2).float(),
        v_s.reshape(1, 256, 4, 128).transpose(1, 2).float(),
        attn_mask=mask_bf16[:, None].float(),
    ).transpose(1, 2).reshape(1, 256, 512).to(torch.bfloat16)
    assert out_fp32.dtype == torch.bfloat16
    assert_close_output(out_fp32, expected_fp32, minimum_cosine=0.9999, label="comfyui_fp32_mask_strided")

    # 2. low_precision_attention=False forces exact flash2 path even for long sequences
    q_long = torch.randn(1, 1536, 512, device=device, dtype=torch.bfloat16)
    k_long = torch.randn(1, 1536, 512, device=device, dtype=torch.bfloat16)
    v_long = torch.randn(1, 1536, 512, device=device, dtype=torch.bfloat16)
    out_lossless = attention_function(q_long, k_long, v_long, heads=4, low_precision_attention=False)
    expected_long = F.scaled_dot_product_attention(
        q_long.view(1, 1536, 4, 128).transpose(1, 2).float(),
        k_long.view(1, 1536, 4, 128).transpose(1, 2).float(),
        v_long.view(1, 1536, 4, 128).transpose(1, 2).float(),
    ).transpose(1, 2).reshape(1, 1536, 512)
    assert_close_output(out_lossless, expected_long, minimum_cosine=0.9998, label="comfyui_low_precision_false")

    # 3. Container protocol at S=1536 exercises _sage_attention_release_inputs
    if hasattr(attention_function, "container_function") and attention_function.container_function is not None:
        from comfy.ldm.modules.attention import AttentionTensorContainer

        container_q = AttentionTensorContainer(q_long.clone())
        container_k = AttentionTensorContainer(k_long.clone())
        container_v = AttentionTensorContainer(v_long.clone())
        out_container = attention_function(container_q, container_k, container_v, heads=4)
        assert container_q.tensor is None and container_k.tensor is None and container_v.tensor is None
        assert_close_output(out_container, expected_long, minimum_cosine=0.999, label="comfyui_container_sage2")


# -----------------------------------------------------------------------------
# Live ComfyUI Checkout Integration Tests
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.comfyui
@pytest.mark.slow
def test_comfyui_lora_branch_isolation_and_lifecycle():
    import comfy.lora as comfy_lora
    import comfy.model_patcher as model_patcher_module
    import comfy.ops as comfy_ops
    from comfy.patcher_extension import CallbacksMP

    torch.manual_seed(8)
    device = torch.device("cuda", 0)

    class ToyDiffusionModel(nn.Module):
        def __init__(self):
            super().__init__()
            block = nn.Module()
            block.q_proj = comfy_ops.disable_weight_init.Linear(512, 512, bias=False, dtype=torch.bfloat16)
            block.mlp = nn.Sequential(
                comfy_ops.disable_weight_init.Linear(512, 1024, bias=False, dtype=torch.bfloat16),
                nn.GELU(),
                comfy_ops.disable_weight_init.Linear(1024, 512, bias=False, dtype=torch.bfloat16),
            )
            self.blocks = nn.ModuleList([block])
            for parameter in self.parameters():
                nn.init.normal_(parameter, std=0.05)

        def forward(self, x: torch.Tensor, transformer_options: dict | None = None) -> torch.Tensor:
            block = self.blocks[0]
            return block.mlp(block.q_proj(x))

    x = torch.randn(1, 256, 512, device=device, dtype=torch.bfloat16)
    lora_state_dict = {
        "lora_unet_blocks_0_q_proj.lora_up.weight": torch.randn(512, 16, dtype=torch.bfloat16) * 0.2,
        "lora_unet_blocks_0_q_proj.lora_down.weight": torch.randn(16, 512, dtype=torch.bfloat16) * 0.2,
        "lora_unet_blocks_0_q_proj.alpha": torch.tensor(16.0, dtype=torch.bfloat16),
        "lora_unet_blocks_0_mlp_0.lora_up.weight": torch.randn(1024, 16, dtype=torch.bfloat16) * 0.2,
        "lora_unet_blocks_0_mlp_0.lora_down.weight": torch.randn(16, 512, dtype=torch.bfloat16) * 0.2,
        "lora_unet_blocks_0_mlp_0.alpha": torch.tensor(16.0, dtype=torch.bfloat16),
    }

    reference_wrapper = FakeComfyWrapper(ToyDiffusionModel())
    key_map = comfy_lora.model_lora_keys_unet(reference_wrapper, {})
    lora_patches = comfy_lora.load_lora(lora_state_dict, key_map)
    assert len(lora_patches) == 2
    base_state = {k: v.clone() for k, v in reference_wrapper.state_dict().items()}

    reference_patcher = model_patcher_module.ModelPatcher(
        reference_wrapper, load_device=device, offload_device=torch.device("cpu")
    )
    reference_patcher.patch_model(device_to=device)
    with torch.no_grad():
        base_out = reference_wrapper(x).clone()
    reference_patcher.unpatch_model(device_to=torch.device("cpu"))
    reference_patcher.add_patches(lora_patches, strength_patch=1.0)
    reference_patcher.patch_model(device_to=device)
    with torch.no_grad():
        lora_reference_out = reference_wrapper(x).clone()
    reference_patcher.unpatch_model(device_to=torch.device("cpu"))
    assert F.cosine_similarity(base_out.float().flatten(), lora_reference_out.float().flatten(), dim=0).item() < 0.85

    # Branch isolation + LoRA + ON_CLEANUP compile persistence + ON_APPLY_HOOKS + ON_DETACH cache release
    wrapper = FakeComfyWrapper(ToyDiffusionModel())
    wrapper.load_state_dict(base_state)
    base_patcher = model_patcher_module.ModelPatcher(wrapper, load_device=device, offload_device=torch.device("cpu"))
    neon_patcher = nk.patch_comfyui_model(
        base_patcher, attention="none", linear_mode="int8", hadamard=True, compile_blocks=True
    )
    assert not isinstance(wrapper.diffusion_model.blocks[0].q_proj, nk.NeonLinear)

    lora_patcher = neon_patcher.clone()
    lora_patcher.add_patches(lora_patches, strength_patch=1.0)
    with torch.inference_mode():
        lora_patcher.patch_model(device_to=device)
        assert isinstance(wrapper.diffusion_model.blocks[0].q_proj, nk.NeonLinear)
        neon_lora_out = wrapper(x).clone()
    assert_close_output(neon_lora_out, lora_reference_out, minimum_cosine=0.995, label="comfyui_standard_lora")

    # ON_CLEANUP preserves compiled block for next generation
    assert is_module_compiled(wrapper.diffusion_model.blocks[0])
    lora_patcher.cleanup()
    assert is_module_compiled(wrapper.diffusion_model.blocks[0])
    lora_patcher.pre_run()
    assert is_module_compiled(wrapper.diffusion_model.blocks[0])

    # Resident compaction parks raw BF16 weight on CPU while keeping packed Tile128 weight on GPU
    assert wrapper.diffusion_model.blocks[0].q_proj.weight.device == torch.device("cpu")
    assert wrapper.diffusion_model.blocks[0].q_proj.has_resident_packed(device)

    # ON_APPLY_HOOKS refreshes packed weight after data.mul_ (no _version bump)
    with torch.no_grad():
        wrapper.diffusion_model.blocks[0].q_proj.weight.data.mul_(2.0)
    for callback in lora_patcher.get_all_callbacks(CallbacksMP.ON_APPLY_HOOKS):
        callback(lora_patcher, None)
    with torch.no_grad():
        scaled_out = wrapper.diffusion_model.blocks[0].q_proj(x)
        expected_scaled = F.linear(x, wrapper.diffusion_model.blocks[0].q_proj.weight.to(device))
        wrapper.diffusion_model.blocks[0].q_proj.weight.data.div_(2.0)
    assert_close_output(scaled_out, expected_scaled, minimum_cosine=0.995, label="comfyui_on_apply_hooks")

    # ON_DETACH restores original module AND releases cached Tile128 weights in object_patches
    patched_q_proj = lora_patcher.object_patches["diffusion_model.blocks.0.q_proj"]
    assert patched_q_proj._cache.weight_tiled is not None
    lora_patcher.detach()
    assert not isinstance(wrapper.diffusion_model.blocks[0].q_proj, nk.NeonLinear)
    assert patched_q_proj._cache.weight_tiled is None

    # Low-VRAM weight_function LoRA path
    lora_patcher.patch_model(device_to=device, lowvram_model_memory=1)
    assert len(wrapper.diffusion_model.blocks[0].q_proj.weight_function) > 0
    with torch.no_grad():
        lowvram_out = wrapper(x).clone()
    assert_close_output(lowvram_out, lora_reference_out, minimum_cosine=0.995, label="comfyui_lowvram_lora")
    lora_patcher.detach()


@pytest.mark.gpu
@pytest.mark.comfyui
@pytest.mark.slow
def test_comfyui_lora_bypass_removal_and_dynamic_vram():
    import comfy.lora as comfy_lora
    import comfy.model_management as model_management
    import comfy.model_patcher as model_patcher_module
    import comfy.ops as comfy_ops

    torch.manual_seed(123)
    device = torch.device("cuda", 0)

    class ToyDiffusionModel(nn.Module):
        def __init__(self):
            super().__init__()
            block = nn.Module()
            block.q_proj = comfy_ops.disable_weight_init.Linear(512, 512, bias=False, dtype=torch.bfloat16)
            block.mlp = nn.Sequential(
                comfy_ops.disable_weight_init.Linear(512, 1024, bias=False, dtype=torch.bfloat16),
                nn.GELU(approximate="tanh"),
                comfy_ops.disable_weight_init.Linear(1024, 512, bias=False, dtype=torch.bfloat16),
            )
            self.blocks = nn.ModuleList([block])
            for parameter in self.parameters():
                nn.init.normal_(parameter, std=0.05)

        def forward(self, x: torch.Tensor, transformer_options: dict | None = None) -> torch.Tensor:
            block = self.blocks[0]
            return block.mlp(block.q_proj(x))

    class ComfyModelWrapper(FakeComfyWrapper):
        def __init__(self, diffusion_model: nn.Module):
            super().__init__(diffusion_model)
            self.current_weight_patches_uuid = None
            self.model_loaded_weight_memory = 0
            self.model_offload_buffer_memory = 0
            self.lowvram_patch_counter = 0
            self.comfy_writable = False

        def memory_required(self, input_shape=None) -> int:
            return 64 * 1024 * 1024

        def model_dtype(self) -> torch.dtype:
            return torch.bfloat16

    x = torch.randn(1, 256, 512, device=device, dtype=torch.bfloat16)
    lora_state_dict = {
        "lora_unet_blocks_0_q_proj.lora_up.weight": torch.randn(512, 16, dtype=torch.bfloat16) * 0.25,
        "lora_unet_blocks_0_q_proj.lora_down.weight": torch.randn(16, 512, dtype=torch.bfloat16) * 0.25,
        "lora_unet_blocks_0_q_proj.alpha": torch.tensor(16.0, dtype=torch.bfloat16),
        "lora_unet_blocks_0_mlp_0.lora_up.weight": torch.randn(1024, 16, dtype=torch.bfloat16) * 0.25,
        "lora_unet_blocks_0_mlp_0.lora_down.weight": torch.randn(16, 512, dtype=torch.bfloat16) * 0.25,
        "lora_unet_blocks_0_mlp_0.alpha": torch.tensor(16.0, dtype=torch.bfloat16),
    }

    reference_wrapper = ComfyModelWrapper(ToyDiffusionModel())
    base_state = {key: value.clone() for key, value in reference_wrapper.state_dict().items()}
    key_map = comfy_lora.model_lora_keys_unet(reference_wrapper, {})
    lora_patches = comfy_lora.load_lora(lora_state_dict, key_map)
    assert len(lora_patches) == 2

    def run_loaded(patcher) -> torch.Tensor:
        model_management.load_models_gpu([patcher])
        patcher.pre_run()
        with torch.inference_mode():
            output = patcher.model(
                x, transformer_options=patcher.model_options.get("transformer_options")
            ).clone()
        patcher.cleanup()
        return output

    expected_keys = {"diffusion_model.blocks.0.q_proj", "diffusion_model.blocks.0.mlp"}
    try:
        reference_base = model_patcher_module.ModelPatcher(
            reference_wrapper, load_device=device, offload_device=torch.device("cpu")
        )
        base_out = run_loaded(reference_base)
        reference_lora = reference_base.clone()
        reference_lora.add_patches(lora_patches, strength_patch=1.0)
        lora_out = run_loaded(reference_lora)
        model_management.unload_all_models()
        assert F.cosine_similarity(base_out.float().flatten(), lora_out.float().flatten(), dim=0).item() < 0.80

        # 1. Standard ModelPatcher: live LoRA -> Neon (no double-LoRA), LoRA bypass, Neon bypass, Neon->LoRA, inplace
        standard_wrapper = ComfyModelWrapper(ToyDiffusionModel())
        standard_wrapper.load_state_dict(base_state)
        base_patcher = model_patcher_module.ModelPatcher(
            standard_wrapper, load_device=device, offload_device=torch.device("cpu")
        )
        lora_patcher = base_patcher.clone()
        lora_patcher.add_patches(lora_patches, strength_patch=1.0)

        assert_close_output(run_loaded(lora_patcher), lora_out, minimum_cosine=0.9999, label="std_lora")
        lora_neon = nk.patch_comfyui_model(lora_patcher, attention="none", linear_mode="bf16", compile_blocks=False)
        assert set(lora_neon.object_patches.keys()) == expected_keys
        assert_close_output(run_loaded(lora_neon), lora_out, minimum_cosine=0.9995, label="std_live_lora_to_neon")

        base_neon = nk.patch_comfyui_model(
            base_patcher, attention="none", linear_mode="int8", hadamard=True, compile_blocks=False
        )
        assert set(base_neon.object_patches.keys()) == expected_keys
        assert_close_output(run_loaded(base_neon), base_out, minimum_cosine=0.995, label="std_bypass_lora")
        assert_close_output(run_loaded(lora_patcher), lora_out, minimum_cosine=0.9999, label="std_bypass_neon_to_lora")

        # Live LoRA without Neon -> bypass LoRA + enable Neon must not capture LoRA-merged weight
        base_neon_after_live_lora = nk.patch_comfyui_model(
            base_patcher, attention="none", linear_mode="bf16", compile_blocks=False
        )
        assert_close_output(
            run_loaded(base_neon_after_live_lora), base_out, minimum_cosine=0.9995, label="std_live_lora_bypass_to_neon"
        )

        # UNET -> Neon -> LoRA -> repeat same model (detach(unpatch_all=False)) -> bypass LoRA -> re-enable -> bypass Neon
        neon_first = nk.patch_comfyui_model(
            base_patcher, attention="none", linear_mode="int8", hadamard=True, compile_blocks=True
        )
        neon_then_lora = neon_first.clone()
        neon_then_lora.add_patches(lora_patches, strength_patch=1.0)
        assert_close_output(run_loaded(neon_then_lora), lora_out, minimum_cosine=0.995, label="std_neon_then_lora")
        q_proj_after_run1 = standard_wrapper.diffusion_model.blocks[0].q_proj
        assert q_proj_after_run1.has_resident_packed(device)
        assert_close_output(run_loaded(neon_then_lora), lora_out, minimum_cosine=0.995, label="std_neon_then_lora_run2")
        assert standard_wrapper.diffusion_model.blocks[0].q_proj.has_resident_packed(device)
        assert_close_output(run_loaded(neon_first), base_out, minimum_cosine=0.995, label="std_neon_then_lora_bypass")
        assert_close_output(run_loaded(neon_then_lora), lora_out, minimum_cosine=0.995, label="std_neon_then_lora_reenable")
        assert_close_output(run_loaded(lora_patcher), lora_out, minimum_cosine=0.9999, label="std_neon_then_lora_bypass_neon")
        model_management.unload_all_models()

        # weight_inplace_update=True live LoRA -> Neon(m1) and Neon(m0)
        inplace_wrapper = ComfyModelWrapper(ToyDiffusionModel())
        inplace_wrapper.load_state_dict(base_state)
        inplace_base = model_patcher_module.ModelPatcher(
            inplace_wrapper, load_device=device, offload_device=torch.device("cpu"), weight_inplace_update=True
        )
        inplace_lora = inplace_base.clone()
        inplace_lora.add_patches(lora_patches, strength_patch=1.0)
        assert_close_output(run_loaded(inplace_lora), lora_out, minimum_cosine=0.9999, label="inplace_lora")
        inplace_lora_neon = nk.patch_comfyui_model(inplace_lora, attention="none", linear_mode="bf16")
        assert_close_output(run_loaded(inplace_lora_neon), lora_out, minimum_cosine=0.9995, label="inplace_live_lora_neon")
        inplace_base_neon = nk.patch_comfyui_model(inplace_base, attention="none", linear_mode="bf16")
        assert_close_output(run_loaded(inplace_base_neon), base_out, minimum_cosine=0.9995, label="inplace_bypass_lora_neon")
        model_management.unload_all_models()

        # 2. ModelPatcherDynamic (compile_blocks=False): bypasses + VBAR/HostBuffer stability across 10 toggles
        if hasattr(model_patcher_module, "ModelPatcherDynamic"):
            try:
                import comfy_aimdo.control as aimdo_control

                aimdo_control.init()
                aimdo_control.init_device(0)
            except Exception:
                aimdo_control = None

            if aimdo_control is not None:
                dynamic_wrapper = ComfyModelWrapper(ToyDiffusionModel())
                dynamic_wrapper.load_state_dict(base_state)
                dynamic_base = model_patcher_module.ModelPatcherDynamic(
                    dynamic_wrapper, load_device=device, offload_device=torch.device("cpu")
                )
                dynamic_lora = dynamic_base.clone()
                dynamic_lora.add_patches(lora_patches, strength_patch=1.0)

                dynamic_lora_neon = nk.patch_comfyui_model(
                    dynamic_lora, attention="none", linear_mode="int8", hadamard=True, compile_blocks=False
                )
                assert_close_output(run_loaded(dynamic_lora_neon), lora_out, minimum_cosine=0.995, label="dyn_lora_neon")
                dyn_q_proj = dynamic_wrapper.diffusion_model.blocks[0].q_proj
                assert isinstance(dyn_q_proj._cache.key, tuple) and dyn_q_proj._cache.key[0] == "vbar_inplace"
                assert dyn_q_proj._cache.weight_tiled.data_ptr() == dyn_q_proj._v_weight.data_ptr()
                # Second consecutive run keeps VBAR in-place cache without double-packing
                assert_close_output(run_loaded(dynamic_lora_neon), lora_out, minimum_cosine=0.995, label="dyn_lora_neon_run2")
                assert isinstance(dyn_q_proj._cache.key, tuple) and dyn_q_proj._cache.key[0] == "vbar_inplace"
                vbar = dynamic_base._vbar_get(create=False)
                assert vbar is not None
                offset_after_int8 = vbar.offset

                dynamic_base_neon = nk.patch_comfyui_model(
                    dynamic_base, attention="none", linear_mode="int8", hadamard=True, compile_blocks=False
                )
                assert set(dynamic_base_neon.object_patches.keys()) == expected_keys
                assert_close_output(run_loaded(dynamic_base_neon), base_out, minimum_cosine=0.995, label="dyn_bypass_lora")
                assert vbar.offset == offset_after_int8
                assert_close_output(run_loaded(dynamic_lora), lora_out, minimum_cosine=0.9999, label="dyn_bypass_neon")

                first_bf16 = nk.patch_comfyui_model(dynamic_lora, attention="none", linear_mode="bf16")
                assert_close_output(run_loaded(first_bf16), lora_out, minimum_cosine=0.9995, label="dyn_bf16_first")
                stable_offset = vbar.offset
                stable_pin_count = len(dynamic_wrapper.dynamic_pins[device]["weights"][1])
                for step in range(10):
                    source = dynamic_base if step % 2 == 0 else dynamic_lora
                    expected = base_out if step % 2 == 0 else lora_out
                    toggled = nk.patch_comfyui_model(source, attention="none", linear_mode="bf16")
                    assert set(toggled.object_patches.keys()) == expected_keys
                    assert_close_output(run_loaded(toggled), expected, minimum_cosine=0.999, label=f"dyn_toggle_{step}")
                assert vbar.offset == stable_offset
                assert len(dynamic_wrapper.dynamic_pins[device]["weights"][1]) == stable_pin_count
                model_management.unload_all_models()

                # 3. ModelPatcherDynamic (compile_blocks=True): single shared non-dynamic delegate across LoRA toggles
                factory_calls = 0

                def make_patcher(disable_dynamic: bool = False):
                    nonlocal factory_calls
                    factory_calls += 1
                    wrapper_instance = ComfyModelWrapper(ToyDiffusionModel())
                    wrapper_instance.load_state_dict(base_state)
                    patcher_cls = (
                        model_patcher_module.ModelPatcher
                        if disable_dynamic
                        else model_patcher_module.ModelPatcherDynamic
                    )
                    created = patcher_cls(
                        wrapper_instance, load_device=device, offload_device=torch.device("cpu")
                    )
                    created.cached_patcher_init = (make_patcher, ())
                    return created

                compiled_base = make_patcher(disable_dynamic=False)
                compiled_lora = compiled_base.clone()
                compiled_lora.add_patches(lora_patches, strength_patch=1.0)
                assert factory_calls == 1

                compiled_lora_neon = nk.patch_comfyui_model(
                    compiled_lora, attention="none", linear_mode="int8", hadamard=True, compile_blocks=True
                )
                assert factory_calls == 2
                assert_close_output(run_loaded(compiled_lora_neon), lora_out, minimum_cosine=0.995, label="dyn_compile_lora")

                compiled_base_neon = nk.patch_comfyui_model(
                    compiled_base, attention="none", linear_mode="int8", hadamard=True, compile_blocks=True
                )
                assert factory_calls == 2
                assert set(compiled_base_neon.object_patches.keys()) == expected_keys
                assert_close_output(run_loaded(compiled_base_neon), base_out, minimum_cosine=0.995, label="dyn_compile_bypass_lora")

                compiled_lora_bf16 = nk.patch_comfyui_model(
                    compiled_lora, attention="none", linear_mode="bf16", compile_blocks=True
                )
                assert factory_calls == 2
                assert_close_output(run_loaded(compiled_lora_bf16), lora_out, minimum_cosine=0.9995, label="dyn_compile_reenable_lora")
                assert_close_output(run_loaded(compiled_lora), lora_out, minimum_cosine=0.9999, label="dyn_compile_bypass_neon")
    finally:
        model_management.unload_all_models()


@pytest.mark.gpu
@pytest.mark.comfyui
@pytest.mark.slow
def test_comfyui_moss_image_quantized_and_bf16():
    import comfy.model_patcher as model_patcher_module
    import comfy.ops as comfy_ops
    from comfy.ldm.moss_image.model import MOSSImage
    from comfy.quant_ops import QuantizedTensor

    torch.manual_seed(41)
    device = torch.device("cuda", 0)
    x = torch.randn(1, 128, 8, 8, dtype=torch.bfloat16, device=device)
    timestep = torch.tensor([0.5], dtype=torch.bfloat16, device=device)
    context = torch.randn(1, 16, 512, dtype=torch.bfloat16, device=device)
    context_bias_f32 = torch.zeros(1, 16, dtype=torch.float32, device=device)

    # 1. Pre-quantized MOSSImage: 0 object patches, 0 compiled blocks (including text_embedder.blocks)
    model_quantized = MOSSImage(
        dim=512,
        ffn_dim=1024,
        num_heads=4,
        num_layers=2,
        text_dim=512,
        latent_channels=128,
        fused_qkv=True,
        dtype=torch.bfloat16,
        device=device,
        operations=comfy_ops.disable_weight_init,
    ).eval()
    with torch.no_grad():
        for parameter in model_quantized.parameters():
            nn.init.normal_(parameter, 0.0, 0.02) if parameter.ndim >= 2 else nn.init.zeros_(parameter)
        for layer in model_quantized.layers:
            for linear_module in layer.proj.values():
                quantized_weight = QuantizedTensor.from_float(
                    linear_module.weight.data,
                    "TensorWiseINT8Layout",
                    per_channel=True,
                    convrot=True,
                    convrot_groupsize=256,
                )
                linear_module.weight = nn.Parameter(quantized_weight, requires_grad=False)
    with torch.inference_mode():
        expected_quantized = model_quantized(x, timestep, context, context_attention_bias=context_bias_f32)

    patcher_quantized = model_patcher_module.ModelPatcher(
        FakeComfyWrapper(model_quantized), load_device=device, offload_device=torch.device("cpu")
    )
    patched_quantized = nk.patch_comfyui_model(
        patcher_quantized, attention="auto", linear_mode="int8", hadamard=True, compile_blocks=True
    )
    assert len(patched_quantized.object_patches) == 0
    patched_quantized.patch_model(device_to=device)
    with torch.inference_mode():
        assert all(not is_module_compiled(layer) for layer in model_quantized.layers)
        assert all(not is_module_compiled(block) for block in model_quantized.text_embedder.blocks)
        actual_quantized = model_quantized(
            x,
            timestep,
            context,
            transformer_options=patched_quantized.model_options["transformer_options"],
            context_attention_bias=context_bias_f32,
        )
    patched_quantized.detach()
    assert_close_output(actual_quantized, expected_quantized, minimum_cosine=0.999, label="moss_quantized")

    # 2. BF16 MOSSImage: patches only diffusion_model.layers.* (never text_embedder.blocks)
    model_bf16 = MOSSImage(
        dim=512,
        ffn_dim=1024,
        num_heads=4,
        num_layers=2,
        text_dim=512,
        latent_channels=128,
        fused_qkv=True,
        dtype=torch.bfloat16,
        device=device,
        operations=comfy_ops.disable_weight_init,
    ).eval()
    with torch.no_grad():
        for parameter in model_bf16.parameters():
            nn.init.normal_(parameter, 0.0, 0.02) if parameter.ndim >= 2 else nn.init.zeros_(parameter)
    with torch.inference_mode():
        expected_bf16 = model_bf16(x, timestep, context)

    patcher_bf16 = model_patcher_module.ModelPatcher(
        FakeComfyWrapper(model_bf16), load_device=device, offload_device=torch.device("cpu")
    )
    patched_bf16 = nk.patch_comfyui_model(
        patcher_bf16, attention="auto", linear_mode="int8", hadamard=True, compile_blocks=True
    )
    assert all(k.startswith("diffusion_model.layers.") for k in patched_bf16.object_patches)
    patched_bf16.patch_model(device_to=device)
    with torch.inference_mode():
        assert all(is_module_compiled(layer) for layer in model_bf16.layers)
        assert all(not is_module_compiled(block) for block in model_bf16.text_embedder.blocks)
        actual_bf16 = model_bf16(
            x, timestep, context, transformer_options=patched_bf16.model_options["transformer_options"]
        )
    patched_bf16.detach()
    assert_close_output(actual_bf16, expected_bf16, minimum_cosine=0.995, label="moss_bf16")
