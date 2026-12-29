from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import neon_kernels as nk


def assert_close_output(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    minimum_cosine: float = 0.999,
    maximum_relative_error: float | None = None,
    label: str = "",
) -> None:
    assert actual.shape == expected.shape, f"{label}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    assert torch.isfinite(actual).all(), f"{label}: non-finite values in output"
    actual_flat = actual.float().reshape(-1)
    expected_flat = expected.float().reshape(-1)
    if actual_flat.numel() == 0:
        return
    expected_norm = expected_flat.norm().item()
    actual_norm = actual_flat.norm().item()
    if expected_norm == 0.0:
        assert actual_norm < 1e-3, f"{label}: expected zero tensor, got norm={actual_norm}"
        return
    cosine = F.cosine_similarity(actual_flat, expected_flat, dim=0).item()
    relative_error = (actual_flat - expected_flat).norm().item() / expected_norm
    assert cosine >= minimum_cosine, (
        f"{label}: cosine={cosine:.6f} < {minimum_cosine} (relative_error={relative_error:.6f})"
    )
    if maximum_relative_error is not None:
        assert relative_error <= maximum_relative_error, (
            f"{label}: relative_error={relative_error:.6f} > {maximum_relative_error} (cosine={cosine:.6f})"
        )


def reference_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None = None, epsilon: float = 1e-6) -> torch.Tensor:
    x_float = x.float()
    normalized = x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    return normalized * weight.float() if weight is not None else normalized


def reference_qknorm_rope_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    frequencies: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    *,
    epsilon: float = 1e-6,
    split_half: bool = True,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    batch, sequence_length, heads_q, head_dimension = q.shape
    heads_kv = k.shape[2]
    half_dimension = head_dimension // 2

    if frequencies.ndim == 4:
        broadcast_frequencies = frequencies[:sequence_length].view(1, sequence_length, 1, half_dimension, 2, 2)
    elif frequencies.ndim == 5:
        broadcast_frequencies = frequencies[:, :sequence_length, None, :, :, :]
    else:
        raise ValueError(f"Unsupported frequencies rank {frequencies.ndim}")

    def transform(tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        normalized = reference_rmsnorm(tensor, weight, epsilon=epsilon)
        if split_half:
            first, second = normalized[..., :half_dimension], normalized[..., half_dimension:]
            return torch.cat(
                [
                    broadcast_frequencies[..., 0, 0] * first + broadcast_frequencies[..., 0, 1] * second,
                    broadcast_frequencies[..., 1, 0] * first + broadcast_frequencies[..., 1, 1] * second,
                ],
                dim=-1,
            )
        paired = normalized.view(batch, sequence_length, -1, half_dimension, 2)
        return torch.stack(
            [
                broadcast_frequencies[..., 0, 0] * paired[..., 0] + broadcast_frequencies[..., 0, 1] * paired[..., 1],
                broadcast_frequencies[..., 1, 0] * paired[..., 0] + broadcast_frequencies[..., 1, 1] * paired[..., 1],
            ],
            dim=-1,
        ).reshape_as(normalized)

    q_rotated = transform(q, q_weight)
    k_rotated = transform(k, k_weight)
    return F.scaled_dot_product_attention(
        q_rotated.transpose(1, 2),
        k_rotated.transpose(1, 2),
        v.float().transpose(1, 2),
        is_causal=is_causal,
        scale=scale,
        enable_gqa=(heads_q != heads_kv),
    ).transpose(1, 2)


def make_rope_frequencies(
    sequence_length: int,
    head_dimension: int,
    device: torch.device,
    *,
    batch: int | None = None,
) -> torch.Tensor:
    shape = (sequence_length, head_dimension // 2) if batch is None else (batch, sequence_length, head_dimension // 2)
    theta = torch.randn(shape, device=device, dtype=torch.float32)
    cosine, sine = theta.cos(), theta.sin()
    return torch.stack([torch.stack([cosine, -sine], dim=-1), torch.stack([sine, cosine], dim=-1)], dim=-2)


def quantize_weight_tile128(
    weight: torch.Tensor,
    *,
    mode: str = "int8",
    hadamard: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    transformed = nk.hadamard64_transform(weight) if hadamard else weight.float()
    if mode == "int8":
        scale = transformed.abs().amax(dim=1).clamp_min(1e-6) / 127.0
        quantized = (transformed / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    elif mode == "fp8":
        scale = transformed.abs().amax(dim=1).clamp_min(1e-6) / 448.0
        quantized = (transformed / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        raise ValueError(f"Unsupported quantized mode {mode!r}")
    return nk.pack_tile128(quantized, 128), scale.contiguous()


def is_module_compiled(module: nn.Module) -> bool:
    return getattr(module, "_compiled_call_impl", None) is not None


class FakeMixedPrecisionLinear(nn.Module):
    """Mimics ComfyUI MixedPrecisionOps.Linear (inherits nn.Module, not nn.Linear)."""

    def __init__(self, in_features: int, out_features: int, *, quantized: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.02)
        self.bias = None
        if quantized:
            self.quant_format = "int8_tensorwise"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class TinyTransformerBlock(nn.Module):
    def __init__(self, dimension: int = 256, *, bias: bool = False, device=None, dtype=torch.bfloat16):
        super().__init__()
        self.proj = nn.Linear(dimension, dimension, bias=bias, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, transformer_options: dict | None = None) -> torch.Tensor:
        return self.proj(x)


class FakeComfyWrapper(nn.Module):
    def __init__(self, diffusion_model: nn.Module, *, lowvram: bool = False):
        super().__init__()
        self.diffusion_model = diffusion_model
        self.model_lowvram = lowvram
        self.lowvram_patch_counter = 0
        self.model_loaded_weight_memory = 0
        self.model_offload_buffer_memory = 0
        self.current_weight_patches_uuid = None
        self.comfy_writable = False
        self.device = torch.device("cpu")
        self.model_config = type("Config", (), {"unet_config": {}})()

    def model_dtype(self) -> torch.dtype:
        return torch.bfloat16

    def forward(self, *args, **kwargs):
        return self.diffusion_model(*args, **kwargs)


class FakeModelPatcher:
    """Lightweight CPU-friendly stand-in for ComfyUI ModelPatcher / ModelPatcherDynamic."""

    def __init__(
        self,
        model: nn.Module,
        *,
        dynamic: bool = False,
        cached_patcher_init: tuple | None = None,
        load_device: torch.device | None = None,
    ):
        self.model = model
        self._dynamic = dynamic
        self.cached_patcher_init = cached_patcher_init
        self.load_device = load_device or torch.device("cpu")
        self.model_options: dict = {"transformer_options": {}}
        self.object_patches: dict[str, object] = {}
        self.callbacks: dict[object, dict[str, list]] = {}
        self.clone_disable_dynamic_calls: list[bool] = []
        self.optimized_attention = None

    def is_dynamic(self) -> bool:
        return self._dynamic

    def clone(self, disable_dynamic: bool = False) -> FakeModelPatcher:
        self.clone_disable_dynamic_calls.append(disable_dynamic)
        cloned = FakeModelPatcher(
            self.model,
            dynamic=False if disable_dynamic else self._dynamic,
            cached_patcher_init=self.cached_patcher_init,
            load_device=self.load_device,
        )
        cloned.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
        cloned.object_patches = dict(self.object_patches)
        cloned.callbacks = {event: {k: list(v) for k, v in table.items()} for event, table in self.callbacks.items()}
        cloned.optimized_attention = self.optimized_attention
        return cloned

    def set_model_optimized_attention(self, function) -> None:
        self.optimized_attention = function
        self.model_options["transformer_options"]["optimized_attention_override"] = function

    def add_object_patch(self, name: str, value: object) -> None:
        self.object_patches[name] = value

    def remove_callbacks_with_key(self, event: object, key: str) -> None:
        if event in self.callbacks:
            self.callbacks[event].pop(key, None)

    def add_callback_with_key(self, event: object, key: str, callback) -> None:
        self.callbacks.setdefault(event, {}).setdefault(key, []).append(callback)


class FakeDiffusersAttention(nn.Module):
    """Minimal Diffusers-compatible Attention module for testing DiffusersAttentionProcessor."""

    def __init__(
        self,
        dimension: int = 128,
        heads: int = 2,
        *,
        cross_dimension: int | None = None,
        with_to_out: bool = True,
        with_qk_norm: bool = False,
        qk_norm_shape: int | None = None,
        residual_connection: bool = False,
        rescale_output_factor: float = 1.0,
        device=None,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        self.heads = heads
        key_in = dimension if cross_dimension is None else cross_dimension
        self.to_q = nn.Linear(dimension, dimension, bias=False, device=device, dtype=dtype)
        self.to_k = nn.Linear(key_in, dimension, bias=False, device=device, dtype=dtype)
        self.to_v = nn.Linear(key_in, dimension, bias=False, device=device, dtype=dtype)
        self.to_out = (
            nn.ModuleList([nn.Linear(dimension, dimension, bias=False, device=device, dtype=dtype), nn.Dropout(0.0)])
            if with_to_out
            else None
        )
        head_dimension = dimension // heads
        norm_dimension = head_dimension if qk_norm_shape is None else qk_norm_shape
        self.norm_q = nn.RMSNorm(norm_dimension, device=device, dtype=dtype) if with_qk_norm else None
        self.norm_k = nn.RMSNorm(norm_dimension, device=device, dtype=dtype) if with_qk_norm else None
        self.residual_connection = residual_connection
        self.rescale_output_factor = rescale_output_factor

    def prepare_attention_mask(
        self,
        attention_mask: torch.Tensor,
        target_length: int,
        batch_size: int,
    ) -> torch.Tensor:
        if attention_mask.ndim == 2:
            attention_mask = attention_mask.unsqueeze(1)
        if attention_mask.shape[0] != batch_size * self.heads:
            attention_mask = attention_mask.repeat_interleave(self.heads, dim=0)
        return attention_mask
