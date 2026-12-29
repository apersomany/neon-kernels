from __future__ import annotations

from collections import namedtuple
from contextlib import contextmanager, nullcontext
import logging
import os
import sys
from typing import Callable, Iterator, Literal
import uuid
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fx_passes import install_inductor_passes
from .modules import (
    NeonLinear,
    NeonMLP,
    _PackedWeightCache,
    _can_run_neon_linear,
    _collect_target_neon_patches,
    _fallback_linear_epilogue,
    _forward_linear,
    _iter_transformer_block_entries,
    _pack_linear_weight,
    _tensor_version,
    clear_input_cache,
    is_quantized_module,
    register_input_cache_guard,
)
from .runtime import register_allocation_guard
from .torch_ops import (
    _ORIGINAL_SDPA,
    _dispatch_attention,
    _needs_autograd,
    _sage_attention_release_inputs,
    is_rdna4_available,
)

_LOGGER = logging.getLogger(__name__)
_WeightBackup = namedtuple("Dimension", ["weight", "inplace_update"])
_NON_DYNAMIC_DELEGATES: weakref.WeakKeyDictionary[nn.Module, tuple] = weakref.WeakKeyDictionary()
_COMFY_LINEAR_CACHE: weakref.WeakKeyDictionary[
    nn.Linear, dict[tuple[bool, str, bool, bool], _ComfyPatchedNeonLinear]
] = weakref.WeakKeyDictionary()
_VBAR_SLOTS: weakref.WeakKeyDictionary[object, dict[int, tuple]] = weakref.WeakKeyDictionary()

_VOLATILE_TRANSFORMER_OPTION_KEYS = (
    "['block_index']",
    "['sigmas']",
    "['cond_or_uncond']",
    "['total_blocks']",
    "['block_type']",
    "['transformer_index']",
    "['n_heads']",
)


def _pause_comfy_malloc_graph():
    prefetch = sys.modules.get("comfy.model_prefetch")
    return prefetch.pause_malloc_graph() if (prefetch is not None and hasattr(prefetch, "pause_malloc_graph")) else nullcontext()


def _is_comfy_malloc_graph_recording() -> bool:
    prefetch = sys.modules.get("comfy.model_prefetch")
    check = getattr(prefetch, "malloc_graph_recording", None)
    return bool(check()) if callable(check) else False


register_allocation_guard(_pause_comfy_malloc_graph)
register_input_cache_guard(_is_comfy_malloc_graph_recording)


def _vbar_signatures_match(current_signature: object, cached_signature: object) -> bool:
    if current_signature is None or cached_signature is None:
        return False
    try:
        import comfy_aimdo.model_vbar as model_vbar

        return bool(model_vbar.vbar_signature_compare(current_signature, cached_signature))
    except ImportError:
        return current_signature == cached_signature


def _module_needs_comfy_cast(module: nn.Module, device: torch.device) -> bool:
    if (
        getattr(module, "weight_function", None)
        or getattr(module, "bias_function", None)
        or getattr(module, "weight_lowvram_function", None) is not None
        or getattr(module, "bias_lowvram_function", None) is not None
        or hasattr(module, "_v")
    ):
        return True
    if isinstance(module, NeonLinear) and module.has_resident_packed(device):
        return False
    weight = getattr(module, "weight", None)
    return bool(getattr(module, "comfy_cast_weights", False)) and weight is not None and weight.device != device


def _pack_vbar_weight(
    weight: torch.Tensor,
    mode: Literal["bf16", "int8", "fp8"],
    hadamard: bool,
    cache: _PackedWeightCache,
    inplace_key: tuple,
    fallback_key: tuple,
    signature: object,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    packed, weight_scale = _pack_linear_weight(weight, mode, hadamard)
    # Pack in-place into AIMDO VBAR storage so PyTorch allocates zero duplicate VRAM
    if packed.nbytes <= weight.nbytes and weight.is_contiguous():
        vbar_view = weight.view(torch.uint8).reshape(-1)[: packed.nbytes].view(packed.dtype).view(packed.shape)
        vbar_view.copy_(packed)
        del packed
        cache.set(inplace_key, signature, vbar_view, weight_scale)
        return None, vbar_view, weight_scale
    cache.set(fallback_key, signature, packed, weight_scale)
    return weight, packed, weight_scale


def _comfy_cast_and_forward(
    module: nn.Module,
    x: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    mode: Literal["bf16", "int8", "fp8"],
    hadamard: bool,
    allow_cache: bool,
    cache: _PackedWeightCache,
    activation: Literal["none", "gelu", "silu"] = "none",
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    out_tiled: bool = False,
) -> torch.Tensor:
    try:
        import comfy.ops as comfy_ops
    except ImportError:
        comfy_ops = None

    def dispatch(
        weight: torch.Tensor | None,
        weight_tiled: torch.Tensor,
        weight_scale: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if weight is not None and weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            bias_cast = bias.to(device=x.device, dtype=x.dtype) if bias is not None else None
            return F.linear(x, weight.to(device=x.device, dtype=x.dtype), bias_cast)
        return _forward_linear(
            x,
            weight,
            weight_tiled,
            weight_scale,
            bias,
            in_features=in_features,
            out_features=out_features,
            mode=mode,
            hadamard=hadamard,
            activation=activation,
            residual=residual,
            gate=gate,
            out_tiled=out_tiled,
        )

    if comfy_ops is not None and hasattr(comfy_ops, "CastBiasWeightContext"):
        has_dynamic_hooks = bool(getattr(module, "weight_function", None) or getattr(module, "bias_function", None))
        # Force a clean VBAR re-fault if in-place packed storage must be cast or receive dynamic hooks
        if (
            isinstance(cache.key, tuple)
            and cache.key[:1] == ("vbar_inplace",)
            and (has_dynamic_hooks or (getattr(module, "weight", None) is not None and module.weight.dtype != x.dtype))
        ):
            if hasattr(module, "_v_signature"):
                module._v_signature = None
            cache.clear()

        with comfy_ops.CastBiasWeightContext(module, x, offloadable=True) as (weight, bias):
            signature = getattr(module, "_v_signature", None)
            hook_ids = (
                id(getattr(module, "weight_lowvram_function", None)),
                id(getattr(module, "bias_lowvram_function", None)),
            )
            if (
                allow_cache
                and hasattr(module, "_v")
                and signature is not None
                and weight is getattr(module, "_v_weight", None)
                and not has_dynamic_hooks
                and weight.dtype == x.dtype
            ):
                inplace_key = ("vbar_inplace", weight.data_ptr(), str(weight.device), *hook_ids)
                hit = cache.get(inplace_key, signature, _vbar_signatures_match)
                if hit is not None:
                    return dispatch(None, hit[0], hit[1], bias)
                requires_grad = _needs_autograd(x, weight, bias, residual, gate)
                if not _can_run_neon_linear(
                    x, in_features=in_features, out_features=out_features, mode=mode, out_tiled=out_tiled, requires_grad=requires_grad
                ):
                    return _fallback_linear_epilogue(
                        x,
                        weight.to(device=x.device, dtype=x.dtype),
                        bias,
                        activation=activation,
                        residual=residual,
                        gate=gate,
                        out_tiled=out_tiled,
                        out_features=out_features,
                    )
                fallback_key = ("vbar", _tensor_version(weight), weight.data_ptr(), str(weight.device), *hook_ids)
                hit = cache.get(fallback_key, signature, _vbar_signatures_match)
                if hit is not None:
                    return dispatch(weight, hit[0], hit[1], bias)
                raw_weight, weight_tiled, weight_scale = _pack_vbar_weight(
                    weight, mode, hadamard, cache, inplace_key, fallback_key, signature
                )
                return dispatch(raw_weight, weight_tiled, weight_scale, bias)

            if allow_cache and not has_dynamic_hooks and weight is getattr(module, "weight", None) and weight.device == x.device:
                key = ("resident", _tensor_version(weight), weight.data_ptr(), str(weight.device), *hook_ids)
                hit = cache.get(key)
                if hit is None:
                    weight_tiled, weight_scale = _pack_linear_weight(weight, mode, hadamard)
                    cache.set(key, None, weight_tiled, weight_scale)
                else:
                    weight_tiled, weight_scale = hit
            else:
                cache.clear()
                weight_tiled, weight_scale = _pack_linear_weight(weight, mode, hadamard)
            return dispatch(weight, weight_tiled, weight_scale, bias)

    cache.clear()
    weight = module.weight.to(device=x.device, dtype=x.dtype)
    for function in getattr(module, "weight_function", ()):
        weight = function(weight)
    bias = module.bias.to(device=x.device, dtype=x.dtype) if module.bias is not None else None
    if bias is not None:
        for function in getattr(module, "bias_function", ()):
            bias = function(bias)
    weight_tiled, weight_scale = _pack_linear_weight(weight, mode, hadamard)
    return dispatch(weight, weight_tiled, weight_scale, bias)


class _ComfyPatchedNeonLinear(NeonLinear):
    """NeonLinear extended with ComfyUI CastBiasWeightContext, LoRA hooks, and VBAR support."""

    def __init__(
        self,
        weight: nn.Parameter | torch.Tensor,
        bias: nn.Parameter | torch.Tensor | None = None,
        *,
        mode: Literal["bf16", "int8", "fp8"] = "bf16",
        hadamard: bool = False,
        drop_weight: bool = False,
    ) -> None:
        super().__init__(weight, bias, mode=mode, hadamard=hadamard, drop_weight=drop_weight)
        self.comfy_cast_weights = False
        self.comfy_force_forward = False
        self.weight_function: list = []
        self.bias_function: list = []
        self.weight_lowvram_function = None
        self.bias_lowvram_function = None
        self._combined_linear = None
        self._source_linear: weakref.ReferenceType[nn.Linear] | None = None

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        mode: Literal["bf16", "int8", "fp8"] = "bf16",
        hadamard: bool = False,
        drop_weight: bool = False,
    ) -> _ComfyPatchedNeonLinear:
        # Distinct Parameter wrapper sharing CPU storage so ModelPatcher.to(cuda) leaves orig_linear on CPU
        weight_parameter = nn.Parameter(module.weight.data, requires_grad=False)
        bias_parameter = nn.Parameter(module.bias.data, requires_grad=False) if module.bias is not None else None
        created = cls(weight_parameter, bias_parameter, mode=mode, hadamard=hadamard, drop_weight=drop_weight)
        created._source_linear = weakref.ref(module)
        # Inherit only class-level cast policy; ModelPatcher.load() attaches active LoRA/lowvram hooks freshly
        created.comfy_cast_weights = bool(getattr(type(module), "comfy_cast_weights", False))
        created.comfy_force_forward = bool(getattr(module, "comfy_force_forward", False))
        for attribute in ("weight_comfy_model_dtype", "bias_comfy_model_dtype"):
            if hasattr(module, attribute):
                setattr(created, attribute, getattr(module, attribute))
        return created

    def requires_external_cast(self, device: torch.device) -> bool:
        return _module_needs_comfy_cast(self, device)

    def release_cache(self) -> None:
        if isinstance(self._cache.key, tuple) and self._cache.key[:1] == ("vbar_inplace",):
            if hasattr(self, "_v_signature"):
                self._v_signature = None
        super().release_cache()

    def _has_valid_vbar_inplace_cache(self) -> bool:
        key = self._cache.key
        if not (isinstance(key, tuple) and len(key) == 5 and key[0] == "vbar_inplace"):
            return False
        if getattr(self, "weight_function", None) or getattr(self, "bias_function", None):
            return False
        weight = getattr(self, "_v_weight", None)
        signature = getattr(self, "_v_signature", None)
        if weight is None or signature is None:
            return False
        hook_ids = (
            id(getattr(self, "weight_lowvram_function", None)),
            id(getattr(self, "bias_lowvram_function", None)),
        )
        expected_key = ("vbar_inplace", weight.data_ptr(), str(weight.device), *hook_ids)
        return key == expected_key and _vbar_signatures_match(signature, self._cache.signature)

    def refresh_packed(self, device: torch.device | None = None) -> None:
        weight = self.weight
        if weight is None:
            return
        target_device = weight.device if device is None else device
        if _module_needs_comfy_cast(self, target_device):
            if self._has_valid_vbar_inplace_cache():
                return
            self.release_cache()
            return
        if self.has_resident_packed(target_device):
            if weight.is_cuda and weight.device == target_device:
                packed, scale = _pack_linear_weight(weight, self.mode, self.hadamard)
                self._cache.refresh_in_place(("resident_packed", str(target_device)), packed, scale)
            return
        if not weight.is_cuda or weight.device != target_device:
            self.release_cache()
            return
        super().refresh_packed(target_device)

    def forward(
        self,
        x: torch.Tensor,
        *,
        activation: Literal["none", "gelu", "silu"] = "none",
        residual: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        out_tiled: bool = False,
    ) -> torch.Tensor:
        if not _module_needs_comfy_cast(self, x.device):
            return super().forward(x, activation=activation, residual=residual, gate=gate, out_tiled=out_tiled)
        return _comfy_cast_and_forward(
            self,
            x,
            in_features=self.in_features,
            out_features=self.out_features,
            mode=self.mode,
            hadamard=self.hadamard,
            allow_cache=True,
            cache=self._cache,
            activation=activation,
            residual=residual,
            gate=gate,
            out_tiled=out_tiled,
        )


def _comfy_fallback_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mask: torch.Tensor | None,
    scale: float | None,
    enable_gqa: bool,
) -> torch.Tensor:
    try:
        import comfy.ops as comfy_ops

        if hasattr(comfy_ops, "scaled_dot_product_attention"):
            return comfy_ops.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=enable_gqa
            )
    except ImportError:
        pass
    return _ORIGINAL_SDPA(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=enable_gqa)


def _prepare_comfy_attention_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    mask: torch.Tensor | None,
    skip_reshape: bool,
    force_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
    if skip_reshape:
        batch, _, _, head_dimension = q.shape
    else:
        batch = q.shape[0]
        head_dimension = q.shape[-1] // heads
        heads_kv = k.shape[-1] // head_dimension
        q = q.reshape(batch, -1, heads, head_dimension).transpose(1, 2)
        k = k.reshape(batch, -1, heads_kv, head_dimension).transpose(1, 2)
        v = v.reshape(batch, -1, heads_kv, head_dimension).transpose(1, 2)

    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        target_dtype = mask.dtype if mask.dtype == torch.bool else (torch.float32 if force_fp32 else q.dtype)
        if mask.device != q.device or mask.dtype != target_dtype:
            mask = mask.to(device=q.device, dtype=target_dtype)
    return q, k, v, mask, batch, head_dimension


def _resolve_comfy_attention_mode(
    q_dtype: torch.dtype,
    backend: Literal["auto", "flash2", "sage2"],
    attn_precision,
    low_precision_attention: bool,
) -> tuple[bool, Literal["auto", "flash2", "sage2"]]:
    resolved_precision = attn_precision
    try:
        from comfy.ldm.modules.attention import get_attn_precision

        resolved_precision = get_attn_precision(attn_precision, q_dtype)
    except ImportError:
        pass
    force_fp32 = (resolved_precision == torch.float32) or (low_precision_attention is False and q_dtype == torch.float32)
    effective_backend: Literal["auto", "flash2", "sage2"] = (
        "flash2" if (low_precision_attention is False and q_dtype == torch.bfloat16) else backend
    )
    return force_fp32, effective_backend


def comfyui_attention(backend: Literal["auto", "flash2", "sage2"] = "auto"):
    """Build a ComfyUI attention function supporting both raw tensors and AttentionTensorContainer."""

    def _execute(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        mask: torch.Tensor | None = None,
        attn_precision=None,
        skip_reshape: bool = False,
        skip_output_reshape: bool = False,
        *,
        release_inputs: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        enable_gqa = bool(kwargs.get("enable_gqa", False))
        scale = kwargs.get("scale", None)
        force_fp32, effective_backend = _resolve_comfy_attention_mode(
            q.dtype, backend, attn_precision, bool(kwargs.get("low_precision_attention", True))
        )
        q, k, v, mask, batch, head_dimension = _prepare_comfy_attention_inputs(
            q, k, v, heads, mask, skip_reshape, force_fp32
        )

        if force_fp32:
            output = _comfy_fallback_sdpa(
                q.float(), k.float(), v.float(), mask=mask, scale=scale, enable_gqa=enable_gqa
            ).to(q.dtype)
        elif (
            mask is not None
            or not is_rdna4_available(q.device)
            or q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or head_dimension > 128
            or _needs_autograd(q, k, v)
        ):
            output = _comfy_fallback_sdpa(q, k, v, mask=mask, scale=scale, enable_gqa=enable_gqa)
        else:
            heads_q, length_q = q.shape[1], q.shape[2]
            heads_kv, length_kv = k.shape[1], k.shape[2]
            selected = (
                ("flash2" if (length_kv < 1536 or length_q < 64) else "sage2")
                if effective_backend == "auto"
                else effective_backend
            )
            if (
                release_inputs
                and selected == "sage2"
                and not torch.compiler.is_compiling()
                and head_dimension in (64, 128)
                and heads_kv > 0
                and heads_q % heads_kv == 0
                and (heads_q == heads_kv or enable_gqa)
            ):
                inputs: list[torch.Tensor | None] = [q, k, v]
                del q, k, v
                output = _sage_attention_release_inputs(inputs, is_causal=False, scale=scale)
            else:
                output = _dispatch_attention(
                    q, k, v, backend=effective_backend, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=enable_gqa
                )
        return output if skip_output_reshape else output.transpose(1, 2).reshape(batch, -1, heads * head_dimension)

    def _run_attention(q, k, v, heads: int, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        return _execute(q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, release_inputs=False, **kwargs)

    def _run_attention_containers(q_container, k_container, v_container, heads: int, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        return _execute(
            q_container.take(),
            k_container.take(),
            v_container.take(),
            heads,
            mask,
            attn_precision,
            skip_reshape,
            skip_output_reshape,
            release_inputs=True,
            **kwargs,
        )

    try:
        from comfy.ldm.modules.attention import wrap_attn

        wrapped = wrap_attn(_run_attention)
        wrapped.container_function = _run_attention_containers
        return wrapped
    except ImportError:
        return _run_attention


def comfyui_operations(
    base_operations=None,
    *,
    linear_mode: Literal["bf16", "int8", "fp8"] = "bf16",
    hadamard: bool = False,
    cache_weights: bool = True,
):
    """Build a ComfyUI `model_options["custom_operations"]` class backed by Neon GEMMs."""
    install_inductor_passes()
    base_linear = getattr(base_operations, "Linear", nn.Linear) if base_operations is not None else nn.Linear
    try:
        import comfy.ops as comfy_ops
    except ImportError:
        comfy_ops = None

    class ComfyNeonLinear(base_linear):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._neon_cache = _PackedWeightCache()

        def release_cache(self) -> None:
            self._neon_cache.clear()

        def _apply(self, function, recurse: bool = True):
            self._neon_cache.clear()
            return super()._apply(function, recurse=recurse)

        def _can_use_neon(self, x: torch.Tensor) -> bool:
            if is_quantized_module(self) or self.in_features < 128 or self.out_features < 128:
                return False
            requires_grad = _needs_autograd(x, getattr(self, "weight", None), getattr(self, "bias", None))
            return _can_run_neon_linear(
                x, in_features=self.in_features, out_features=self.out_features, mode=linear_mode, out_tiled=False, requires_grad=requires_grad
            )

        def forward_comfy_cast_weights(self, x: torch.Tensor) -> torch.Tensor:
            if not self._can_use_neon(x):
                return super().forward_comfy_cast_weights(x) if hasattr(super(), "forward_comfy_cast_weights") else super().forward(x)
            return _comfy_cast_and_forward(
                self,
                x,
                in_features=self.in_features,
                out_features=self.out_features,
                mode=linear_mode,
                hadamard=hadamard and (self.in_features % 128 == 0),
                allow_cache=cache_weights,
                cache=self._neon_cache,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if comfy_ops is not None and hasattr(comfy_ops, "run_every_op"):
                comfy_ops.run_every_op()
            if not self._can_use_neon(x):
                return super().forward(x)
            if not _module_needs_comfy_cast(self, x.device) and not getattr(self, "comfy_cast_weights", False) and (
                self.weight is None or self.weight.device != x.device
            ):
                self._neon_cache.clear()
                return super().forward(x)
            return self.forward_comfy_cast_weights(x)

    bases = (base_operations,) if base_operations is not None else ()
    return type("NeonComfyOperations", bases, {"Linear": ComfyNeonLinear})


def _skip_volatile_transformer_options_guards(guard_entries):
    # Skip only per-step / per-block scalar keys so STG, PAG, torus, and IPAdapter options stay guarded
    return [
        not ("transformer_options" in entry.name and any(key in entry.name for key in _VOLATILE_TRANSFORMER_OPTION_KEYS))
        for entry in guard_entries
    ]


def _block_has_quantized_weights(block: nn.Module) -> bool:
    if any(is_quantized_module(module) for module in block.modules()):
        return True
    return any(
        type(tensor) not in (torch.Tensor, nn.Parameter) or type(tensor.data) is not torch.Tensor
        for tensor in (*block.parameters(), *block.buffers())
    )


def _iter_compilable_blocks(target: nn.Module) -> Iterator[nn.Module]:
    for _, block in _iter_transformer_block_entries(target):
        if not _block_has_quantized_weights(block):
            yield block


def _attach_compiled_blocks(target: nn.Module, compiled_cache: dict[int, Callable]) -> None:
    if "TORCHINDUCTOR_COMPILE_THREADS" not in os.environ:
        try:
            from torch._inductor import config as inductor_config

            inductor_config.compile_threads = 1
        except ImportError:
            pass
    for block in _iter_compilable_blocks(target):
        cached = compiled_cache.get(id(block))
        if cached is None:
            # In-place Module.compile(dynamic=True) keeps parameter paths intact for LoRAs and avoids prompt/resolution recompiles
            block.compile(dynamic=True, options={"guard_filter_fn": _skip_volatile_transformer_options_guards})
            compiled_cache[id(block)] = block._compiled_call_impl  # type: ignore[assignment]
        else:
            block._compiled_call_impl = cached  # type: ignore[assignment]


def _detach_compiled_blocks(target: nn.Module, compiled_cache: dict[int, Callable]) -> None:
    for _, block in _iter_transformer_block_entries(target):
        if id(block) in compiled_cache:
            block._compiled_call_impl = None


def _can_compile_patcher(patcher) -> bool:
    return not bool(getattr(patcher, "is_dynamic", lambda: False)()) and not bool(getattr(patcher.model, "model_lowvram", False))


def _collect_patched_neon_linears(patcher, tracked_linears: list[NeonLinear]) -> set[NeonLinear]:
    found: set[NeonLinear] = set(tracked_linears)
    roots = [getattr(patcher.model, "diffusion_model", patcher.model)]
    roots.extend(value for value in getattr(patcher, "object_patches", {}).values() if isinstance(value, nn.Module))
    for root in roots:
        found.update(module for module in root.modules() if isinstance(module, NeonLinear))
    return found


def _resolve_nested_attribute(root: object, path: str) -> tuple[object, str, object]:
    parts = path.split(".")
    parent = root
    for segment in parts[:-1]:
        parent = getattr(parent, segment)
    return parent, parts[-1], getattr(parent, parts[-1])


@contextmanager
def _temporarily_restore_pristine_model(patcher) -> Iterator[None]:
    """Expose pristine original modules and unpatched weights while scanning a live-loaded ModelPatcher."""
    object_backup = getattr(patcher, "object_patches_backup", None)
    weight_backup = getattr(patcher, "backup", None)
    hook_backup = getattr(patcher, "hook_backup", None)
    if not object_backup and not weight_backup and not hook_backup:
        yield
        return

    saved_objects: list[tuple[object, str, object]] = []
    saved_parameters: list[tuple[object, str, object]] = []
    try:
        for key, original_module in list((object_backup or {}).items()):
            try:
                parent, attribute_name, live_module = _resolve_nested_attribute(patcher.model, key)
                setattr(parent, attribute_name, original_module)
                saved_objects.append((parent, attribute_name, live_module))
            except AttributeError:
                continue

        # weight_backup (pre-LoRA) takes precedence over hook_backup for the same key
        pristine_by_key: dict[str, torch.Tensor] = {}
        for key, entry in list((hook_backup or {}).items()):
            tensor = entry[0] if isinstance(entry, tuple) else entry
            if isinstance(tensor, torch.Tensor):
                pristine_by_key[key] = tensor
        for key, entry in list((weight_backup or {}).items()):
            tensor = getattr(entry, "weight", entry)
            if isinstance(tensor, torch.Tensor):
                pristine_by_key[key] = tensor

        for key, pristine_tensor in pristine_by_key.items():
            try:
                parent, attribute_name, live_value = _resolve_nested_attribute(patcher.model, key)
            except AttributeError:
                continue
            if live_value is pristine_tensor:
                continue
            replacement: object = (
                pristine_tensor
                if (not isinstance(live_value, nn.Parameter) or isinstance(pristine_tensor, nn.Parameter))
                else nn.Parameter(pristine_tensor, requires_grad=False)
            )
            setattr(parent, attribute_name, replacement)
            saved_parameters.append((parent, attribute_name, live_value))
        yield
    finally:
        for parent, attribute_name, live_value in reversed(saved_parameters):
            setattr(parent, attribute_name, live_value)
        for parent, attribute_name, live_module in reversed(saved_objects):
            setattr(parent, attribute_name, live_module)


def _clone_for_neon(model_patcher, *, disable_dynamic: bool):
    if not disable_dynamic:
        return model_patcher.clone()
    cached_delegate = _NON_DYNAMIC_DELEGATES.get(model_patcher.model)
    if cached_delegate is not None:
        try:
            return model_patcher.clone(disable_dynamic=True, model_override=cached_delegate)
        except TypeError:
            pass
    cloned = model_patcher.clone(disable_dynamic=True)
    if hasattr(cloned, "get_clone_model_override"):
        _NON_DYNAMIC_DELEGATES[model_patcher.model] = cloned.get_clone_model_override()
    return cloned


def _compact_resident_weights(patcher, device_to) -> None:
    """Pack resident GPU weights into _cache and park pristine parameters on CPU to avoid 2x VRAM."""
    if (
        bool(getattr(patcher, "is_dynamic", lambda: False)())
        or device_to is None
        or getattr(device_to, "type", None) != "cuda"
        or bool(getattr(patcher, "weight_inplace_update", False))
        or bool(getattr(patcher, "hook_patches", None))
    ):
        return
    offload_device = getattr(patcher, "offload_device", torch.device("cpu"))
    backup = getattr(patcher, "backup", None)
    if offload_device == device_to or not isinstance(backup, dict):
        return

    compacted_any = False
    for module_path, module in patcher.model.named_modules():
        if not isinstance(module, _ComfyPatchedNeonLinear):
            continue
        weight = module.weight
        if (
            weight is None
            or not weight.is_cuda
            or weight.device != device_to
            or _module_needs_comfy_cast(module, device_to)
            or not is_rdna4_available(device_to)
            or module.out_features % 2 != 0
            or (module.mode != "bf16" and module.in_features % 128 != 0)
        ):
            continue
        packed, scale = _pack_linear_weight(weight, module.mode, module.hadamard)
        module._cache.refresh_in_place(("resident_packed", str(device_to)), packed, scale)
        weight_key = f"{module_path}.weight"
        if weight_key in backup:
            cpu_weight = getattr(backup[weight_key], "weight", backup[weight_key])
        else:
            source = module._source_linear() if module._source_linear is not None else None
            source_weight = getattr(source, "weight", None)
            cpu_weight = (
                source_weight.detach()
                if (source_weight is not None and source_weight.device == offload_device)
                else weight.detach().to(device=offload_device)
            )
            backup[weight_key] = _WeightBackup(cpu_weight, False)
        if cpu_weight.device != device_to:
            # Swap .data on the existing Parameter so ModelPatcher.load()'s local list releases GPU storage immediately
            weight.data = cpu_weight
            compacted_any = True
    if compacted_any:
        torch.cuda.empty_cache()


def patch_comfyui_model(
    model_patcher,
    *,
    attention: Literal["auto", "flash2", "sage2", "none"] = "auto",
    linear_mode: Literal["bf16", "int8", "fp8", "none"] = "none",
    hadamard: bool = False,
    compile_blocks: bool = False,
    minimum_dimension: int = 128,
):
    """Clone a ComfyUI ModelPatcher and attach Neon attention, linear layers, VRAM compaction, and optional compile."""
    if not is_rdna4_available():
        _LOGGER.warning("neon-kernels requires an AMD RDNA 4 GPU (gfx1200/gfx1201); returning model untouched.")
        return model_patcher.clone()

    with _temporarily_restore_pristine_model(model_patcher):
        original_target = getattr(model_patcher.model, "diffusion_model", model_patcher.model)
        has_compilable_blocks = compile_blocks and any(True for _ in _iter_compilable_blocks(original_target))

    needs_non_dynamic = (
        has_compilable_blocks
        and bool(getattr(model_patcher, "is_dynamic", lambda: False)())
        and getattr(model_patcher, "cached_patcher_init", None) is not None
    )
    cloned = _clone_for_neon(model_patcher, disable_dynamic=needs_non_dynamic)
    if attention != "none":
        cloned.set_model_optimized_attention(comfyui_attention(attention))
    if linear_mode != "none" or has_compilable_blocks:
        install_inductor_passes()

    object_patches = getattr(cloned, "object_patches", None)
    removed_existing_neon_patches = False
    if isinstance(object_patches, dict):
        stale_keys = [key for key, value in object_patches.items() if isinstance(value, (NeonLinear, NeonMLP))]
        for key in stale_keys:
            object_patches.pop(key, None)
        removed_existing_neon_patches = bool(stale_keys)

    patches: list[tuple[nn.Module, str, str, nn.Module]] = []
    tracked_linears: list[NeonLinear] = []
    source_linear_pairs: list[tuple[nn.Linear, _ComfyPatchedNeonLinear]] = []
    if linear_mode != "none":
        patch_prefix = "diffusion_model." if hasattr(cloned.model, "diffusion_model") else ""
        cloned_is_dynamic = bool(getattr(cloned, "is_dynamic", lambda: False)())
        active_vbar = cloned._vbar_get(create=False) if (cloned_is_dynamic and hasattr(cloned, "_vbar_get")) else None
        cached_vbar_slots = _VBAR_SLOTS.get(active_vbar) if active_vbar is not None else None

        def build_comfy_linear(
            module: nn.Linear,
            *,
            mode: Literal["bf16", "int8", "fp8"] = "bf16",
            hadamard: bool = False,
            drop_weight: bool = False,
        ) -> _ComfyPatchedNeonLinear:
            # Separate dynamic vs resident wrappers so VBAR attributes (_v) never leak onto non-dynamic patchers
            cache_key = (cloned_is_dynamic, mode, hadamard, drop_weight)
            by_config = _COMFY_LINEAR_CACHE.get(module)
            created = by_config.get(cache_key) if by_config is not None else None
            if created is None:
                created = _ComfyPatchedNeonLinear.from_linear(module, mode=mode, hadamard=hadamard, drop_weight=drop_weight)
                _COMFY_LINEAR_CACHE.setdefault(module, {})[cache_key] = created
            if cloned_is_dynamic:
                source_linear_pairs.append((module, created))
                # Reuse the original layer's VBAR offset so switching orig/bf16/int8 stays below AIMDO's watermark
                if active_vbar is not None and getattr(active_vbar, "_ptr", None) and not hasattr(created, "_v"):
                    slot = getattr(module, "_v", None) or (cached_vbar_slots.get(id(module)) if cached_vbar_slots is not None else None)
                    if slot is not None and slot[0] is active_vbar:
                        created._v = slot
            return created

        with _temporarily_restore_pristine_model(cloned):
            target = getattr(cloned.model, "diffusion_model", cloned.model)
            patches = _collect_target_neon_patches(
                target,
                linear_mode=linear_mode,
                hadamard=hadamard,
                minimum_dimension=minimum_dimension,
                linear_factory=build_comfy_linear,
            )
        for parent, attribute_name, relative_path, replacement in patches:
            tracked_linears.extend(submodule for submodule in replacement.modules() if isinstance(submodule, NeonLinear))
            if hasattr(cloned, "add_object_patch"):
                cloned.add_object_patch(f"{patch_prefix}{relative_path}", replacement)
            else:
                setattr(parent, attribute_name, replacement)

    if (patches or removed_existing_neon_patches) and hasattr(cloned, "patches_uuid"):
        # Distinct patches_uuid forces ModelPatcher.partially_load to unpatch/reload weights across object_patches swaps
        cloned.patches_uuid = uuid.uuid4()

    compiled_cache: dict[int, Callable] = {}
    if patches or has_compilable_blocks:
        try:
            from comfy.patcher_extension import CallbacksMP
        except ImportError:
            CallbacksMP = None

        if CallbacksMP is not None and hasattr(cloned, "add_callback_with_key"):
            def sync_compiled_blocks(patcher) -> None:
                if not has_compilable_blocks:
                    return
                model_root = getattr(patcher.model, "diffusion_model", patcher.model)
                (_attach_compiled_blocks if _can_compile_patcher(patcher) else _detach_compiled_blocks)(model_root, compiled_cache)

            def on_load_refresh(patcher, device_to, lowvram_model_memory, force_patch_weights, full_load):
                for original_module, neon_linear in source_linear_pairs:
                    slot = getattr(neon_linear, "_v", None)
                    if slot is not None and getattr(slot[0], "_ptr", None):
                        _VBAR_SLOTS.setdefault(slot[0], {})[id(original_module)] = slot
                        if not hasattr(original_module, "_v"):
                            original_module._v = slot
                _compact_resident_weights(patcher, device_to)
                for module in _collect_patched_neon_linears(patcher, tracked_linears):
                    module.refresh_packed(device_to)
                sync_compiled_blocks(patcher)

            def on_apply_hooks(patcher, *args):
                device_to = getattr(patcher, "load_device", None)
                for module in _collect_patched_neon_linears(patcher, tracked_linears):
                    if device_to is not None and module.has_resident_packed(device_to) and module.weight is not None and module.weight.device != device_to:
                        packed, scale = _pack_linear_weight(module.weight.to(device=device_to), module.mode, module.hadamard)
                        module._cache.refresh_in_place(("resident_packed", str(device_to)), packed, scale)
                    else:
                        module.refresh_packed(device_to)

            def on_detach_release(patcher, unpatch_all=True, *args):
                clear_input_cache()
                # load_models_gpu() calls detach(unpatch_all=False) on already-loaded models before reusing them
                if unpatch_all:
                    for module in _collect_patched_neon_linears(patcher, tracked_linears):
                        module.release_cache()
                if has_compilable_blocks:
                    _detach_compiled_blocks(getattr(patcher.model, "diffusion_model", patcher.model), compiled_cache)

            callbacks = {
                CallbacksMP.ON_LOAD: on_load_refresh,
                CallbacksMP.ON_PRE_RUN: lambda patcher, *_: sync_compiled_blocks(patcher),
                CallbacksMP.ON_APPLY_HOOKS: on_apply_hooks,
                CallbacksMP.ON_CLEANUP: lambda *_: clear_input_cache(),
                CallbacksMP.ON_DETACH: on_detach_release,
            }
            for event, callback in callbacks.items():
                if hasattr(cloned, "remove_callbacks_with_key"):
                    cloned.remove_callbacks_with_key(event, "neon_kernels")
                cloned.add_callback_with_key(event, "neon_kernels", callback)
        elif has_compilable_blocks and _can_compile_patcher(cloned):
            _attach_compiled_blocks(getattr(cloned.model, "diffusion_model", cloned.model), compiled_cache)
    return cloned


def register_comfyui_attention() -> list[str]:
    """Register Neon attention backends in ComfyUI's global attention registry when available."""
    if not is_rdna4_available():
        return []
    try:
        from comfy.ldm.modules.attention import register_attention_function
    except ImportError:
        return []
    registered = []
    for name, backend in (("neon_auto", "auto"), ("neon_flash2", "flash2"), ("neon_sage2", "sage2")):
        register_attention_function(name, comfyui_attention(backend))  # type: ignore[arg-type]
        registered.append(name)
    return registered


class NeonPatchModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "attention": (["auto", "sage2", "flash2", "none"], {"default": "auto"}),
                "linear_mode": (["int8", "fp8", "bf16", "none"], {"default": "int8"}),
                "hadamard": ("BOOLEAN", {"default": True}),
                "compile_blocks": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "advanced/model_patches"

    def patch(self, model, attention: str, linear_mode: str, hadamard: bool, compile_blocks: bool):
        return (
            patch_comfyui_model(
                model,
                attention=attention,  # type: ignore[arg-type]
                linear_mode=linear_mode,  # type: ignore[arg-type]
                hadamard=hadamard,
                compile_blocks=compile_blocks,
            ),
        )


NODE_CLASS_MAPPINGS = {
    "NeonPatchModel": NeonPatchModel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NeonPatchModel": "Patch Model (Neon RDNA 4)",
}
