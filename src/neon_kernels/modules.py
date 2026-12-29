from __future__ import annotations

from contextlib import contextmanager
import fnmatch
import threading
from typing import Callable, Iterator, Literal, Sequence
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fx_passes import install_inductor_passes
from .runtime import persistent_allocation_context
from .torch_ops import (
    _ORIGINAL_SDPA,
    _needs_autograd,
    _should_pack_flat_a,
    attention,
    hadamard64_transform,
    is_rdna4_available,
    linear,
    pack_tile128,
    quantize_int8,
    quantized_linear,
    unpack_tile128,
)

# Single-entry weakref memo eliminates redundant pack/quantize across shared inputs (Q/K/V, SwiGLU Gate/Up)
_INPUT_CACHE = threading.local()
_INPUT_CACHE_GUARDS: list[Callable[[], bool]] = []
_INPUT_CACHE_GUARD_LOCK = threading.Lock()
_HADAMARD_FP8_SCALE = 0.25  # E4M3 normal range [0.0039, 112.0] after H_64 outlier smoothing

_TRANSFORMER_BLOCK_CONTAINERS = (
    "blocks",
    "double_blocks",
    "single_blocks",
    "double_stream_blocks",
    "single_stream_blocks",
    "double_stream_layers",
    "single_stream_layers",
    "double_layers",
    "single_layers",
    "transformer_blocks",
    "single_transformer_blocks",
    "joint_blocks",
    "joint_transformer_blocks",
    "temporal_transformer_blocks",
    "visual_transformer_blocks",
    "text_transformer_blocks",
    "vace_blocks",
    "layerwise_blocks",
    "layers",
    "layer",
    "block",
    "noise_refiner",
    "context_refiner",
    "ref_image_refiner",
    "refiner_blocks",
    "siglip_refiner",
    "content_mode_blocks",
)

_ADAPTER_MODULE_NAMES = frozenset(
    {
        "lora_A",
        "lora_B",
        "lora_embedding_A",
        "lora_embedding_B",
        "lora_magnitude_vector",
    }
)

_SENSITIVE_QUANTIZED_PATTERNS = (
    "lm_head",
    "*embed*",
    "*merger*",
    "*projector*",
    "*adapter*",
    "proj_out",
    "proj_in",
    "norm_out",
    "final_layer",
    "img_in",
    "txt_in",
    "time_in",
    "vector_in",
    "guidance_in",
)


def register_input_cache_guard(predicate: Callable[[], bool]) -> None:
    """Register a predicate that returns True when the thread-local activation cache should be bypassed."""
    with _INPUT_CACHE_GUARD_LOCK:
        if predicate not in _INPUT_CACHE_GUARDS:
            _INPUT_CACHE_GUARDS.append(predicate)


def _is_input_cache_bypassed() -> bool:
    if not _INPUT_CACHE_GUARDS:
        return False
    with _INPUT_CACHE_GUARD_LOCK:
        guards = list(_INPUT_CACHE_GUARDS)
    return any(predicate() for predicate in guards)


def _thread_cache_cell() -> list[tuple[object, ...] | None]:
    cell = getattr(_INPUT_CACHE, "cell", None)
    if cell is None:
        cell = [None]
        _INPUT_CACHE.cell = cell
    return cell


def clear_input_cache() -> None:
    """Release any cached activation entry held for the current thread."""
    cell = getattr(_INPUT_CACHE, "cell", None)
    if cell is not None:
        cell[0] = None


def _tensor_version(tensor: torch.Tensor) -> int:
    return -1 if tensor.is_inference() else int(tensor._version)


def _get_or_pack_input(x: torch.Tensor, key_tag: tuple[object, ...], builder: Callable[[], object]):
    # Inference tensors do not track _version, so in-place mutations (e.g. x.addcmul_) would return stale cache hits
    if (
        torch.compiler.is_compiling()
        or x.is_inference()
        or _is_input_cache_bypassed()
        or (x.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        return builder()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else 0
    version = _tensor_version(x)
    cell = _thread_cache_cell()
    entry = cell[0]
    if entry is not None:
        reference, cached_version, cached_stream, tag, payload = entry
        if reference() is x and version == cached_version and cached_stream == stream_handle and tag == key_tag:
            return payload
    payload = builder()
    try:
        # Capture the concrete per-thread list cell so cross-thread GC evicts the owning thread's slot
        def _evict(dead_reference, target_cell=cell):
            current = target_cell[0]
            if current is not None and current[0] is dead_reference:
                target_cell[0] = None

        cell[0] = (weakref.ref(x, _evict), version, stream_handle, key_tag, payload)
    except TypeError:
        cell[0] = None
    return payload


def _pack_linear_weight(
    weight: torch.Tensor,
    mode: Literal["bf16", "int8", "fp8"],
    hadamard: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if torch.compiler.is_compiling():
        if mode == "bf16":
            return pack_tile128(weight.to(dtype=torch.bfloat16).contiguous(), 64), None
        rotate = hadamard and (weight.shape[1] % 128 == 0)
        source = hadamard64_transform(weight) if rotate else weight.float()
        if mode == "int8":
            scale = source.abs().amax(dim=1).clamp_min(1e-6) / 127.0
            quantized = (source / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        else:
            scale = source.abs().amax(dim=1).clamp_min(1e-6) / 448.0
            quantized = (source / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return pack_tile128(quantized, 128), scale.contiguous()

    # Produce non-inference buffers outside allocator graphs so caches stay persistent and writable
    with persistent_allocation_context(), torch.inference_mode(False), torch.no_grad():
        weight_source = weight.clone() if weight.is_inference() else weight
        if mode == "bf16":
            return pack_tile128(weight_source.to(dtype=torch.bfloat16).contiguous(), 64), None
        rotate = hadamard and (weight_source.shape[1] % 128 == 0)
        source = hadamard64_transform(weight_source) if rotate else weight_source.float()
        if mode == "int8":
            scale = source.abs().amax(dim=1).clamp_min(1e-6) / 127.0
            quantized = (source / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        else:
            scale = source.abs().amax(dim=1).clamp_min(1e-6) / 448.0
            quantized = (source / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return pack_tile128(quantized, 128), scale.contiguous()


class _PackedWeightCache:
    """Plain-attribute packed weight cache (never registered as nn.Module buffers to prevent dtype corruption)."""

    __slots__ = ("key", "signature", "weight_tiled", "weight_scale")

    def __init__(self) -> None:
        self.key: tuple[object, ...] | None = None
        self.signature: object = None
        self.weight_tiled: torch.Tensor | None = None
        self.weight_scale: torch.Tensor | None = None

    def clear(self) -> None:
        self.key = None
        self.signature = None
        self.weight_tiled = None
        self.weight_scale = None

    def get(
        self,
        key: tuple[object, ...],
        signature: object = None,
        signature_matcher: Callable[[object, object], bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if self.key != key or self.weight_tiled is None:
            return None
        if signature is not None:
            matched = (
                signature_matcher(signature, self.signature)
                if signature_matcher is not None
                else (signature == self.signature)
            )
            if not matched:
                return None
        return self.weight_tiled, self.weight_scale

    def set(
        self,
        key: tuple[object, ...],
        signature: object,
        weight_tiled: torch.Tensor,
        weight_scale: torch.Tensor | None,
    ) -> None:
        self.key = key
        self.signature = signature
        self.weight_tiled = weight_tiled
        self.weight_scale = weight_scale

    def refresh_in_place(
        self,
        key: tuple[object, ...],
        packed: torch.Tensor,
        scale: torch.Tensor | None,
    ) -> None:
        with torch.inference_mode(False), torch.no_grad():
            if (
                self.weight_tiled is not None
                and not self.weight_tiled.is_inference()
                and self.weight_tiled.shape == packed.shape
                and self.weight_tiled.dtype == packed.dtype
                and self.weight_tiled.device == packed.device
            ):
                self.weight_tiled.copy_(packed)
            else:
                self.weight_tiled = packed
            if scale is None:
                self.weight_scale = None
            elif (
                self.weight_scale is not None
                and not self.weight_scale.is_inference()
                and self.weight_scale.shape == scale.shape
                and self.weight_scale.dtype == scale.dtype
                and self.weight_scale.device == scale.device
            ):
                self.weight_scale.copy_(scale)
            else:
                self.weight_scale = scale
            self.signature = None
            self.key = key


def _dequantize_cached_weight(
    weight_tiled: torch.Tensor,
    weight_scale: torch.Tensor | None,
    out_features: int,
    in_features: int,
    hadamard: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    unpacked = unpack_tile128(weight_tiled, out_features, in_features)
    if weight_scale is None:
        return unpacked.to(device=device, dtype=dtype)
    reconstructed = unpacked.float() * weight_scale.float()[:, None]
    if hadamard:
        reconstructed = hadamard64_transform(reconstructed)
    return reconstructed.to(device=device, dtype=dtype)


def _fallback_linear_epilogue(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    activation: Literal["none", "gelu", "silu"],
    residual: torch.Tensor | None,
    gate: torch.Tensor | None,
    out_tiled: bool,
    out_features: int,
) -> torch.Tensor:
    weight_cast = weight.to(device=x.device, dtype=x.dtype)
    bias_cast = bias.to(device=x.device, dtype=x.dtype) if bias is not None else None
    output = F.linear(x, weight_cast, bias_cast)
    if activation == "gelu":
        output = F.gelu(output, approximate="tanh")
    elif activation == "silu":
        output = F.silu(output)
    if residual is not None:
        residual_cast = residual.to(device=output.device, dtype=output.dtype)
        output = residual_cast + (gate.to(device=output.device, dtype=output.dtype) * output if gate is not None else output)
    return pack_tile128(output.reshape(-1, out_features), 64) if out_tiled else output


def _can_run_neon_linear(
    x: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    mode: Literal["bf16", "int8", "fp8"],
    out_tiled: bool,
    requires_grad: bool,
) -> bool:
    if requires_grad or not is_rdna4_available(x.device) or out_features % 2 != 0:
        return False
    if x.ndim == 4:
        rows = x.shape[0] * 128
        return (
            mode == "bf16"
            and x.dtype == torch.bfloat16
            and rows > 0
            and (not out_tiled or (rows % 128 == 0 and out_features % 128 == 0))
        )
    rows = x.numel() // in_features
    if rows < 64:
        return False
    if out_tiled and (rows % 128 != 0 or out_features % 128 != 0):
        return False
    if mode == "bf16":
        return x.dtype == torch.bfloat16
    return x.dtype in (torch.bfloat16, torch.float16, torch.float32) and (in_features % 128 == 0)


def _forward_linear(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    weight_tiled: torch.Tensor,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    in_features: int,
    out_features: int,
    mode: Literal["bf16", "int8", "fp8"],
    hadamard: bool,
    activation: Literal["none", "gelu", "silu"] = "none",
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    out_tiled: bool = False,
) -> torch.Tensor:
    requires_grad = _needs_autograd(x, weight, bias, residual, gate)
    if not _can_run_neon_linear(
        x,
        in_features=in_features,
        out_features=out_features,
        mode=mode,
        out_tiled=out_tiled,
        requires_grad=requires_grad,
    ):
        x_flat = unpack_tile128(x, x.shape[0] * 128, in_features) if x.ndim == 4 else x
        weight_source = (
            weight
            if weight is not None
            else _dequantize_cached_weight(
                weight_tiled, weight_scale, out_features, in_features, hadamard, x_flat.dtype, x_flat.device
            )
        )
        return _fallback_linear_epilogue(
            x_flat,
            weight_source,
            bias,
            activation=activation,
            residual=residual,
            gate=gate,
            out_tiled=out_tiled,
            out_features=out_features,
        )

    bias_bf16 = bias.to(device=x.device, dtype=torch.bfloat16) if bias is not None else None
    if mode == "bf16":
        if x.ndim != 4:
            rows = x.numel() // in_features
            padded_k = weight_tiled.shape[1] * 32
            if (residual is None or rows % 128 == 0) and (
                (in_features != padded_k)
                or (in_features % 32 != 0)
                or _should_pack_flat_a(rows, out_features, in_features, 2, x.device)
            ):
                leading_shape = x.shape[:-1]
                a_tiled = _get_or_pack_input(
                    x, ("bf16_tile64", padded_k), lambda: pack_tile128(x.reshape(-1, in_features), 64)
                )
                residual_2d = residual.reshape(-1, out_features) if residual is not None else None
                output = linear(
                    a_tiled,
                    weight_tiled,
                    bias_bf16,
                    m=rows,
                    out_features=out_features,
                    activation=activation,
                    residual=residual_2d,
                    gate=gate,
                    out_tiled=out_tiled,
                )
                return output if out_tiled else output.reshape(*leading_shape, out_features)
        return linear(
            x,
            weight_tiled,
            bias_bf16,
            out_features=out_features,
            activation=activation,
            residual=residual,
            gate=gate,
            out_tiled=out_tiled,
        )

    input_dtype = x.dtype
    leading_shape = x.shape[:-1]
    x_2d = x.reshape(-1, in_features)
    x_2d_bf16 = x_2d if input_dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    rows = x_2d_bf16.shape[0]

    if mode == "int8":
        a_tiled, scale_a = _get_or_pack_input(
            x, ("int8_tile128", hadamard), lambda: quantize_int8(x_2d_bf16, rotate=hadamard)
        )
    else:
        def pack_fp8() -> tuple[torch.Tensor, torch.Tensor]:
            x_float = hadamard64_transform(x_2d_bf16) if hadamard else x_2d_bf16.float()
            row_scale = x_float.abs().amax(dim=1).clamp_min(1e-6) / 448.0
            a_fp8 = (x_float / row_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return pack_tile128(a_fp8, 128), row_scale.contiguous()

        a_tiled, scale_a = _get_or_pack_input(x, ("fp8_tile128", hadamard), pack_fp8)

    if weight_scale is None:
        raise RuntimeError(f"Quantized NeonLinear ({mode}) is missing weight_scale")
    residual_2d = residual.reshape(-1, out_features) if residual is not None else None
    output = quantized_linear(
        a_tiled,
        weight_tiled,
        scale_a,
        weight_scale,
        m=rows,
        n=out_features,
        bias=bias_bf16,
        activation=activation,
        residual=residual_2d,
        gate=gate,
        out_tiled=out_tiled,
    )
    if out_tiled:
        return output
    output = output.reshape(*leading_shape, out_features)
    return output if output.dtype == input_dtype else output.to(dtype=input_dtype)


class NeonLinear(nn.Linear):
    """
    Drop-in nn.Linear subclass using RDNA 4 LayoutTile128 GEMMs.
    Packs weights lazily on first Neon execution and keeps packed tensors outside nn.Module buffers
    so .to()/.bfloat16()/.half()/.cpu() never corrupt quantized dtypes or leak offloaded VRAM.
    """

    def __init__(
        self,
        weight: nn.Parameter | torch.Tensor,
        bias: nn.Parameter | torch.Tensor | None = None,
        *,
        mode: Literal["bf16", "int8", "fp8"] = "bf16",
        hadamard: bool = False,
        drop_weight: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        weight_parameter = weight if isinstance(weight, nn.Parameter) else nn.Parameter(weight, requires_grad=False)
        self.in_features = int(weight_parameter.shape[1])
        self.out_features = int(weight_parameter.shape[0])
        self.register_parameter("weight", weight_parameter)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            bias_parameter = bias if isinstance(bias, nn.Parameter) else nn.Parameter(bias, requires_grad=False)
            self.register_parameter("bias", bias_parameter)

        self.mode: Literal["bf16", "int8", "fp8"] = mode
        self.hadamard = bool(hadamard and (mode in ("int8", "fp8")) and (self.in_features % 128 == 0))
        self.drop_weight = bool(drop_weight)
        self._cache = _PackedWeightCache()

        if (
            self.drop_weight
            and weight_parameter.is_cuda
            and is_rdna4_available(weight_parameter.device)
            and self.out_features % 2 == 0
            and (self.mode == "bf16" or self.in_features % 128 == 0)
        ):
            packed, scale = _pack_linear_weight(weight_parameter, self.mode, self.hadamard)
            self._cache.set(("dropped", str(weight_parameter.device)), None, packed, scale)
            self.register_parameter("weight", None)

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        mode: Literal["bf16", "int8", "fp8"] = "bf16",
        hadamard: bool = False,
        drop_weight: bool = False,
    ) -> NeonLinear:
        return cls(module.weight, module.bias, mode=mode, hadamard=hadamard, drop_weight=drop_weight)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mode={self.mode!r}, hadamard={self.hadamard}"
        )

    def has_resident_packed(self, device: torch.device) -> bool:
        if self._cache.weight_tiled is None:
            return False
        return self._cache.key in (("dropped", str(device)), ("resident_packed", str(device)))

    def release_cache(self) -> None:
        if self.weight is not None:
            self._cache.clear()

    def _apply(self, fn, recurse: bool = True):
        if self.weight is not None:
            self.release_cache()
        elif self._cache.weight_tiled is not None:
            # For drop_weight=True, only propagate device moves and never cast quantized weight/scale dtypes
            probe = torch.empty((), device=self._cache.weight_tiled.device, dtype=torch.bfloat16)
            moved = fn(probe)
            if moved.device != self._cache.weight_tiled.device:
                self._cache.weight_tiled = self._cache.weight_tiled.to(device=moved.device)
                if self._cache.weight_scale is not None:
                    self._cache.weight_scale = self._cache.weight_scale.to(device=moved.device)
                self._cache.key = ("dropped", str(moved.device))
        return super()._apply(fn, recurse=recurse)

    def refresh_packed(self, device: torch.device | None = None) -> None:
        """Repack resident GPU weight in-place so compiled graphs pick up LoRA changes without recompiling."""
        weight = self.weight
        if weight is None:
            return
        if not weight.is_cuda or not is_rdna4_available(weight.device):
            self.release_cache()
            return
        target_device = weight.device if device is None else device
        if weight.device != target_device:
            self.release_cache()
            return
        packed, scale = _pack_linear_weight(weight, self.mode, self.hadamard)
        key = ("resident", _tensor_version(weight), weight.data_ptr(), str(target_device))
        self._cache.refresh_in_place(key, packed, scale)

    def _ensure_packed(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
        if torch.compiler.is_compiling():
            if self._cache.weight_tiled is not None:
                return self._cache.weight_tiled, self._cache.weight_scale
            if self.weight is None:
                raise RuntimeError("NeonLinear has drop_weight=True with no cached packed weight")
            return _pack_linear_weight(self.weight.to(device=device), self.mode, self.hadamard)
        if self._cache.key == ("resident_packed", str(device)) and self._cache.weight_tiled is not None:
            return self._cache.weight_tiled, self._cache.weight_scale
        if self.weight is None:
            if self._cache.weight_tiled is None:
                raise RuntimeError("NeonLinear has drop_weight=True with no cached packed weight")
            if self._cache.weight_tiled.device != device:
                weight_tiled = self._cache.weight_tiled.to(device=device)
                weight_scale = (
                    self._cache.weight_scale.to(device=device) if self._cache.weight_scale is not None else None
                )
                return weight_tiled, weight_scale
            return self._cache.weight_tiled, self._cache.weight_scale
        weight = self.weight
        if weight.device != device:
            return _pack_linear_weight(weight.to(device=device), self.mode, self.hadamard)
        key = ("resident", _tensor_version(weight), weight.data_ptr(), str(device))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        packed, scale = _pack_linear_weight(weight, self.mode, self.hadamard)
        self._cache.set(key, None, packed, scale)
        return packed, scale

    def forward(
        self,
        x: torch.Tensor,
        *,
        activation: Literal["none", "gelu", "silu"] = "none",
        residual: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        out_tiled: bool = False,
    ) -> torch.Tensor:
        requires_grad = _needs_autograd(x, self.weight, self.bias, residual, gate)
        if not _can_run_neon_linear(
            x,
            in_features=self.in_features,
            out_features=self.out_features,
            mode=self.mode,
            out_tiled=out_tiled,
            requires_grad=requires_grad,
        ):
            x_flat = unpack_tile128(x, x.shape[0] * 128, self.in_features) if x.ndim == 4 else x
            if self.weight is not None and not self.has_resident_packed(x_flat.device):
                weight_source = self.weight
            else:
                weight_tiled, weight_scale = self._ensure_packed(x_flat.device)
                weight_source = _dequantize_cached_weight(
                    weight_tiled,
                    weight_scale,
                    self.out_features,
                    self.in_features,
                    self.hadamard,
                    x_flat.dtype,
                    x_flat.device,
                )
            return _fallback_linear_epilogue(
                x_flat,
                weight_source,
                self.bias,
                activation=activation,
                residual=residual,
                gate=gate,
                out_tiled=out_tiled,
                out_features=self.out_features,
            )

        resident_packed = self.has_resident_packed(x.device)
        if not resident_packed and self.weight is not None and self.weight.device != x.device:
            self.release_cache()
            weight_on_device = self.weight.to(device=x.device)
            weight_tiled, weight_scale = _pack_linear_weight(weight_on_device, self.mode, self.hadamard)
            return _forward_linear(
                x,
                weight_on_device,
                weight_tiled,
                weight_scale,
                self.bias,
                in_features=self.in_features,
                out_features=self.out_features,
                mode=self.mode,
                hadamard=self.hadamard,
                activation=activation,
                residual=residual,
                gate=gate,
                out_tiled=out_tiled,
            )

        weight_tiled, weight_scale = self._ensure_packed(x.device)
        return _forward_linear(
            x,
            None if resident_packed else self.weight,
            weight_tiled,
            weight_scale,
            self.bias,
            in_features=self.in_features,
            out_features=self.out_features,
            mode=self.mode,
            hadamard=self.hadamard,
            activation=activation,
            residual=residual,
            gate=gate,
            out_tiled=out_tiled,
        )


class _ProjectionContainer(nn.Module):
    """Preserves Diffusers FeedForward state_dict path `net.0.proj.*`."""

    def __init__(self, proj: NeonLinear) -> None:
        super().__init__()
        self.proj = proj


class NeonMLP(nn.Module):
    """
    Fused fc1 -> gelu_tanh/silu -> fc2 keeping intermediate hidden activations in LayoutTile128.
    Preserves original child module structure so state_dict keys and LoRA weight paths match identically.
    """

    def __init__(
        self,
        fc1: NeonLinear,
        fc2: NeonLinear,
        activation: Literal["gelu", "silu"] = "gelu",
        *,
        fc1_name: str = "fc1",
        fc2_name: str = "fc2",
        layout: Literal["direct", "diffusers_feedforward"] = "direct",
        dropout: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.activation = activation
        self._layout = layout
        if layout == "diffusers_feedforward":
            self._fc1_path: tuple[str, ...] = ("net", "0", "proj")
            self._fc2_path: tuple[str, ...] = ("net", "2")
            self.net = nn.ModuleList([_ProjectionContainer(fc1), dropout if dropout is not None else nn.Identity(), fc2])
        else:
            self._fc1_path = (fc1_name,)
            self._fc2_path = (fc2_name,)
            self.add_module(fc1_name, fc1)
            self.add_module(fc2_name, fc2)

    def _resolve_child(self, path: tuple[str, ...]) -> NeonLinear:
        current: nn.Module = self
        for segment in path:
            current = current._modules[segment]  # type: ignore[assignment]
        return current  # type: ignore[return-value]

    @property
    def fc1(self) -> NeonLinear:
        return self._resolve_child(self._fc1_path)

    @property
    def fc2(self) -> NeonLinear:
        return self._resolve_child(self._fc2_path)

    def __getitem__(self, index: int) -> nn.Module:
        key = str(index)
        if key in self._modules:
            return self._modules[key]  # type: ignore[return-value]
        raise IndexError(f"NeonMLP has no child module at index {index}")

    @staticmethod
    def _is_direct_resident(layer: NeonLinear, device: torch.device) -> bool:
        if getattr(layer, "requires_external_cast", None) is not None and layer.requires_external_cast(device):
            return False
        if layer.has_resident_packed(device):
            return True
        if layer.weight is not None:
            return layer.weight.device == device
        return layer._cache.weight_tiled is not None and layer._cache.weight_tiled.device == device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fc1, fc2 = self.fc1, self.fc2
        if _needs_autograd(x, fc1.weight, fc1.bias, fc2.weight, fc2.bias) or not is_rdna4_available(x.device):
            return fc2(fc1(x, activation=self.activation))

        leading_shape = x.shape[:-1]
        x_2d = x.reshape(-1, fc1.in_features)
        rows = x_2d.shape[0]
        resident_direct = self._is_direct_resident(fc1, x.device) and self._is_direct_resident(fc2, x.device)

        if (
            resident_direct
            and fc1.mode == "bf16"
            and fc2.mode == "bf16"
            and x.dtype == torch.bfloat16
            and rows % 128 == 0
            and fc1.out_features % 128 == 0
            and fc2.out_features % 2 == 0
        ):
            hidden_tiled = fc1(x_2d, activation=self.activation, out_tiled=True)
            return fc2(hidden_tiled).reshape(*leading_shape, fc2.out_features)

        if (
            resident_direct
            and fc1.mode == "int8"
            and fc2.mode == "fp8"
            and fc2.hadamard
            and rows >= 64
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and fc1.in_features % 128 == 0
            and fc1.out_features % 128 == 0
            and fc2.out_features % 2 == 0
        ):
            input_dtype = x.dtype
            x_2d_bf16 = x_2d if input_dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
            weight1_tiled, scale_weight1 = fc1._ensure_packed(x.device)
            weight2_tiled, scale_weight2 = fc2._ensure_packed(x.device)
            if scale_weight1 is None or scale_weight2 is None:
                return fc2(fc1(x, activation=self.activation))
            bias1 = fc1.bias.to(device=x.device, dtype=torch.bfloat16) if fc1.bias is not None else None
            bias2 = fc2.bias.to(device=x.device, dtype=torch.bfloat16) if fc2.bias is not None else None
            a1_tiled, scale_a1 = _get_or_pack_input(
                x, ("int8_tile128", fc1.hadamard), lambda: quantize_int8(x_2d_bf16, rotate=fc1.hadamard)
            )
            hidden_fp8 = quantized_linear(
                a1_tiled,
                weight1_tiled,
                scale_a1,
                scale_weight1,
                m=rows,
                n=fc1.out_features,
                bias=bias1,
                activation=self.activation,
                out_tiled=True,
                output_dtype="fp8_hadamard64",
                inverse_scale_out=1.0 / _HADAMARD_FP8_SCALE,
            )
            output = quantized_linear(
                hidden_fp8,
                weight2_tiled,
                _HADAMARD_FP8_SCALE,
                scale_weight2,
                m=rows,
                n=fc2.out_features,
                bias=bias2,
            )
            output = output.reshape(*leading_shape, fc2.out_features)
            return output if output.dtype == input_dtype else output.to(dtype=input_dtype)

        return fc2(fc1(x, activation=self.activation))


def is_quantized_module(module: nn.Module) -> bool:
    """Detect pre-quantized modules (comfy_kitchen, FP8, GGUF, torchao, BitsAndBytes, CombinedLinear)."""
    if (
        getattr(module, "_combined_linear", None) is not None
        or getattr(module, "scale_weight", None) is not None
        or getattr(module, "weight_scale", None) is not None
        or getattr(module, "quant_format", None) is not None
    ):
        return True
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor):
        if type(weight) not in (torch.Tensor, nn.Parameter) or type(weight.data) is not torch.Tensor:
            return True
        if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return True
    return False


def _has_offload_hook(module: nn.Module) -> bool:
    return getattr(module, "_hf_hook", None) is not None or getattr(module, "_diffusers_hook", None) is not None


def _is_eligible_linear(module: nn.Module, minimum_dimension: int) -> bool:
    return (
        isinstance(module, nn.Linear)
        and not isinstance(module, NeonLinear)
        and module.weight is not None
        and module.in_features >= minimum_dimension
        and module.out_features >= minimum_dimension
        and not is_quantized_module(module)
        and not _has_offload_hook(module)
    )


def _match_activation_module(module: nn.Module) -> Literal["gelu", "silu"] | None:
    if isinstance(module, nn.SiLU):
        return "silu"
    if isinstance(module, nn.GELU) and getattr(module, "approximate", "none") == "tanh":
        return "gelu"
    return None


def _is_sensitive_path(parent: nn.Module, name: str, path: str, linear_mode: str) -> bool:
    if name in _ADAPTER_MODULE_NAMES:
        return True
    if linear_mode not in ("int8", "fp8"):
        return False
    if name == "gate" and hasattr(parent, "experts"):
        return True
    for pattern in _SENSITIVE_QUANTIZED_PATTERNS:
        if fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(path, pattern):
            return True
    return False


def _path_allowed(path: str, include: Sequence[str] | None, exclude: Sequence[str] | None) -> bool:
    if include is not None and not any(fnmatch.fnmatchcase(path, pattern) for pattern in include):
        return False
    if exclude is not None and any(fnmatch.fnmatchcase(path, pattern) for pattern in exclude):
        return False
    return True


def _make_neon_mlp(
    fc1: nn.Linear,
    fc2: nn.Linear,
    activation: Literal["gelu", "silu"],
    linear_mode: Literal["bf16", "int8", "fp8"],
    hadamard: bool,
    *,
    drop_weight: bool,
    linear_factory: Callable[..., NeonLinear],
    fc1_name: str = "fc1",
    fc2_name: str = "fc2",
    layout: Literal["direct", "diffusers_feedforward"] = "direct",
    dropout: nn.Module | None = None,
) -> NeonMLP:
    use_hadamard_fp8_chain = (
        linear_mode == "int8"
        and hadamard
        and fc1.in_features % 128 == 0
        and fc1.out_features % 128 == 0
    )
    fc2_mode: Literal["bf16", "int8", "fp8"] = "fp8" if use_hadamard_fp8_chain else linear_mode
    return NeonMLP(
        linear_factory(fc1, mode=linear_mode, hadamard=hadamard, drop_weight=drop_weight),
        linear_factory(fc2, mode=fc2_mode, hadamard=hadamard, drop_weight=drop_weight),
        activation=activation,
        fc1_name=fc1_name,
        fc2_name=fc2_name,
        layout=layout,
        dropout=dropout,
    )


def _iter_transformer_block_entries(
    root: nn.Module,
    prefix: str = "",
) -> Iterator[tuple[str, nn.Module]]:
    """Recursively discover transformer blocks in ModuleList and ModuleDict containers."""
    for name, child in root.named_children():
        path = f"{prefix}.{name}" if prefix else name
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in ("*embed*", "*merger*", "*projector*", "*adapter*")):
            continue
        if name in _TRANSFORMER_BLOCK_CONTAINERS:
            if isinstance(child, nn.ModuleList):
                for index, block in enumerate(child):
                    yield f"{path}.{index}", block
                continue
            if isinstance(child, nn.ModuleDict):
                for key, value in child.items():
                    if isinstance(value, nn.ModuleList):
                        for index, block in enumerate(value):
                            yield f"{path}.{key}.{index}", block
                    else:
                        yield f"{path}.{key}", value
                continue
        if isinstance(child, nn.Module) and not isinstance(child, (nn.Linear, NeonLinear, NeonMLP)):
            yield from _iter_transformer_block_entries(child, prefix=path)


def _iter_neon_patches(
    model: nn.Module,
    *,
    linear_mode: Literal["bf16", "int8", "fp8"],
    hadamard: bool,
    minimum_dimension: int,
    drop_weight: bool = False,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    linear_factory: Callable[..., NeonLinear] = NeonLinear.from_linear,
    prefix: str = "",
) -> Iterator[tuple[nn.Module, str, str, nn.Module]]:
    # Iterate module names rather than (name, child) pairs so replaced nn.Linear weights free immediately under drop_weight=True
    for name in list(model._modules.keys()):
        child = model._modules.get(name)
        if child is None:
            continue
        path = f"{prefix}.{name}" if prefix else name
        if isinstance(child, (NeonLinear, NeonMLP)) or _is_sensitive_path(model, name, path, linear_mode):
            continue
        if exclude is not None and any(fnmatch.fnmatchcase(path, pattern) for pattern in exclude):
            continue

        # 1. Plain nn.Sequential([Linear, GELU(tanh) | SiLU, Linear])
        if type(child) is nn.Sequential and len(child) == 3 and not _has_offload_hook(child):
            first, middle, last = child[0], child[1], child[2]
            activation = _match_activation_module(middle)
            if (
                activation is not None
                and _is_eligible_linear(first, minimum_dimension)
                and _is_eligible_linear(last, minimum_dimension)
                and first.out_features == last.in_features
                and _path_allowed(f"{path}.0", include, exclude)
                and _path_allowed(f"{path}.2", include, exclude)
            ):
                replacement = _make_neon_mlp(
                    first,
                    last,
                    activation,
                    linear_mode,
                    hadamard,
                    drop_weight=drop_weight,
                    linear_factory=linear_factory,
                    fc1_name="0",
                    fc2_name="2",
                )
                del child, first, middle, last
                yield (model, name, path, replacement)
                continue

        # 2. GPT2FeedForward-style {layer1, activation, layer2}
        child_modules = dict(child.named_children())
        if (
            set(child_modules.keys()) == {"layer1", "activation", "layer2"}
            and not _has_offload_hook(child)
        ):
            first, middle, last = child_modules["layer1"], child_modules["activation"], child_modules["layer2"]
            activation = _match_activation_module(middle)
            if (
                activation is not None
                and _is_eligible_linear(first, minimum_dimension)
                and _is_eligible_linear(last, minimum_dimension)
                and first.out_features == last.in_features
                and _path_allowed(f"{path}.layer1", include, exclude)
                and _path_allowed(f"{path}.layer2", include, exclude)
            ):
                replacement = _make_neon_mlp(
                    first,
                    last,
                    activation,
                    linear_mode,
                    hadamard,
                    drop_weight=drop_weight,
                    linear_factory=linear_factory,
                    fc1_name="layer1",
                    fc2_name="layer2",
                )
                del child, child_modules, first, middle, last
                yield (model, name, path, replacement)
                continue

        # 3. Diffusers FeedForward (`net = ModuleList([GELU(proj=Linear, approximate='tanh'), Dropout(0), Linear])`)
        if (
            set(child_modules.keys()) == {"net"}
            and isinstance(child_modules["net"], nn.ModuleList)
            and len(child_modules["net"]) == 3
            and not _has_offload_hook(child)
        ):
            net = child_modules["net"]
            proj_activation, dropout_module, last = net[0], net[1], net[2]
            proj_linear = getattr(proj_activation, "proj", None)
            is_tanh_gelu_proj = (
                type(proj_activation).__name__ == "GELU"
                and getattr(proj_activation, "approximate", "none") == "tanh"
                and isinstance(proj_linear, nn.Linear)
                and _is_eligible_linear(proj_linear, minimum_dimension)
            )
            is_zero_dropout = isinstance(dropout_module, nn.Identity) or (
                isinstance(dropout_module, nn.Dropout) and dropout_module.p == 0.0
            )
            if (
                is_tanh_gelu_proj
                and is_zero_dropout
                and _is_eligible_linear(last, minimum_dimension)
                and proj_linear.out_features == last.in_features
                and _path_allowed(f"{path}.net.0.proj", include, exclude)
                and _path_allowed(f"{path}.net.2", include, exclude)
            ):
                replacement = _make_neon_mlp(
                    proj_linear,
                    last,
                    "gelu",
                    linear_mode,
                    hadamard,
                    drop_weight=drop_weight,
                    linear_factory=linear_factory,
                    layout="diffusers_feedforward",
                    dropout=dropout_module,
                )
                del child, child_modules, net, proj_activation, proj_linear, last
                yield (model, name, path, replacement)
                continue

        del child_modules
        if _is_eligible_linear(child, minimum_dimension):
            if _path_allowed(path, include, exclude):
                replacement = linear_factory(child, mode=linear_mode, hadamard=hadamard, drop_weight=drop_weight)
                del child
                yield (model, name, path, replacement)
        else:
            yield from _iter_neon_patches(
                child,
                linear_mode=linear_mode,
                hadamard=hadamard,
                minimum_dimension=minimum_dimension,
                drop_weight=drop_weight,
                include=include,
                exclude=exclude,
                linear_factory=linear_factory,
                prefix=path,
            )


def _iter_target_neon_patches(
    target: nn.Module,
    *,
    linear_mode: Literal["bf16", "int8", "fp8"],
    hadamard: bool,
    minimum_dimension: int,
    drop_weight: bool = False,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    linear_factory: Callable[..., NeonLinear] = NeonLinear.from_linear,
) -> Iterator[tuple[nn.Module, str, str, nn.Module]]:
    """
    Yield linear/MLP patches for a model. For quantized modes (int8/fp8) on transformer models,
    restrict quantization to discovered transformer blocks so sensitive input/text embedders,
    timestep modulations, MoE routers, and final output heads stay in full precision.
    """
    if linear_mode in ("int8", "fp8"):
        block_entries = list(_iter_transformer_block_entries(target))
        if block_entries:
            for block_prefix, block in block_entries:
                yield from _iter_neon_patches(
                    block,
                    linear_mode=linear_mode,
                    hadamard=hadamard,
                    minimum_dimension=minimum_dimension,
                    drop_weight=drop_weight,
                    include=include,
                    exclude=exclude,
                    linear_factory=linear_factory,
                    prefix=block_prefix,
                )
            return
    yield from _iter_neon_patches(
        target,
        linear_mode=linear_mode,
        hadamard=hadamard,
        minimum_dimension=minimum_dimension,
        drop_weight=drop_weight,
        include=include,
        exclude=exclude,
        linear_factory=linear_factory,
    )


def _collect_target_neon_patches(
    target: nn.Module,
    *,
    linear_mode: Literal["bf16", "int8", "fp8"],
    hadamard: bool,
    minimum_dimension: int,
    drop_weight: bool = False,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    linear_factory: Callable[..., NeonLinear] = NeonLinear.from_linear,
) -> list[tuple[nn.Module, str, str, nn.Module]]:
    return list(
        _iter_target_neon_patches(
            target,
            linear_mode=linear_mode,
            hadamard=hadamard,
            minimum_dimension=minimum_dimension,
            drop_weight=drop_weight,
            include=include,
            exclude=exclude,
            linear_factory=linear_factory,
        )
    )


def patch_model(
    model: nn.Module,
    *,
    linear_mode: Literal["bf16", "int8", "fp8", "none"] = "bf16",
    hadamard: bool = False,
    minimum_dimension: int = 128,
    drop_weight: bool = False,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
) -> nn.Module:
    """Recursively replace eligible nn.Linear layers and fused MLPs with Neon modules."""
    if linear_mode == "none":
        return model
    install_inductor_passes()
    for parent, attribute_name, _, replacement in _iter_target_neon_patches(
        model,
        linear_mode=linear_mode,
        hadamard=hadamard,
        minimum_dimension=minimum_dimension,
        drop_weight=drop_weight,
        include=include,
        exclude=exclude,
    ):
        setattr(parent, attribute_name, replacement)
    if drop_weight and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def refresh_neon_caches(model: nn.Module, device: torch.device | None = None) -> None:
    """Refresh all NeonLinear packed weight caches (e.g. after PEFT/Diffusers fuse_lora or weight edits)."""
    for module in model.modules():
        if isinstance(module, NeonLinear):
            module.refresh_packed(device)


def release_neon_caches(model: nn.Module) -> None:
    """Release all NeonLinear packed weight caches and clear the thread-local activation cache."""
    clear_input_cache()
    for module in model.modules():
        if isinstance(module, NeonLinear):
            module.release_cache()


def _make_sdpa_wrapper(backend: Literal["auto", "flash2", "sage2"]):
    def _wrapped_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        return attention(
            query,
            key,
            value,
            backend=backend,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    _wrapped_sdpa.__name__ = f"neon_sdpa_{backend}"
    return _wrapped_sdpa


_SDPA_WRAPPERS = {
    "auto": _make_sdpa_wrapper("auto"),
    "flash2": _make_sdpa_wrapper("flash2"),
    "sage2": _make_sdpa_wrapper("sage2"),
}
_SDPA_CONTEXT_LOCK = threading.Lock()
_SDPA_STACK: list[Callable] = []


@contextmanager
def sdpa_context(backend: Literal["auto", "flash2", "sage2"] = "auto") -> Iterator[None]:
    """Thread-safe context manager routing F.scaled_dot_product_attention to Neon attention."""
    if backend not in _SDPA_WRAPPERS:
        raise ValueError(f"Unsupported sdpa_context backend {backend!r}; expected 'auto', 'flash2', or 'sage2'")
    wrapper = _SDPA_WRAPPERS[backend]
    with _SDPA_CONTEXT_LOCK:
        _SDPA_STACK.append(F.scaled_dot_product_attention)
        F.scaled_dot_product_attention = wrapper  # type: ignore[assignment]
    try:
        yield
    finally:
        with _SDPA_CONTEXT_LOCK:
            previous = _SDPA_STACK.pop() if _SDPA_STACK else _ORIGINAL_SDPA
            F.scaled_dot_product_attention = previous  # type: ignore[assignment]
