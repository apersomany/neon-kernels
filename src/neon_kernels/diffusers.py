from __future__ import annotations

from typing import Literal

import torch

from .torch_ops import attention


class DiffusersAttentionProcessor:
    """
    Drop-in Diffusers AttnProcessor for standard UNet / single-stream non-RoPE attention blocks.
    For RoPE or MMDiT / Joint attention (Flux, SD3, Wan, Hunyuan, LTX, CogVideoX), use
    `register_diffusers_attention_backends()` or `sdpa_context()` with the model's native processor.
    """

    def __init__(self, backend: Literal["auto", "flash2", "sage2"] = "auto") -> None:
        self.backend: Literal["auto", "flash2", "sage2"] = backend

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        if kwargs.get("rotary_emb", None) is not None or kwargs.get("image_rotary_emb", None) is not None:
            raise ValueError(
                "DiffusersAttentionProcessor does not apply rotary embeddings; "
                "use register_diffusers_attention_backends() or sdpa_context() with the model's native processor"
            )
        if getattr(attn, "add_q_proj", None) is not None or getattr(attn, "is_joint", False):
            raise ValueError(
                "DiffusersAttentionProcessor does not support joint/MMDiT attention blocks; "
                "use register_diffusers_attention_backends() or sdpa_context() with the model's native processor"
            )

        residual = hidden_states
        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.reshape(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.reshape(batch_size, attn.heads, -1, attention_mask.shape[-1])
        if getattr(attn, "group_norm", None) is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif getattr(attn, "norm_cross", False):
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        head_dimension = key.shape[-1] // attn.heads
        norm_q = getattr(attn, "norm_q", None)
        norm_k = getattr(attn, "norm_k", None)
        for normalization_module in (norm_q, norm_k):
            normalized_shape = getattr(normalization_module, "normalized_shape", None)
            if normalized_shape is not None and tuple(normalized_shape) != (head_dimension,):
                raise ValueError(
                    f"DiffusersAttentionProcessor only supports per-head QK norm of shape ({head_dimension},), "
                    f"got {tuple(normalized_shape)}; use register_diffusers_attention_backends() or sdpa_context()"
                )

        query = query.reshape(batch_size, -1, attn.heads, head_dimension).transpose(1, 2)
        key = key.reshape(batch_size, -1, attn.heads, head_dimension).transpose(1, 2)
        value = value.reshape(batch_size, -1, attn.heads, head_dimension).transpose(1, 2)

        if norm_q is not None:
            query = norm_q(query)
        if norm_k is not None:
            key = norm_k(key)

        hidden_states = attention(
            query,
            key,
            value,
            backend=self.backend,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=getattr(attn, "scale", None),
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dimension).to(query.dtype)
        to_out = getattr(attn, "to_out", None)
        if to_out is not None:
            for output_layer in to_out:
                hidden_states = output_layer(hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if getattr(attn, "residual_connection", False):
            hidden_states = hidden_states + residual
        return hidden_states / getattr(attn, "rescale_output_factor", 1.0)


def _make_diffusers_backend(backend: Literal["auto", "flash2", "sage2"]):
    def _neon_diffusers_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
        **_kwargs,
    ) -> torch.Tensor:
        # Diffusers attention_dispatch passes BSHD tensors: [B, S, H, D]
        output_bhsd = attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            backend=backend,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        return output_bhsd.transpose(1, 2)

    _neon_diffusers_attention.__name__ = f"neon_diffusers_{backend}"
    return _neon_diffusers_attention


def register_diffusers_attention_backends() -> list[str]:
    """
    Register 'neon', 'neon_flash2', and 'neon_sage2' with Diffusers' native attention backend registry
    (when diffusers.models.attention_dispatch is installed). Returns registered backend names.
    """
    try:
        from diffusers.models import attention_dispatch  # type: ignore[import-not-found]
    except ImportError as error:
        raise ImportError(
            "diffusers with attention_dispatch is required for register_diffusers_attention_backends()"
        ) from error

    registry = getattr(attention_dispatch, "_AttentionBackendRegistry", None)
    if registry is None:
        raise RuntimeError("Installed diffusers version does not expose _AttentionBackendRegistry")

    registered: list[str] = []
    for name, backend in (("neon", "auto"), ("neon_flash2", "flash2"), ("neon_sage2", "sage2")):
        implementation = _make_diffusers_backend(backend)
        if hasattr(registry, "_backends"):
            registry._backends[name] = implementation
        elif hasattr(registry, "register"):
            registry.register(name)(implementation)
        else:
            raise RuntimeError("Unsupported Diffusers _AttentionBackendRegistry API")
        registered.append(name)
    return registered
