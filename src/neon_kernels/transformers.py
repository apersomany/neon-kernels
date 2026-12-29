from __future__ import annotations

from typing import Literal

import torch

from .torch_ops import attention


def _make_transformers_attention(backend: Literal["auto", "flash2", "sage2"]):
    def _neon_transformers_attention(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        position_bias: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        heads_q = query.shape[1]
        heads_kv = key.shape[1]
        enable_gqa = heads_q != heads_kv

        query_length = query.shape[2]
        kv_length = key.shape[2]
        causal_flag = is_causal if is_causal is not None else bool(getattr(module, "is_causal", True))
        use_causal = bool(query_length > 1 and attention_mask is None and causal_flag)

        # Match HF SDPA behavior for empty-cache prefill when kv_length > query_length
        if use_causal and kv_length > query_length:
            key = key[:, :, :query_length, :]
            value = value[:, :, :query_length, :]
            if position_bias is not None:
                position_bias = position_bias[:, :, :, :query_length]

        if position_bias is not None:
            try:
                from transformers.integrations.sdpa_attention import create_position_bias_mask

                attention_mask = create_position_bias_mask(position_bias, attention_mask, use_causal, query, key)
            except ImportError:
                combined_mask = position_bias if attention_mask is None else (attention_mask + position_bias)
                if use_causal:
                    causal_mask = torch.triu(
                        torch.full((query_length, kv_length), float("-inf"), device=query.device, dtype=combined_mask.dtype),
                        diagonal=1,
                    )
                    combined_mask = combined_mask + causal_mask
                attention_mask = combined_mask
            use_causal = False

        output = attention(
            query,
            key,
            value,
            backend=backend,
            attn_mask=attention_mask,
            dropout_p=dropout,
            is_causal=use_causal,
            scale=scaling,
            enable_gqa=enable_gqa,
        )
        return output.transpose(1, 2).contiguous(), None

    _neon_transformers_attention.__name__ = f"neon_transformers_{backend}"
    return _neon_transformers_attention


def register_transformers_attention() -> list[str]:
    """
    Register 'neon', 'neon_bf16', 'neon_flash2', and 'neon_sage2' into Transformers'
    `ALL_ATTENTION_FUNCTIONS` so models can load with `attn_implementation="neon"`.
    Note: 'neon_bf16' avoids Transformers 5.x treating names containing 'flash' as external flash-attn hubs.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    registered: list[str] = []
    for name, backend in (
        ("neon", "auto"),
        ("neon_bf16", "flash2"),
        ("neon_flash2", "flash2"),
        ("neon_sage2", "sage2"),
    ):
        ALL_ATTENTION_FUNCTIONS[name] = _make_transformers_attention(backend)
        registered.append(name)
    return registered
