from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

import neon_kernels as nk
from neon_kernels import fx_passes as fx_passes_module
from helpers import assert_close_output


# -----------------------------------------------------------------------------
# Pure-CPU FX Graph-Level Unit Tests (FakeTensor meta["val"], Zero Compilation)
# -----------------------------------------------------------------------------

def _placeholder(graph: torch.fx.Graph, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.fx.Node:
    node = graph.placeholder(name)
    with FakeTensorMode():
        node.meta["val"] = torch.empty(shape, dtype=dtype, device="meta")
    return node


def _call_with_fake_val(
    graph: torch.fx.Graph,
    target,
    args: tuple,
    kwargs: dict | None = None,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: torch.dtype | None = None,
    meta_value=None,
) -> torch.fx.Node:
    node = graph.call_function(target, args, kwargs or {})
    if meta_value is not None:
        node.meta["val"] = meta_value
    elif shape is not None and dtype is not None:
        with FakeTensorMode():
            node.meta["val"] = torch.empty(shape, dtype=dtype, device="meta")
    return node


def test_fx_cse_deduplicates_shared_quantize_int8_across_views():
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (1, 256, 512), torch.bfloat16)
    view_a = _call_with_fake_val(graph, torch.ops.aten.view.default, (x, [256, 512]), shape=(256, 512), dtype=torch.bfloat16)
    view_b = _call_with_fake_val(graph, torch.ops.aten.reshape.default, (x, [256, 512]), shape=(256, 512), dtype=torch.bfloat16)
    with FakeTensorMode():
        quant_meta = (torch.empty((2, 4, 128, 128), dtype=torch.int8, device="meta"), torch.empty((256,), dtype=torch.float32, device="meta"))
    q1 = _call_with_fake_val(graph, torch.ops.neon.quantize_int8.default, (view_a,), meta_value=quant_meta)
    q2 = _call_with_fake_val(graph, torch.ops.neon.quantize_int8.default, (view_b,), meta_value=quant_meta)
    graph.output((q1, q2))

    fx_passes_module._neon_inductor_passes(graph)
    quant_nodes = [n for n in graph.nodes if n.target is torch.ops.neon.quantize_int8.default]
    assert len(quant_nodes) == 1


def test_fx_gemm_residual_gate_fuses_and_guards_alpha():
    # Positive case: x + gate.unsqueeze(1) * neon.gemm(...)
    graph = torch.fx.Graph()
    a = _placeholder(graph, "a", (2, 4, 128, 128), torch.int8)
    b = _placeholder(graph, "b", (2, 4, 128, 128), torch.int8)
    scale_a = _placeholder(graph, "scale_a", (192,), torch.float32)
    scale_b = _placeholder(graph, "scale_b", (256,), torch.float32)
    residual = _placeholder(graph, "residual", (1, 192, 256), torch.bfloat16)
    gate = _placeholder(graph, "gate", (1, 256), torch.bfloat16)

    gemm_out = _call_with_fake_val(
        graph,
        torch.ops.neon.gemm.default,
        (a, b, 192, 256, 512, "int8", "tile128", "flat", "bf16", "row_col", "none", scale_a, 1.0, scale_b),
        shape=(192, 256),
        dtype=torch.bfloat16,
    )
    gemm_3d = _call_with_fake_val(graph, torch.ops.aten.view.default, (gemm_out, [1, 192, 256]), shape=(1, 192, 256), dtype=torch.bfloat16)
    gate_3d = _call_with_fake_val(graph, torch.ops.aten.unsqueeze.default, (gate, 1), shape=(1, 1, 256), dtype=torch.bfloat16)
    scaled = _call_with_fake_val(graph, torch.ops.aten.mul.Tensor, (gate_3d, gemm_3d), shape=(1, 192, 256), dtype=torch.bfloat16)
    added = _call_with_fake_val(graph, torch.ops.aten.add.Tensor, (residual, scaled), shape=(1, 192, 256), dtype=torch.bfloat16)
    graph.output(added)

    assert fx_passes_module._fuse_gemm_residual_gate(graph) is True
    graph.eliminate_dead_code()
    gemm_nodes = [n for n in graph.nodes if n.target is torch.ops.neon.gemm.default]
    assert len(gemm_nodes) == 1
    assert gemm_nodes[0].kwargs.get("residual") is not None and gemm_nodes[0].kwargs.get("gate") is not None

    # Negative case: aten.add with alpha=-1.0 must NOT fuse
    graph_neg = torch.fx.Graph()
    a_n = _placeholder(graph_neg, "a", (2, 4, 128, 128), torch.int8)
    b_n = _placeholder(graph_neg, "b", (2, 4, 128, 128), torch.int8)
    sa_n = _placeholder(graph_neg, "sa", (256,), torch.float32)
    sb_n = _placeholder(graph_neg, "sb", (256,), torch.float32)
    res_n = _placeholder(graph_neg, "res", (256, 256), torch.bfloat16)
    g_n = _call_with_fake_val(
        graph_neg,
        torch.ops.neon.gemm.default,
        (a_n, b_n, 256, 256, 512, "int8", "tile128", "flat", "bf16", "row_col", "none", sa_n, 1.0, sb_n),
        shape=(256, 256),
        dtype=torch.bfloat16,
    )
    sub_n = _call_with_fake_val(
        graph_neg, torch.ops.aten.add.Tensor, (res_n, g_n), {"alpha": -1.0}, shape=(256, 256), dtype=torch.bfloat16
    )
    graph_neg.output(sub_n)
    assert fx_passes_module._fuse_gemm_residual_gate(graph_neg) is False


def test_fx_normalization_adaln_and_gated_quantize_fusion():
    # 1. LayerNorm + (1 + scale) * norm + shift -> fused neon.quantize_int8
    graph_ln = torch.fx.Graph()
    x = _placeholder(graph_ln, "x", (1, 256, 512), torch.bfloat16)
    scale = _placeholder(graph_ln, "scale", (1, 1, 512), torch.bfloat16)
    shift = _placeholder(graph_ln, "shift", (1, 1, 512), torch.bfloat16)
    with FakeTensorMode():
        ln_meta = (
            torch.empty((1, 256, 512), dtype=torch.bfloat16, device="meta"),
            torch.empty((1, 256, 1), dtype=torch.float32, device="meta"),
            torch.empty((1, 256, 1), dtype=torch.float32, device="meta"),
        )
        quant_meta = (torch.empty((2, 4, 128, 128), dtype=torch.int8, device="meta"), torch.empty((256,), dtype=torch.float32, device="meta"))
    ln_call = _call_with_fake_val(
        graph_ln, torch.ops.aten.native_layer_norm.default, (x, [512], None, None, 1e-6), meta_value=ln_meta
    )
    import operator
    ln_out = _call_with_fake_val(graph_ln, operator.getitem, (ln_call, 0), shape=(1, 256, 512), dtype=torch.bfloat16)
    one_plus = _call_with_fake_val(graph_ln, torch.ops.aten.add.Scalar, (scale, 1.0), shape=(1, 1, 512), dtype=torch.bfloat16)
    modulated = _call_with_fake_val(graph_ln, torch.ops.aten.mul.Tensor, (ln_out, one_plus), shape=(1, 256, 512), dtype=torch.bfloat16)
    shifted = _call_with_fake_val(graph_ln, torch.ops.aten.add.Tensor, (modulated, shift), shape=(1, 256, 512), dtype=torch.bfloat16)
    flat = _call_with_fake_val(graph_ln, torch.ops.aten.view.default, (shifted, [256, 512]), shape=(256, 512), dtype=torch.bfloat16)
    quant = _call_with_fake_val(graph_ln, torch.ops.neon.quantize_int8.default, (flat,), meta_value=quant_meta)
    graph_ln.output(quant)

    assert fx_passes_module._fuse_normalization_adaln_quantize_int8(graph_ln) is True
    graph_ln.eliminate_dead_code()
    fused_nodes = [n for n in graph_ln.nodes if n.target is torch.ops.neon.quantize_int8.default]
    assert len(fused_nodes) == 1
    assert fused_nodes[0].kwargs["layernorm"] is True
    assert fused_nodes[0].kwargs["scale"] is not None and fused_nodes[0].kwargs["shift"] is not None

    # 2. SwiGLU (silu(gate) * up) -> neon.gated_quantize_int8
    graph_glu = torch.fx.Graph()
    gate = _placeholder(graph_glu, "gate", (256, 512), torch.bfloat16)
    up = _placeholder(graph_glu, "up", (256, 512), torch.bfloat16)
    silu_gate = _call_with_fake_val(graph_glu, torch.ops.aten.silu.default, (gate,), shape=(256, 512), dtype=torch.bfloat16)
    product = _call_with_fake_val(graph_glu, torch.ops.aten.mul.Tensor, (silu_gate, up), shape=(256, 512), dtype=torch.bfloat16)
    quant_glu = _call_with_fake_val(graph_glu, torch.ops.neon.quantize_int8.default, (product,), meta_value=quant_meta)
    graph_glu.output(quant_glu)

    assert fx_passes_module._fuse_gated_quantize_int8(graph_glu) is True
    gated_nodes = [n for n in graph_glu.nodes if n.target is torch.ops.neon.gated_quantize_int8.default]
    assert len(gated_nodes) == 1


def test_install_inductor_passes_chains_existing_pass(monkeypatch):
    from torch._inductor import config as inductor_config

    events: list[str] = []

    def existing_pass(graph: torch.fx.Graph) -> None:
        events.append("existing")

    saved_installed = fx_passes_module._INDUCTOR_PASSES_INSTALLED
    saved_function = fx_passes_module._INSTALLED_PASS_FUNCTION
    saved_config_pass = getattr(inductor_config, "post_grad_custom_post_pass", None)
    try:
        fx_passes_module._INDUCTOR_PASSES_INSTALLED = False
        fx_passes_module._INSTALLED_PASS_FUNCTION = None
        inductor_config.post_grad_custom_post_pass = existing_pass

        fx_passes_module.install_inductor_passes()
        installed = inductor_config.post_grad_custom_post_pass
        assert installed is not existing_pass

        # Re-installing must be idempotent
        fx_passes_module.install_inductor_passes()
        assert inductor_config.post_grad_custom_post_pass is installed

        empty_graph = torch.fx.Graph()
        empty_graph.output(None)
        installed(empty_graph)
        assert events == ["existing"]
    finally:
        inductor_config.post_grad_custom_post_pass = saved_config_pass
        fx_passes_module._INDUCTOR_PASSES_INSTALLED = saved_installed
        fx_passes_module._INSTALLED_PASS_FUNCTION = saved_function


# -----------------------------------------------------------------------------
# GPU Compiled End-to-End FX Pass Verification
# -----------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.slow
def test_compiled_gemma_rmsnorm_dynamic_residual_gate_and_guards():
    torch.manual_seed(14)
    device = torch.device("cuda", 0)

    # 1. Dynamic shape + GemmaRMSNorm (1 + weight) + Diffusers gate.unsqueeze(1) residual
    class DiffusersResidualBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(256, device=device, dtype=torch.bfloat16) * 0.02)
            self.proj = nk.NeonLinear.from_linear(
                nn.Linear(256, 256, device=device, dtype=torch.bfloat16), mode="int8", hadamard=True
            )

        def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            x_float = x.float()
            normalized = (
                x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + self.weight.float())
            ).to(torch.bfloat16)
            return x + gate.unsqueeze(1) * self.proj(normalized)

    block = DiffusersResidualBlock().eval()
    nk.refresh_neon_caches(block, device)
    compiled_block = torch.compile(block, dynamic=True)
    x_dynamic = torch.randn(1, 192, 256, device=device, dtype=torch.bfloat16)
    gate_dynamic = torch.randn(1, 256, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        assert_close_output(compiled_block(x_dynamic, gate_dynamic), block(x_dynamic, gate_dynamic), minimum_cosine=0.999)

    # 2. Mutation-region safety: in-place prefix overwrite after LayerNorm must NOT be bypassed
    class MutatingNormBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(512, 512, bias=False)

        def forward(self, x: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
            normalized = F.layer_norm(x, [512], eps=1e-6).clone()
            normalized[:, :32] = prefix
            return self.linear(normalized)

    reference_mutating = MutatingNormBlock().to(device=device, dtype=torch.bfloat16).eval()
    patched_mutating = MutatingNormBlock().to(device=device, dtype=torch.bfloat16).eval()
    patched_mutating.load_state_dict(reference_mutating.state_dict())
    nk.patch_model(patched_mutating, linear_mode="int8", hadamard=True)
    compiled_mutating = torch.compile(patched_mutating, fullgraph=True)

    x_m = torch.randn(1, 256, 512, device=device, dtype=torch.bfloat16)
    prefix_tensor = torch.randn(1, 32, 512, device=device, dtype=torch.bfloat16) * 5.0
    with torch.no_grad():
        assert_close_output(
            compiled_mutating(x_m, prefix_tensor),
            reference_mutating(x_m, prefix_tensor),
            minimum_cosine=0.998,
            label="mutation_region_safety",
        )

    # 3. alpha=-1 guard under torch.compile
    class AlphaSubBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(512, 512, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.add(x, self.linear(x), alpha=-1.0)

    reference_alpha = AlphaSubBlock().to(device=device, dtype=torch.bfloat16).eval()
    patched_alpha = AlphaSubBlock().to(device=device, dtype=torch.bfloat16).eval()
    patched_alpha.load_state_dict(reference_alpha.state_dict())
    nk.patch_model(patched_alpha, linear_mode="int8", hadamard=True)
    compiled_alpha = torch.compile(patched_alpha, fullgraph=True)
    with torch.no_grad():
        assert_close_output(compiled_alpha(x_m), reference_alpha(x_m), minimum_cosine=0.998, label="alpha_guard")


@pytest.mark.gpu
@pytest.mark.slow
def test_compiled_convrot_mlp_and_qkv_cse():
    torch.manual_seed(15)
    device = torch.device("cuda", 0)

    class QkvMlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(512, 512, bias=False)
            self.k = nn.Linear(512, 512, bias=False)
            self.v = nn.Linear(512, 512, bias=False)
            self.mlp = nn.Sequential(nn.Linear(512, 1024), nn.GELU(approximate="tanh"), nn.Linear(1024, 512))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.q(z) + self.k(z) + self.v(z) + self.mlp(z)

    reference = QkvMlp().to(device=device, dtype=torch.bfloat16).eval()
    patched = QkvMlp().to(device=device, dtype=torch.bfloat16).eval()
    patched.load_state_dict(reference.state_dict())
    nk.patch_model(patched, linear_mode="int8", hadamard=True)
    assert isinstance(patched.mlp, nk.NeonMLP) and patched.mlp.fc2.mode == "fp8"
    compiled = torch.compile(patched, fullgraph=True)

    for rows in (192, 256):
        z = torch.randn(1, rows, 512, device=device, dtype=torch.bfloat16) * 0.5
        with torch.no_grad():
            assert_close_output(compiled(z), reference(z), minimum_cosine=0.998, label=f"convrot_cse_rows={rows}")
