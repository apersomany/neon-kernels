from __future__ import annotations

import operator
import threading

import torch

from .torch_ops import _is_valid_frequencies_shape

_INDUCTOR_PASSES_LOCK = threading.Lock()
_INDUCTOR_PASSES_INSTALLED = False
_INSTALLED_PASS_FUNCTION = None

_VIEW_TARGETS = (
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
)
_SHAPE_ONLY_TARGETS = (
    *_VIEW_TARGETS,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.squeeze.default,
)
_ADD_TARGETS = (torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
_MUL_TARGETS = (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
_SCHEMA_NAMES_CACHE: dict[object, tuple[tuple[str, object], ...]] = {}


def _is_call(node: object, *targets: object) -> bool:
    return isinstance(node, torch.fx.Node) and node.op == "call_function" and node.target in targets


def _tensor_value(node: object) -> torch.Tensor | None:
    if isinstance(node, torch.fx.Node):
        value = node.meta.get("val", None)
        if isinstance(value, torch.Tensor):
            return value
    return None


def _equal_extent(left: object, right: object) -> bool:
    try:
        return bool(left == right)
    except Exception:
        return False


def _is_bf16_tensor(node: object, numel: object, last_dimension: int) -> bool:
    value = _tensor_value(node)
    return (
        value is not None
        and value.dtype == torch.bfloat16
        and _equal_extent(value.numel(), numel)
        and _equal_extent(value.shape[-1], last_dimension)
    )


def _is_float_or_bf16_vector(node: object, hidden: int) -> bool:
    value = _tensor_value(node)
    return (
        value is not None
        and value.dtype in (torch.bfloat16, torch.float32)
        and _equal_extent(value.numel(), hidden)
        and _equal_extent(value.shape[-1], hidden)
    )


def _has_unit_alpha(node: torch.fx.Node) -> bool:
    return node.kwargs.get("alpha", 1) == 1


def _all_same_mutation_region(same_mutation_regions, reference: torch.fx.Node, *nodes: object) -> bool:
    return all(
        (not isinstance(node, torch.fx.Node)) or same_mutation_regions(node, reference)
        for node in nodes
    )


def _bind_custom_op_arguments(target: object, args: tuple, kwargs: dict) -> dict[str, object] | None:
    schema_entries = _SCHEMA_NAMES_CACHE.get(target)
    if schema_entries is None:
        schema = getattr(target, "_schema", None)
        if schema is None:
            return None
        schema_entries = tuple((argument.name, argument.default_value) for argument in schema.arguments)
        _SCHEMA_NAMES_CACHE[target] = schema_entries
    bound: dict[str, object] = {}
    for index, (name, default_value) in enumerate(schema_entries):
        if index < len(args):
            bound[name] = args[index]
        elif name in kwargs:
            bound[name] = kwargs[name]
        else:
            bound[name] = default_value
    return bound


def _unwrap_view_node(node: object) -> tuple[object, tuple[tuple[object, ...], ...]]:
    shapes: list[tuple[object, ...]] = []
    current = node
    while _is_call(current, *_VIEW_TARGETS):
        assert isinstance(current, torch.fx.Node)
        shapes.append(tuple(current.args[1]))
        current = current.args[0]
    return current, tuple(shapes)


def _unwrap_shape_only_ops(node: torch.fx.Node) -> torch.fx.Node:
    current = node
    while _is_call(current, *_SHAPE_ONLY_TARGETS) and len(current.args) >= 1 and isinstance(current.args[0], torch.fx.Node):
        current = current.args[0]
    return current


def _unwrap_single_user_views(node: torch.fx.Node) -> torch.fx.Node | None:
    current = node
    while _is_call(current, *_VIEW_TARGETS):
        if len(current.users) != 1 or not isinstance(current.args[0], torch.fx.Node):
            return None
        current = current.args[0]
    return current if isinstance(current, torch.fx.Node) else None


def _unwrap_dtype_cast(node: torch.fx.Node, dtype: torch.dtype) -> torch.fx.Node:
    if _is_call(node, torch.ops.prims.convert_element_type.default):
        if len(node.args) >= 2 and node.args[1] == dtype and isinstance(node.args[0], torch.fx.Node):
            return node.args[0]
    if _is_call(node, torch.ops.aten._to_copy.default):
        if node.kwargs.get("dtype") == dtype and isinstance(node.args[0], torch.fx.Node):
            return node.args[0]
    return node


def _match_binary_constant(
    node: object,
    targets: tuple[object, ...],
    constant: float,
    *,
    tolerance: float = 0.0,
    require_unit_alpha: bool = False,
) -> torch.fx.Node | None:
    if not _is_call(node, *targets):
        return None
    assert isinstance(node, torch.fx.Node)
    if len(node.args) != 2 or (require_unit_alpha and not _has_unit_alpha(node)):
        return None
    a, b = node.args
    for candidate, scalar in ((a, b), (b, a)):
        if isinstance(candidate, torch.fx.Node) and isinstance(scalar, (int, float)):
            if abs(float(scalar) - constant) <= tolerance:
                return candidate
    return None


def _match_add_epsilon(node: object) -> tuple[torch.fx.Node, float] | None:
    if not _is_call(node, *_ADD_TARGETS):
        return None
    assert isinstance(node, torch.fx.Node)
    if len(node.args) != 2 or not _has_unit_alpha(node):
        return None
    a, b = node.args
    if isinstance(a, torch.fx.Node) and isinstance(b, (int, float)):
        return a, float(b)
    if isinstance(b, torch.fx.Node) and isinstance(a, (int, float)):
        return b, float(a)
    return None


def _match_one_plus_scale(node: object, hidden: int) -> torch.fx.Node | None:
    candidate = _match_binary_constant(node, _ADD_TARGETS, 1.0, require_unit_alpha=True)
    return candidate if (candidate is not None and _is_bf16_tensor(candidate, hidden, hidden)) else None


def _reshape_spec_from_shape(shape: tuple[object, ...]) -> list[int] | None:
    concrete: list[int] = []
    dynamic_count = 0
    for extent in shape:
        if isinstance(extent, int):
            concrete.append(int(extent))
        else:
            dynamic_count += 1
            if dynamic_count > 1:
                return None
            concrete.append(-1)
    return concrete


def _insert_reshape(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    shape: tuple[object, ...],
    anchor: torch.fx.Node,
    *,
    after: bool = False,
) -> torch.fx.Node | None:
    value = _tensor_value(node)
    if value is not None and len(value.shape) == len(shape) and all(
        _equal_extent(actual, expected) for actual, expected in zip(value.shape, shape)
    ):
        return node
    reshape_spec = _reshape_spec_from_shape(shape)
    if reshape_spec is None:
        return None
    context = graph.inserting_after(anchor) if after else graph.inserting_before(anchor)
    with context:
        reshaped = graph.call_function(torch.ops.aten.reshape.default, (node, reshape_spec))
        if value is not None:
            reshaped.meta["val"] = value.reshape(reshape_spec)
        return reshaped


def _insert_bf16_cast(graph: torch.fx.Graph, node: torch.fx.Node, anchor: torch.fx.Node) -> torch.fx.Node:
    value = _tensor_value(node)
    if value is not None and value.dtype == torch.bfloat16:
        return node
    with graph.inserting_before(anchor):
        casted = graph.call_function(torch.ops.prims.convert_element_type.default, (node, torch.bfloat16))
        if value is not None:
            casted.meta["val"] = value.to(dtype=torch.bfloat16)
        return casted


def _is_plain_quantize_int8_node(node: torch.fx.Node) -> tuple[torch.fx.Node, object, int, bool] | None:
    target = torch.ops.neon.quantize_int8.default
    if not _is_call(node, target):
        return None
    bound = _bind_custom_op_arguments(target, node.args, node.kwargs)
    if bound is None:
        return None
    x_argument = bound["x"]
    if any(
        (
            bound["weight"] is not None,
            bound["scale"] is not None,
            bound["shift"] is not None,
            bool(bound["layernorm"]),
            bool(bound["rmsnorm"]),
        )
    ):
        return None
    x_value = _tensor_value(x_argument)
    if (
        not isinstance(x_argument, torch.fx.Node)
        or x_value is None
        or x_value.ndim != 2
        or x_value.dtype != torch.bfloat16
        or not isinstance(x_value.shape[1], int)
    ):
        return None
    return x_argument, x_value.shape[0], int(x_value.shape[1]), bool(bound["rotate"])


def _match_normalization_node(node: torch.fx.Node, rows: object, hidden: int):
    """Match native or decomposed LayerNorm / RMSNorm (including GemmaRMSNorm) -> (x_bf16, weight_or_none, is_layernorm, epsilon)."""
    expected_numel = rows * hidden

    # 1. Native undecomposed aten ops
    if _is_call(node, operator.getitem) and len(node.args) == 2 and node.args[1] == 0:
        inner = node.args[0]
        if _is_call(inner, torch.ops.aten.native_layer_norm.default):
            assert isinstance(inner, torch.fx.Node)
            x_node, normalized_shape = inner.args[0], inner.args[1]
            weight_node = inner.args[2] if len(inner.args) > 2 else None
            bias_node = inner.args[3] if len(inner.args) > 3 else None
            epsilon = float(inner.args[4]) if len(inner.args) > 4 else 1e-5
            if (
                bias_node is None
                and list(normalized_shape) == [hidden]
                and _is_bf16_tensor(x_node, expected_numel, hidden)
                and (weight_node is None or _is_bf16_tensor(weight_node, hidden, hidden))
            ):
                return x_node, weight_node, True, epsilon

    if _is_call(node, torch.ops.aten.rms_norm.default):
        x_node, normalized_shape = node.args[0], node.args[1]
        weight_node = node.args[2] if len(node.args) > 2 else None
        if (
            list(normalized_shape) == [hidden]
            and _is_bf16_tensor(x_node, expected_numel, hidden)
            and (weight_node is None or _is_bf16_tensor(weight_node, hidden, hidden))
        ):
            x_value = _tensor_value(x_node)
            assert x_value is not None
            epsilon_argument = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps", None)
            epsilon = float(torch.finfo(x_value.dtype).eps) if epsilon_argument is None else float(epsilon_argument)
            return x_node, weight_node, False, epsilon

    # 2. Optional affine weight multiply around decomposed LayerNorm / RMSNorm / GemmaRMSNorm
    weight_node: torch.fx.Node | None = None
    core = node
    if _is_call(core, torch.ops.aten.mul.Tensor) and len(core.args) == 2:
        a, b = core.args
        for candidate_core, candidate_weight in ((a, b), (b, a)):
            if isinstance(candidate_core, torch.fx.Node) and isinstance(candidate_weight, torch.fx.Node):
                weight_source = _unwrap_dtype_cast(candidate_weight, torch.float32)
                core_value = _tensor_value(candidate_core)
                if core_value is None or not _equal_extent(core_value.numel(), expected_numel):
                    continue
                if _is_bf16_tensor(weight_source, hidden, hidden):
                    weight_node = weight_source
                    core = _unwrap_dtype_cast(candidate_core, torch.bfloat16)
                    break
                if _is_float_or_bf16_vector(candidate_weight, hidden):
                    # Matches GemmaRMSNorm (`(1.0 + weight.float())`) or FP32 affine weight vectors
                    weight_node = candidate_weight
                    core = _unwrap_dtype_cast(candidate_core, torch.bfloat16)
                    break

    if not _is_call(core, torch.ops.aten.mul.Tensor) or len(core.args) != 2:
        return None
    left, right = core.args
    rsqrt_node, other_node = (
        (left, right)
        if _is_call(left, torch.ops.aten.rsqrt.default)
        else ((right, left) if _is_call(right, torch.ops.aten.rsqrt.default) else (None, None))
    )
    if rsqrt_node is None or not isinstance(other_node, torch.fx.Node):
        return None
    epsilon_match = _match_add_epsilon(rsqrt_node.args[0])
    if epsilon_match is None:
        return None
    statistic_node, epsilon = epsilon_match

    # 2a. Decomposed LayerNorm: sub(x_f32, mean) * rsqrt(variance + epsilon)
    if (
        _is_call(other_node, torch.ops.aten.sub.Tensor)
        and len(other_node.args) == 2
        and _has_unit_alpha(other_node)
        and isinstance(other_node.args[0], torch.fx.Node)
        and _is_call(other_node.args[1], operator.getitem)
        and _is_call(statistic_node, operator.getitem)
        and statistic_node.args[1] == 0
    ):
        x_f32, mean_node = other_node.args
        variance_mean = statistic_node.args[0]
        if (
            mean_node.args[0] is variance_mean
            and mean_node.args[1] == 1
            and _is_call(variance_mean, torch.ops.aten.var_mean.correction)
            and variance_mean.args[0] is x_f32
            and variance_mean.args[1] is not None
            and variance_mean.kwargs.get("correction", 1) == 0
            and variance_mean.kwargs.get("keepdim", False) is True
        ):
            x_bf16 = _unwrap_dtype_cast(x_f32, torch.float32)
            x_value = _tensor_value(x_bf16)
            if (
                x_value is not None
                and _is_bf16_tensor(x_bf16, expected_numel, hidden)
                and list(variance_mean.args[1]) in ([x_value.ndim - 1], [-1])
            ):
                return x_bf16, weight_node, True, epsilon

    # 2b. Decomposed RMSNorm: x_f32 * rsqrt(mean(x_f32^2, [last], keepdim=True) + epsilon)
    if _is_call(statistic_node, torch.ops.aten.mean.dim) and len(statistic_node.args) >= 2 and statistic_node.args[1] is not None:
        keepdim = (
            bool(statistic_node.args[2])
            if len(statistic_node.args) > 2
            else bool(statistic_node.kwargs.get("keepdim", False))
        )
        squared_node = statistic_node.args[0]
        x_f32 = other_node
        is_squared = (
            _is_call(squared_node, torch.ops.aten.mul.Tensor)
            and len(squared_node.args) == 2
            and squared_node.args[0] is x_f32
            and squared_node.args[1] is x_f32
        ) or (
            _is_call(squared_node, torch.ops.aten.pow.Tensor_Scalar)
            and len(squared_node.args) == 2
            and squared_node.args[0] is x_f32
            and squared_node.args[1] == 2
        )
        if keepdim and is_squared:
            x_bf16 = _unwrap_dtype_cast(x_f32, torch.float32)
            x_value = _tensor_value(x_bf16)
            if (
                x_value is not None
                and _is_bf16_tensor(x_bf16, expected_numel, hidden)
                and list(statistic_node.args[1]) in ([x_value.ndim - 1], [-1])
            ):
                return x_bf16, weight_node, False, epsilon
    return None


def _match_decomposed_silu(node: torch.fx.Node) -> torch.fx.Node | None:
    if _is_call(node, torch.ops.aten.div.Tensor) and len(node.args) == 2:
        x_f32, denominator = node.args
        exponential = _match_binary_constant(denominator, _ADD_TARGETS, 1.0, require_unit_alpha=True)
        if (
            isinstance(x_f32, torch.fx.Node)
            and _is_call(exponential, torch.ops.aten.exp.default)
            and len(exponential.args) == 1
            and _is_call(exponential.args[0], torch.ops.aten.neg.default)
            and exponential.args[0].args[0] is x_f32
        ):
            return _unwrap_dtype_cast(x_f32, torch.float32)
    if _is_call(node, torch.ops.aten.mul.Tensor) and len(node.args) == 2:
        p, q = node.args
        for x_part, sigmoid_part in ((p, q), (q, p)):
            if (
                isinstance(x_part, torch.fx.Node)
                and _is_call(sigmoid_part, torch.ops.aten.sigmoid.default)
                and len(sigmoid_part.args) >= 1
                and sigmoid_part.args[0] is x_part
            ):
                return _unwrap_dtype_cast(x_part, torch.float32)
    return None


def _is_cube_of(node: object, target_node: torch.fx.Node) -> bool:
    if _is_call(node, torch.ops.aten.pow.Tensor_Scalar) and len(node.args) == 2:
        return node.args[0] is target_node and float(node.args[1]) == 3.0
    if _is_call(node, torch.ops.aten.mul.Tensor) and len(node.args) == 2:
        a, b = node.args
        for single, square in ((a, b), (b, a)):
            if single is target_node:
                if _is_call(square, torch.ops.aten.mul.Tensor) and len(square.args) == 2:
                    if square.args[0] is target_node and square.args[1] is target_node:
                        return True
                if _is_call(square, torch.ops.aten.pow.Tensor_Scalar) and len(square.args) == 2:
                    if square.args[0] is target_node and float(square.args[1]) == 2.0:
                        return True
    return False


def _match_decomposed_gelu_tanh(node: torch.fx.Node) -> torch.fx.Node | None:
    if not _is_call(node, torch.ops.aten.mul.Tensor) or len(node.args) != 2:
        return None
    a, b = node.args
    for half_node, add_one_node in ((a, b), (b, a)):
        x_f32 = _match_binary_constant(half_node, _MUL_TARGETS, 0.5, tolerance=1e-6)
        tanh_node = _match_binary_constant(add_one_node, _ADD_TARGETS, 1.0, require_unit_alpha=True)
        if x_f32 is None or not _is_call(tanh_node, torch.ops.aten.tanh.default):
            continue
        assert tanh_node is not None
        inner_add = _match_binary_constant(tanh_node.args[0], _MUL_TARGETS, 0.7978845608, tolerance=1e-4)
        if not (_is_call(inner_add, torch.ops.aten.add.Tensor) and len(inner_add.args) == 2 and _has_unit_alpha(inner_add)):
            continue
        assert inner_add is not None
        inner_a, inner_b = inner_add.args
        cubic_term = inner_b if inner_a is x_f32 else (inner_a if inner_b is x_f32 else None)
        cube_candidate = _match_binary_constant(cubic_term, _MUL_TARGETS, 0.044715, tolerance=1e-4)
        if _is_cube_of(cube_candidate, x_f32):
            return _unwrap_dtype_cast(x_f32, torch.float32)
    return None


def _match_gated_activation(node: torch.fx.Node, rows: object, hidden: int) -> tuple[torch.fx.Node, torch.fx.Node, str] | None:
    """Match silu(gate) * up or gelu_tanh(gate) * up -> (gate, up, 'silu'|'gelu')."""
    if not _is_call(node, torch.ops.aten.mul.Tensor) or len(node.args) != 2:
        return None
    expected_numel = rows * hidden
    a, b = node.args
    for activated, up_node in ((a, b), (b, a)):
        if not (isinstance(activated, torch.fx.Node) and isinstance(up_node, torch.fx.Node)):
            continue
        if not _is_bf16_tensor(up_node, expected_numel, hidden):
            continue
        inner = _unwrap_dtype_cast(activated, torch.bfloat16)
        gate_node: torch.fx.Node | None = None
        activation_name: str | None = None
        if _is_call(inner, torch.ops.aten.silu.default) and len(inner.args) >= 1 and isinstance(inner.args[0], torch.fx.Node):
            gate_node, activation_name = _unwrap_dtype_cast(inner.args[0], torch.float32), "silu"
        elif (
            _is_call(inner, torch.ops.aten.gelu.default)
            and len(inner.args) >= 1
            and inner.kwargs.get("approximate", "none") == "tanh"
            and isinstance(inner.args[0], torch.fx.Node)
        ):
            gate_node, activation_name = _unwrap_dtype_cast(inner.args[0], torch.float32), "gelu"
        elif (silu_source := _match_decomposed_silu(inner)) is not None:
            gate_node, activation_name = silu_source, "silu"
        elif (gelu_source := _match_decomposed_gelu_tanh(inner)) is not None:
            gate_node, activation_name = gelu_source, "gelu"

        if gate_node is not None and activation_name is not None and _is_bf16_tensor(gate_node, expected_numel, hidden):
            return gate_node, up_node, activation_name
    return None


def _fuse_gated_quantize_int8(graph: torch.fx.Graph) -> bool:
    from torch._inductor.pattern_matcher import compute_mutation_region_ids, same_mutation_regions

    fused_target = torch.ops.neon.gated_quantize_int8.default
    compute_mutation_region_ids(graph)
    changed = False
    for node in list(graph.nodes):
        parsed = _is_plain_quantize_int8_node(node)
        if parsed is None:
            continue
        x_argument, rows, hidden, rotate = parsed
        current = _unwrap_single_user_views(x_argument)
        if current is None or len(current.users) != 1 or not same_mutation_regions(current, node):
            continue
        matched = _match_gated_activation(current, rows, hidden)
        if matched is None:
            continue
        gate_node, up_node, activation_name = matched
        if not _all_same_mutation_region(same_mutation_regions, node, gate_node, up_node):
            continue
        gate_2d = _insert_reshape(graph, gate_node, (rows, hidden), node)
        up_2d = _insert_reshape(graph, up_node, (rows, hidden), node)
        if gate_2d is None or up_2d is None:
            continue
        with graph.inserting_before(node):
            fused = graph.call_function(fused_target, (gate_2d, up_2d, activation_name, rotate))
            if "val" in node.meta:
                fused.meta["val"] = node.meta["val"]
        node.replace_all_uses_with(fused)
        changed = True
    return changed


def _match_adaln_modulation(
    current: torch.fx.Node,
    hidden: int,
) -> tuple[torch.fx.Node | None, torch.fx.Node | None, torch.fx.Node]:
    """Match (1+scale)*norm+shift, addcmul(shift, norm, 1+scale), or (1+scale)*norm."""
    def extract_scale_pair(p: object, q: object) -> tuple[torch.fx.Node, torch.fx.Node] | None:
        scale_p = _match_one_plus_scale(p, hidden)
        if scale_p is not None and isinstance(q, torch.fx.Node):
            return scale_p, q
        scale_q = _match_one_plus_scale(q, hidden)
        if scale_q is not None and isinstance(p, torch.fx.Node):
            return scale_q, p
        return None

    if _is_call(current, torch.ops.aten.add.Tensor) and len(current.args) == 2 and _has_unit_alpha(current):
        a, b = current.args
        for multiply_candidate, shift_candidate in ((a, b), (b, a)):
            if (
                _is_call(multiply_candidate, torch.ops.aten.mul.Tensor)
                and len(multiply_candidate.args) == 2
                and len(multiply_candidate.users) == 1
                and isinstance(shift_candidate, torch.fx.Node)
                and _is_bf16_tensor(shift_candidate, hidden, hidden)
            ):
                pair = extract_scale_pair(*multiply_candidate.args)
                if pair is not None:
                    return pair[0], shift_candidate, pair[1]
    elif _is_call(current, torch.ops.aten.addcmul.default) and len(current.args) == 3 and current.kwargs.get("value", 1) == 1:
        shift_candidate, p, q = current.args
        if isinstance(shift_candidate, torch.fx.Node) and _is_bf16_tensor(shift_candidate, hidden, hidden):
            pair = extract_scale_pair(p, q)
            if pair is not None:
                return pair[0], shift_candidate, pair[1]
    elif _is_call(current, torch.ops.aten.mul.Tensor) and len(current.args) == 2:
        pair = extract_scale_pair(*current.args)
        if pair is not None:
            return pair[0], None, pair[1]
    return None, None, current


def _fuse_normalization_adaln_quantize_int8(graph: torch.fx.Graph) -> bool:
    from torch._inductor.pattern_matcher import compute_mutation_region_ids, same_mutation_regions

    target = torch.ops.neon.quantize_int8.default
    comfy_kitchen = getattr(torch.ops, "comfy_kitchen", None)
    comfy_kitchen_adaln = (
        getattr(getattr(comfy_kitchen, "adaln", None), "default", None) if comfy_kitchen is not None else None
    )
    comfy_kitchen_rms_adaln = (
        getattr(getattr(comfy_kitchen, "rms_adaln", None), "default", None) if comfy_kitchen is not None else None
    )

    compute_mutation_region_ids(graph)
    changed = False
    for node in list(graph.nodes):
        parsed = _is_plain_quantize_int8_node(node)
        if parsed is None:
            continue
        x_argument, rows, hidden, rotate = parsed
        current = _unwrap_single_user_views(x_argument)
        if current is None or len(current.users) != 1 or not same_mutation_regions(current, node):
            continue

        x_source: torch.fx.Node | None = None
        weight_node: torch.fx.Node | None = None
        scale_node: torch.fx.Node | None = None
        shift_node: torch.fx.Node | None = None
        is_layernorm = False
        epsilon = 1e-6

        if (
            current.target in (comfy_kitchen_adaln, comfy_kitchen_rms_adaln)
            and current.target is not None
            and len(current.args) >= 3
        ):
            candidate_x, candidate_scale, candidate_shift = current.args[:3]
            epsilon_argument = current.args[3] if len(current.args) > 3 else current.kwargs.get("eps", 1e-6)
            if (
                isinstance(candidate_x, torch.fx.Node)
                and isinstance(candidate_scale, torch.fx.Node)
                and isinstance(candidate_shift, torch.fx.Node)
                and _is_bf16_tensor(candidate_x, rows * hidden, hidden)
                and _is_bf16_tensor(candidate_scale, hidden, hidden)
                and _is_bf16_tensor(candidate_shift, hidden, hidden)
            ):
                x_source, scale_node, shift_node = candidate_x, candidate_scale, candidate_shift
                is_layernorm = current.target == comfy_kitchen_adaln
                epsilon = float(1e-6 if epsilon_argument is None else epsilon_argument)
        else:
            scale_node, shift_node, normalization_candidate = _match_adaln_modulation(current, hidden)
            if normalization_candidate is not current and len(normalization_candidate.users) != 1:
                continue
            matched = _match_normalization_node(_unwrap_dtype_cast(normalization_candidate, torch.bfloat16), rows, hidden)
            if matched is None:
                continue
            x_source, weight_node, is_layernorm, epsilon = matched

        if x_source is None or not _all_same_mutation_region(
            same_mutation_regions, node, x_source, weight_node, scale_node, shift_node
        ):
            continue

        x_2d = _insert_reshape(graph, x_source, (rows, hidden), node)
        if x_2d is None:
            continue
        weight_1d = _insert_reshape(graph, weight_node, (hidden,), node) if weight_node is not None else None
        if weight_1d is not None:
            weight_1d = _insert_bf16_cast(graph, weight_1d, node)
        scale_1d = _insert_reshape(graph, scale_node, (hidden,), node) if scale_node is not None else None
        shift_1d = _insert_reshape(graph, shift_node, (hidden,), node) if shift_node is not None else None

        with graph.inserting_before(node):
            fused = graph.call_function(
                target,
                (x_2d,),
                {
                    "weight": weight_1d,
                    "scale": scale_1d,
                    "shift": shift_1d,
                    "rotate": rotate,
                    "layernorm": is_layernorm,
                    "epsilon": epsilon,
                    "rmsnorm": not is_layernorm,
                },
            )
            if "val" in node.meta:
                fused.meta["val"] = node.meta["val"]
        node.replace_all_uses_with(fused)
        changed = True
    return changed


def _fuse_gemm_residual_gate(graph: torch.fx.Graph) -> bool:
    from torch._inductor.pattern_matcher import compute_mutation_region_ids, same_mutation_regions

    target = torch.ops.neon.gemm.default
    gemm_nodes = [node for node in graph.nodes if _is_call(node, target)]
    if not gemm_nodes:
        return False

    compute_mutation_region_ids(graph)
    node_order = {node: index for index, node in enumerate(graph.nodes)}
    changed = False

    for gemm_node in gemm_nodes:
        bound = _bind_custom_op_arguments(target, gemm_node.args, gemm_node.kwargs)
        if bound is None:
            continue
        m_value = bound["m"]
        n_value = bound["n"]
        if not isinstance(n_value, int) or n_value % 2 != 0:
            continue
        if (
            bound["output_layout"] != "flat"
            or bound["output_dtype"] != "bf16"
            or bound["residual"] is not None
        ):
            continue

        gemm_output_value = _tensor_value(gemm_node)
        if gemm_output_value is None:
            continue
        rows_extent = gemm_output_value.shape[0]
        expected_numel = rows_extent * n_value

        tail = gemm_node
        while len(tail.users) == 1 and _is_call(next(iter(tail.users)), *_VIEW_TARGETS):
            tail = next(iter(tail.users))
        if len(tail.users) != 1:
            continue
        user = next(iter(tail.users))

        residual_node: torch.fx.Node | None = None
        gate_node: torch.fx.Node | None = None
        target_user: torch.fx.Node | None = None

        if _is_call(user, torch.ops.aten.addcmul.default) and len(user.args) == 3 and user.kwargs.get("value", 1) == 1:
            residual_candidate, term1, term2 = user.args
            other = term2 if term1 is tail else (term1 if term2 is tail else None)
            if isinstance(residual_candidate, torch.fx.Node) and isinstance(other, torch.fx.Node):
                residual_node, gate_node, target_user = residual_candidate, other, user
        elif _is_call(user, torch.ops.aten.mul.Tensor) and len(user.args) == 2 and len(user.users) == 1:
            p, q = user.args
            gate_candidate = q if p is tail else (p if q is tail else None)
            add_user = next(iter(user.users))
            if _is_call(add_user, torch.ops.aten.add.Tensor) and len(add_user.args) == 2 and _has_unit_alpha(add_user):
                a, b = add_user.args
                residual_candidate = b if a is user else (a if b is user else None)
                if isinstance(gate_candidate, torch.fx.Node) and isinstance(residual_candidate, torch.fx.Node):
                    residual_node, gate_node, target_user = residual_candidate, gate_candidate, add_user
        elif _is_call(user, torch.ops.aten.add.Tensor) and len(user.args) == 2 and _has_unit_alpha(user):
            a, b = user.args
            residual_candidate = b if a is tail else (a if b is tail else None)
            if isinstance(residual_candidate, torch.fx.Node):
                residual_node, gate_node, target_user = residual_candidate, None, user

        if residual_node is None or target_user is None or not same_mutation_regions(gemm_node, target_user):
            continue

        # Strip zero-cost unsqueeze/view wrappers (e.g. Diffusers `gate.unsqueeze(1)`) before checking dominance
        residual_source = _unwrap_shape_only_ops(residual_node)
        if node_order.get(residual_source, 1 << 30) >= node_order[gemm_node]:
            continue
        residual_value = _tensor_value(residual_source)
        if residual_value is None or residual_value.dtype != torch.bfloat16 or not _equal_extent(residual_value.numel(), expected_numel):
            continue

        gate_source: torch.fx.Node | None = None
        if gate_node is not None:
            gate_source = _unwrap_shape_only_ops(gate_node)
            if node_order.get(gate_source, 1 << 30) >= node_order[gemm_node] or not _is_bf16_tensor(gate_source, n_value, n_value):
                continue

        target_value = _tensor_value(target_user)
        if target_value is None or target_value.dtype != torch.bfloat16 or not _equal_extent(target_value.numel(), expected_numel):
            continue
        target_shape = tuple(target_value.shape)
        if _reshape_spec_from_shape(target_shape) is None:
            continue

        residual_2d = _insert_reshape(graph, residual_source, (rows_extent, n_value), gemm_node)
        if residual_2d is None:
            continue
        gate_1d = _insert_reshape(graph, gate_source, (n_value,), gemm_node) if gate_source is not None else None

        bound["residual"] = residual_2d
        bound["gate"] = gate_1d
        positional = tuple(
            bound[name]
            for name in (
                "a",
                "b_tiled",
                "m",
                "n",
                "k",
                "dtype",
                "a_layout",
                "output_layout",
                "output_dtype",
                "scale_mode",
                "activation",
            )
        )
        keyword_arguments = {
            name: bound[name]
            for name in ("scale_a", "scale_a_scalar", "scale_b", "inverse_scale_out", "bias", "residual", "gate")
        }
        with graph.inserting_before(gemm_node):
            fused_gemm = graph.call_function(target, positional, keyword_arguments)
            if "val" in gemm_node.meta:
                fused_gemm.meta["val"] = gemm_node.meta["val"]
        output_node = _insert_reshape(graph, fused_gemm, target_shape, fused_gemm, after=True)
        assert output_node is not None
        gemm_position = node_order[gemm_node]
        node_order[fused_gemm] = gemm_position
        node_order[output_node] = gemm_position
        target_user.replace_all_uses_with(output_node)
        changed = True
    return changed


def _unwrap_canceling_permutes(node: object, *, require_single_user: bool = False) -> torch.fx.Node | None:
    current = node
    while (
        _is_call(current, torch.ops.aten.permute.default)
        and len(current.args) == 2
        and list(current.args[1]) == [0, 2, 1, 3]
        and _is_call(current.args[0], torch.ops.aten.permute.default)
        and len(current.args[0].args) == 2
        and list(current.args[0].args[1]) == [0, 2, 1, 3]
    ):
        assert isinstance(current, torch.fx.Node)
        if require_single_user and (len(current.users) != 1 or len(current.args[0].users) != 1):
            return None
        current = current.args[0].args[0]
    return current if isinstance(current, torch.fx.Node) else None


def _fuse_qknorm_rope_sage_attention(graph: torch.fx.Graph) -> bool:
    from torch._inductor.pattern_matcher import compute_mutation_region_ids, same_mutation_regions

    comfy_kitchen = getattr(torch.ops, "comfy_kitchen", None)
    if comfy_kitchen is None:
        return False
    comfy_kitchen_rope_split = getattr(getattr(comfy_kitchen, "rms_rope_split_half", None), "default", None)
    comfy_kitchen_rope_interleaved = getattr(getattr(comfy_kitchen, "rms_rope", None), "default", None)
    if comfy_kitchen_rope_split is None and comfy_kitchen_rope_interleaved is None:
        return False

    sage_target = torch.ops.neon.sage_attention_4d_bshd.default
    fused_target = torch.ops.neon.sage_attention_4d_bshd_qknorm_rope.default
    compute_mutation_region_ids(graph)
    changed = False

    for node in list(graph.nodes):
        if not _is_call(node, sage_target):
            continue
        bound = _bind_custom_op_arguments(sage_target, node.args, node.kwargs)
        if bound is None:
            continue
        q_in, k_in, v_in = bound["q"], bound["k"], bound["v"]
        is_causal = bool(bound["is_causal"])
        scale_argument = bound["scale"]
        scale = None if scale_argument is None else float(scale_argument)

        q_source = _unwrap_canceling_permutes(q_in, require_single_user=True)
        k_source = _unwrap_canceling_permutes(k_in, require_single_user=True)
        v_source = _unwrap_canceling_permutes(v_in)
        if not (
            _is_call(q_source, operator.getitem)
            and _is_call(k_source, operator.getitem)
            and v_source is not None
            and q_source.args[1] == 0
            and k_source.args[1] == 1
            and q_source.args[0] is k_source.args[0]
            and len(q_source.users) == 1
            and len(k_source.users) == 1
        ):
            continue

        rope_node = q_source.args[0]
        if not isinstance(rope_node, torch.fx.Node) or rope_node.op != "call_function" or len(rope_node.users) != 2 or len(rope_node.args) < 4:
            continue
        if rope_node.target == comfy_kitchen_rope_split and comfy_kitchen_rope_split is not None:
            split_half = True
            rotary_dimension = rope_node.args[6] if len(rope_node.args) > 6 else rope_node.kwargs.get("rot_dim", 0)
            if rotary_dimension != 0:
                continue
        elif rope_node.target == comfy_kitchen_rope_interleaved and comfy_kitchen_rope_interleaved is not None:
            split_half = False
        else:
            continue

        q_raw, k_raw, frequencies_cis, q_scale = rope_node.args[:4]
        k_scale = rope_node.args[4] if len(rope_node.args) > 4 else rope_node.kwargs.get("k_scale", None)
        k_scale = q_scale if k_scale is None else k_scale
        epsilon = float(rope_node.args[5]) if len(rope_node.args) > 5 else float(rope_node.kwargs.get("epsilon", 1e-6))

        if not all(isinstance(item, torch.fx.Node) for item in (q_raw, k_raw, frequencies_cis, q_scale, k_scale)):
            continue
        if not _all_same_mutation_region(
            same_mutation_regions, node, rope_node, q_raw, k_raw, v_source, frequencies_cis, q_scale, k_scale
        ):
            continue

        q_value, k_value = _tensor_value(q_raw), _tensor_value(k_raw)
        frequencies_value = _tensor_value(frequencies_cis)
        q_scale_value, k_scale_value = _tensor_value(q_scale), _tensor_value(k_scale)
        if (
            q_value is None
            or k_value is None
            or frequencies_value is None
            or q_scale_value is None
            or k_scale_value is None
            or q_value.ndim != 4
            or k_value.ndim != 4
            or q_value.dtype != torch.bfloat16
            or k_value.dtype != torch.bfloat16
            or not all(isinstance(q_value.shape[axis], int) for axis in (0, 1, 3))
            or q_value.shape[0] != k_value.shape[0]
            or q_value.shape[1] != k_value.shape[1]
            or q_value.shape[3] != k_value.shape[3]
            or q_value.shape[3] not in (64, 128)
            or q_scale_value.dtype != torch.bfloat16
            or k_scale_value.dtype != torch.bfloat16
            or tuple(q_scale_value.shape) != (int(q_value.shape[3]),)
            or tuple(k_scale_value.shape) != (int(q_value.shape[3]),)
            or not _is_valid_frequencies_shape(
                tuple(int(dimension) if isinstance(dimension, int) else -1 for dimension in frequencies_value.shape),
                int(q_value.shape[0]),
                int(q_value.shape[1]),
                int(q_value.shape[3]),
            )
        ):
            continue

        with graph.inserting_before(node):
            fused = graph.call_function(
                fused_target,
                (q_raw, k_raw, v_source, frequencies_cis, q_scale, k_scale, epsilon, split_half, is_causal, scale),
            )
            if "val" in node.meta:
                fused.meta["val"] = node.meta["val"]
        node.replace_all_uses_with(fused)
        changed = True
    return changed


def _neon_inductor_passes(graph: torch.fx.Graph) -> None:
    targets = (
        torch.ops.neon.quantize_int8.default,
        torch.ops.neon.tile128_pack.default,
    )
    changed = False
    neon_nodes = [node for node in graph.nodes if _is_call(node, *targets)]
    if len(neon_nodes) >= 2:
        from torch._inductor.pattern_matcher import compute_mutation_region_ids, same_mutation_regions

        compute_mutation_region_ids(graph)
        seen: dict[tuple[object, ...], torch.fx.Node] = {}
        for node in neon_nodes:
            key_arguments = tuple(
                _unwrap_view_node(argument) if index == 0 else argument for index, argument in enumerate(node.args)
            )
            key = (node.target, key_arguments, tuple(sorted(node.kwargs.items())))
            previous = seen.get(key)
            if previous is not None and same_mutation_regions(node, previous):
                node.replace_all_uses_with(previous)
                changed = True
            else:
                seen[key] = node
        if changed:
            graph.eliminate_dead_code()

    for fusion_pass in (
        _fuse_gemm_residual_gate,
        _fuse_normalization_adaln_quantize_int8,
        _fuse_gated_quantize_int8,
        _fuse_qknorm_rope_sage_attention,
    ):
        if fusion_pass(graph):
            graph.eliminate_dead_code()
            changed = True
    if changed:
        graph.lint()


def install_inductor_passes() -> None:
    global _INDUCTOR_PASSES_INSTALLED, _INSTALLED_PASS_FUNCTION
    try:
        from torch._inductor import config as inductor_config
    except ImportError:
        return
    with _INDUCTOR_PASSES_LOCK:
        existing = getattr(inductor_config, "post_grad_custom_post_pass", None)
        if _INDUCTOR_PASSES_INSTALLED and existing is _INSTALLED_PASS_FUNCTION:
            return
        if existing is None or existing is _neon_inductor_passes:
            installed = _neon_inductor_passes
        else:
            def chained_pass(graph: torch.fx.Graph) -> None:
                existing(graph)
                _neon_inductor_passes(graph)

            installed = chained_pass
        inductor_config.post_grad_custom_post_pass = installed
        _INSTALLED_PASS_FUNCTION = installed
        _INDUCTOR_PASSES_INSTALLED = True
