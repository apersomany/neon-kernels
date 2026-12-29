from __future__ import annotations

from ..isa import Kernel, Register
from ..isa.encode import VCC_LO
from ..isa.primitives import (
    GELU_KAPPA,
    GELU_SCALE,
    LOG2_E,
    fast_gelu_tanh_x2,
    fast_silu_x2,
    hadamard_64_wave_8,
    quantize_i8_x4,
    unpack_bf16x2,
    workgroup_reduce_f32,
    workgroup_reduce_f32_sum_pair,
)


def _emit_row_tile128_i8_setup(
    kernel: Kernel,
    s_row: Register,
    s_hidden: Register,
    s_output_q: Register,
) -> tuple[Register, Register, Register, Register, Register, Register]:
    """Initialize wave/lane IDs, permute masks, and pre-advance 64-bit Tile128 output pointer."""
    s_permute_low = kernel.allocate_sgpr(1)
    s_permute_high = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_permute_low, 0x76543210)
    kernel.s_mov_b32(s_permute_high, 0xFEDCBA98)

    v_wave = kernel.allocate_vgpr(1)
    v_lane = kernel.allocate_vgpr(1)
    v_wave_lds = kernel.allocate_vgpr(1)
    kernel.v_lshrrev_b32(v_wave, 5, kernel.v_tid)
    kernel.v_and_b32(v_lane, 31, kernel.v_tid)
    kernel.v_lshlrev_b32(v_wave_lds, 2, v_wave)

    s_local_row_bytes = kernel.allocate_sgpr(1)
    with kernel.sgprs(4) as s_tile:
        s_tiles_k, s_bm, s_local_row, s_bm_tiles = s_tile[0], s_tile[1], s_tile[2], s_tile[3]
        kernel.s_lshr_b32(s_tiles_k, s_hidden, 7)
        kernel.s_lshr_b32(s_bm, s_row, 7)
        kernel.s_and_b32(s_local_row, s_row, 127)
        kernel.s_mul_i32(s_bm_tiles, s_bm, s_tiles_k)
        kernel.s_lshl_b32(s_local_row_bytes, s_local_row, 7)
        kernel.s_mad_pointer(s_output_q, s_bm_tiles, 1 << 14)

    return s_permute_low, s_permute_high, v_lane, v_wave_lds, s_local_row_bytes, v_wave


def _emit_reduce_and_store_row_scale(
    kernel: Kernel,
    s_row: Register,
    s_output_scale: Register,
    v_maximum_absolute: Register,
    v_inverse_scale_pair: Register,
    v_lane: Register,
    v_wave_lds: Register,
    v_scratch0: Register,
    v_scratch1: Register,
    v_offset: Register,
    s_permute_low: Register,
    s_permute_high: Register,
    *,
    lds_base: int = 0,
) -> None:
    workgroup_reduce_f32(
        kernel,
        v_maximum_absolute,
        v_lane,
        v_wave_lds,
        v_scratch0,
        v_offset,
        "max",
        s_permute_low,
        s_permute_high,
        initial=1e-6,
        lds_base=lds_base,
        trailing_barrier=False,
    )
    kernel.v_max_num_f32(v_maximum_absolute, 1e-6, v_maximum_absolute)
    kernel.v_cmp_eq_u32(0, kernel.v_tid)
    with kernel.exec_mask(VCC_LO):
        kernel.v_mul_f32(v_scratch0, 1.0 / 127.0, v_maximum_absolute)
        kernel.v_mov_b32(v_scratch1, s_row)
        kernel.v_lshlrev_b32(v_scratch1, 2, v_scratch1)
        kernel.global_store_b32(v_scratch1, v_scratch0, s_output_scale)
    kernel.v_rcp_f32(v_scratch0, v_maximum_absolute)
    kernel.v_mul_f32(v_inverse_scale_pair[0], 127.0, v_scratch0)
    kernel.v_mov_b32(v_inverse_scale_pair[1], v_inverse_scale_pair[0])


def _emit_finalize_normalization_statistics(
    kernel: Kernel,
    *,
    use_layernorm: bool,
    v_statistics: Register,
    v_mean: Register | None,
    v_inverse_rms: Register,
    s_inverse_hidden: Register,
    s_epsilon: Register,
    v_lane: Register,
    v_wave_lds: Register,
    v_scratch0: Register,
    v_offset: Register,
    s_permute_low: Register,
    s_permute_high: Register,
) -> None:
    if use_layernorm:
        assert v_mean is not None
        workgroup_reduce_f32_sum_pair(
            kernel, v_statistics, v_lane, v_wave_lds, v_scratch0, v_offset, s_permute_low, s_permute_high, lds_base=0
        )
        kernel.v_mul_f32(v_mean, s_inverse_hidden, v_statistics[0])
        kernel.v_mul_f32(v_statistics[1], s_inverse_hidden, v_statistics[1])
        kernel.v_xor_b32(v_scratch0, 0x80000000, v_mean)
        kernel.v_fma_f32(v_statistics[1], v_scratch0, v_mean, v_statistics[1])
        kernel.v_max_num_f32(v_statistics[1], 0.0, v_statistics[1])
        kernel.v_add_f32(v_statistics[1], s_epsilon, v_statistics[1])
        kernel.v_rsq_f32(v_inverse_rms, v_statistics[1])
    else:
        workgroup_reduce_f32(
            kernel,
            v_statistics,
            v_lane,
            v_wave_lds,
            v_scratch0,
            v_offset,
            "add",
            s_permute_low,
            s_permute_high,
            initial=0,
            lds_base=0,
            trailing_barrier=False,
        )
        kernel.v_fma_f32(v_statistics, v_statistics, s_inverse_hidden, s_epsilon)
        kernel.v_rsq_f32(v_inverse_rms, v_statistics)


def _emit_tile128_i8_chunk_store(
    kernel: Kernel,
    v_values: Register,
    s_valid_mask: Register,
    s_output_q: Register,
    s_local_row_bytes: Register,
    v_column: Register,
    v_inverse_scale_pair: Register,
    v_packed: Register,
    v_offset: Register,
    v_scratch0: Register,
    v_scratch1: Register,
) -> None:
    # s_output_q is pre-advanced by s_bm_tiles << 14 in 64-bit so tile offsets stay 32-bit
    with kernel.exec_mask(s_valid_mask):
        for pair in range(4):
            e0, e1 = pair * 2, pair * 2 + 1
            kernel.dual(
                ("v_dual_mul_f32", v_values[e0], v_inverse_scale_pair[0], v_values[e0]),
                ("v_dual_mul_f32", v_values[e1], v_inverse_scale_pair[1], v_values[e1]),
            )
        quantize_i8_x4(
            kernel, v_packed[0], [v_values[e] for e in range(4)], v_scratch0, clamped=True, scratch1=v_scratch1, in_place=True
        )
        quantize_i8_x4(
            kernel, v_packed[1], [v_values[e] for e in range(4, 8)], v_scratch0, clamped=True, scratch1=v_scratch1, in_place=True
        )
        kernel.v_lshrrev_b32(v_offset, 7, v_column)
        kernel.v_lshlrev_b32(v_offset, 14, v_offset)
        kernel.v_and_b32(v_scratch0, 127, v_column)
        kernel.v_add_u32(v_scratch0, s_local_row_bytes, v_scratch0)
        kernel.v_add_u32(v_offset, v_offset, v_scratch0)
        kernel.global_store_b64(v_offset, v_packed[0:2], s_output_q)


def build_quantize_int8_kernel(
    use_rmsnorm: bool = False,
    use_layernorm: bool = False,
    has_norm_weight: bool = True,
    use_adaln: bool = False,
    use_adaln_shift: bool = True,
    use_hadamard: bool = True,
    chunk_count: int = 1,
) -> Kernel:
    """
    Per-row INT8 quantizer with optional RMSNorm/LayerNorm, adaLN (scale+shift or scale-only),
    and wave-local H_64 rotation, writing directly into LayoutTile128<128>.
    Single-pass mean+variance reduction uses 2 total barriers (vs 6 for two-pass);
    chunk_count in 1..6 keeps up to chunk_count * 2048 elements in VGPRs.
    """
    if not (0 <= chunk_count <= 6):
        raise ValueError(f"chunk_count must be in 0..6, got {chunk_count}")
    if use_rmsnorm and use_layernorm:
        raise ValueError("use_rmsnorm and use_layernorm are mutually exclusive")
    use_normalization = use_rmsnorm or use_layernorm
    load_weight = use_normalization and has_norm_weight
    load_shift = use_adaln and use_adaln_shift

    name = "neon_hadamard64_i8_tile128" if use_hadamard else "neon_quantize_i8_tile128"
    if use_rmsnorm:
        name += "_rms" if load_weight else "_rms_nw"
    elif use_layernorm:
        name += "_ln" if load_weight else "_ln_nw"
    if use_adaln:
        name += "_adaln" if load_shift else "_adaln_scale"
    name += f"_c{chunk_count}"

    arguments: list[tuple[str, str]] = [("x", "ptr")]
    if load_weight:
        arguments.append(("weight", "ptr"))
    if use_adaln:
        arguments.append(("scale", "ptr"))
        if load_shift:
            arguments.append(("shift", "ptr"))
    arguments.extend([("output_q", "ptr"), ("output_scale", "ptr"), ("hidden", "i32"), ("inverse_hidden", "f32")])
    if use_normalization:
        arguments.append(("epsilon", "f32"))

    kernel = Kernel(
        name=name,
        arguments=arguments,
        workgroup_size=256,
        lds_bytes=128,
        maximum_vgprs=128,
    )
    s_x = kernel.load_argument("x")
    s_weight = kernel.load_argument("weight") if load_weight else None
    s_scale = kernel.load_argument("scale") if use_adaln else None
    s_shift = kernel.load_argument("shift") if load_shift else None
    s_output_q = kernel.load_argument("output_q")
    s_output_scale = kernel.load_argument("output_scale")
    s_hidden = kernel.load_argument("hidden")
    s_inverse_hidden = kernel.load_argument("inverse_hidden")
    s_epsilon = kernel.load_argument("epsilon") if use_normalization else None
    kernel.wait_kmcnt(0)

    s_row = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_row, kernel.s_tgid_x)
    s_x_row = kernel.allocate_sgpr(2, align=2)
    kernel.s_mov_b32(s_x_row[0], s_x[0])
    kernel.s_mov_b32(s_x_row[1], s_x[1])
    kernel.s_mad_pointer(s_x_row, s_row, s_hidden, shift=1)

    s_permute_low, s_permute_high, v_lane, v_wave_lds, s_local_row_bytes, _ = _emit_row_tile128_i8_setup(
        kernel, s_row, s_hidden, s_output_q
    )

    v_raw = kernel.allocate_vgpr(4, align=4)
    v_raw_shift = kernel.allocate_vgpr(4, align=4) if load_shift else None
    v_column = kernel.allocate_vgpr(1)
    v_offset = kernel.allocate_vgpr(1)
    v_scratch = kernel.allocate_vgpr(4, align=4)
    v_scratch0, v_scratch1, v_scratch2, v_scratch3 = v_scratch[0], v_scratch[1], v_scratch[2], v_scratch[3]
    v_inverse_rms = kernel.allocate_vgpr(1) if use_normalization else None
    v_mean = kernel.allocate_vgpr(1) if use_layernorm else None
    v_maximum_absolute = kernel.allocate_vgpr(1)
    v_inverse_scale_pair = kernel.allocate_vgpr(2, align=2)

    def emit_apply_transforms(
        v_values: Register,
        s_valid_mask: Register,
        *,
        preloaded_weight: Register | None = None,
        preloaded_scale: Register | None = None,
        preloaded_shift: Register | None = None,
    ) -> None:
        with kernel.exec_mask(s_valid_mask):
            if use_layernorm:
                assert v_mean is not None
                kernel.v_mov_b32(v_scratch0, v_mean)
                kernel.v_mov_b32(v_scratch1, v_mean)
                for pair in range(4):
                    e0, e1 = pair * 2, pair * 2 + 1
                    kernel.dual(
                        ("v_dual_sub_f32", v_values[e0], v_values[e0], v_scratch0),
                        ("v_dual_sub_f32", v_values[e1], v_values[e1], v_scratch1),
                    )
            if load_weight:
                assert v_inverse_rms is not None and s_weight is not None
                if preloaded_weight is None:
                    kernel.v_lshlrev_b32(v_offset, 1, v_column)
                    kernel.global_load_b128(v_raw, v_offset, s_weight)
                    kernel.wait_loadcnt(0)
                    weight_source = v_raw
                else:
                    weight_source = preloaded_weight
                for word in range(4):
                    e0, e1 = word * 2, word * 2 + 1
                    unpack_bf16x2(kernel, v_scratch0, v_scratch1, weight_source[word])
                    kernel.v_mul_f32(v_scratch0, v_inverse_rms, v_scratch0)
                    kernel.v_mul_f32(v_scratch1, v_inverse_rms, v_scratch1)
                    kernel.dual(
                        ("v_dual_mul_f32", v_values[e0], v_scratch0, v_values[e0]),
                        ("v_dual_mul_f32", v_values[e1], v_scratch1, v_values[e1]),
                    )
            elif use_normalization:
                assert v_inverse_rms is not None
                kernel.v_mov_b32(v_scratch0, v_inverse_rms)
                kernel.v_mov_b32(v_scratch1, v_inverse_rms)
                for pair in range(4):
                    e0, e1 = pair * 2, pair * 2 + 1
                    kernel.dual(
                        ("v_dual_mul_f32", v_values[e0], v_scratch0, v_values[e0]),
                        ("v_dual_mul_f32", v_values[e1], v_scratch1, v_values[e1]),
                    )
            if use_adaln:
                assert s_scale is not None
                if preloaded_scale is None:
                    kernel.v_lshlrev_b32(v_offset, 1, v_column)
                    kernel.global_load_b128(v_raw, v_offset, s_scale)
                    if load_shift:
                        assert v_raw_shift is not None and s_shift is not None
                        kernel.global_load_b128(v_raw_shift, v_offset, s_shift)
                    kernel.wait_loadcnt(0)
                    scale_source = v_raw
                    shift_source = v_raw_shift
                else:
                    scale_source = preloaded_scale
                    shift_source = preloaded_shift
                for word in range(4):
                    e0, e1 = word * 2, word * 2 + 1
                    unpack_bf16x2(kernel, v_scratch0, v_scratch1, scale_source[word])
                    kernel.dual(("v_dual_add_f32", v_scratch0, 1.0, v_scratch0), ("v_dual_add_f32", v_scratch1, 1.0, v_scratch1))
                    if load_shift:
                        assert shift_source is not None
                        unpack_bf16x2(kernel, v_scratch2, v_scratch3, shift_source[word])
                        kernel.v_fma_f32(v_values[e0], v_values[e0], v_scratch0, v_scratch2)
                        kernel.v_fma_f32(v_values[e1], v_values[e1], v_scratch1, v_scratch3)
                    else:
                        kernel.dual(
                            ("v_dual_mul_f32", v_values[e0], v_scratch0, v_values[e0]),
                            ("v_dual_mul_f32", v_values[e1], v_scratch1, v_values[e1]),
                        )
            if use_hadamard:
                hadamard_64_wave_8(
                    kernel, [v_values[e] for e in range(8)], v_scratch0, v_scratch1, v_scratch2, v_scratch3
                )

    if chunk_count > 0:
        v_chunks = [kernel.allocate_vgpr(8, align=4) for _ in range(chunk_count)]
        # Reuse v_raw for chunk 0 and v_raw_shift for preloaded shift to avoid extra VGPR pressure
        v_raw_chunks = [v_raw] + [kernel.allocate_vgpr(4, align=4) for _ in range(chunk_count - 1)]
        s_valid = kernel.allocate_sgpr(chunk_count)
        v_base_column = kernel.allocate_vgpr(1)
        kernel.v_lshlrev_b32(v_base_column, 3, kernel.v_tid)

        # For single-chunk hot path (hidden <= 2048), overlap weight/scale/shift loads with x
        preload_auxiliary = chunk_count == 1
        v_preloaded_weight = kernel.allocate_vgpr(4, align=4) if (preload_auxiliary and load_weight) else None
        v_preloaded_scale = kernel.allocate_vgpr(4, align=4) if (preload_auxiliary and use_adaln) else None
        v_preloaded_shift = v_raw_shift if (preload_auxiliary and load_shift) else None

        for index in range(chunk_count):
            kernel.v_mov_b32(v_column, v_base_column) if index == 0 else kernel.v_add_u32(v_column, index * 2048, v_base_column)
            kernel.v_cmp_lt_u32_e64(s_valid[index], v_column, s_hidden)
            for element in range(8):
                kernel.v_mov_b32(v_chunks[index][element], 0)
            with kernel.exec_mask(s_valid[index]):
                kernel.v_lshlrev_b32(v_offset, 1, v_column)
                kernel.global_load_b128(v_raw_chunks[index], v_offset, s_x_row)
                if preload_auxiliary:
                    if v_preloaded_weight is not None and s_weight is not None:
                        kernel.global_load_b128(v_preloaded_weight, v_offset, s_weight)
                    if v_preloaded_scale is not None and s_scale is not None:
                        kernel.global_load_b128(v_preloaded_scale, v_offset, s_scale)
                    if v_preloaded_shift is not None and s_shift is not None:
                        kernel.global_load_b128(v_preloaded_shift, v_offset, s_shift)
        kernel.wait_loadcnt(0)

        for index in range(chunk_count):
            with kernel.exec_mask(s_valid[index]):
                for word in range(4):
                    unpack_bf16x2(kernel, v_chunks[index][word * 2 + 0], v_chunks[index][word * 2 + 1], v_raw_chunks[index][word])
        for register in v_raw_chunks[1:]:
            kernel.free_vgpr(register)

        if use_layernorm:
            assert v_mean is not None and v_inverse_rms is not None and s_epsilon is not None
            with kernel.vgprs(2, align=2) as v_statistics:
                kernel.v_mov_b32(v_statistics[0], 0)
                kernel.v_mov_b32(v_statistics[1], 0)
                for index in range(chunk_count):
                    for element in range(8):
                        kernel.v_add_f32(v_statistics[0], v_statistics[0], v_chunks[index][element])
                        kernel.v_fma_f32(v_statistics[1], v_chunks[index][element], v_chunks[index][element], v_statistics[1])
                _emit_finalize_normalization_statistics(
                    kernel,
                    use_layernorm=True,
                    v_statistics=v_statistics,
                    v_mean=v_mean,
                    v_inverse_rms=v_inverse_rms,
                    s_inverse_hidden=s_inverse_hidden,
                    s_epsilon=s_epsilon,
                    v_lane=v_lane,
                    v_wave_lds=v_wave_lds,
                    v_scratch0=v_scratch0,
                    v_offset=v_offset,
                    s_permute_low=s_permute_low,
                    s_permute_high=s_permute_high,
                )
        elif use_rmsnorm:
            assert v_inverse_rms is not None and s_epsilon is not None
            with kernel.vgprs(1) as v_sum_squared:
                kernel.v_mov_b32(v_sum_squared, 0)
                for index in range(chunk_count):
                    for element in range(8):
                        kernel.v_fma_f32(v_sum_squared, v_chunks[index][element], v_chunks[index][element], v_sum_squared)
                _emit_finalize_normalization_statistics(
                    kernel,
                    use_layernorm=False,
                    v_statistics=v_sum_squared,
                    v_mean=None,
                    v_inverse_rms=v_inverse_rms,
                    s_inverse_hidden=s_inverse_hidden,
                    s_epsilon=s_epsilon,
                    v_lane=v_lane,
                    v_wave_lds=v_wave_lds,
                    v_scratch0=v_scratch0,
                    v_offset=v_offset,
                    s_permute_low=s_permute_low,
                    s_permute_high=s_permute_high,
                )

        kernel.v_mov_b32(v_maximum_absolute, 0)
        for index in range(chunk_count):
            kernel.v_mov_b32(v_column, v_base_column) if index == 0 else kernel.v_add_u32(v_column, index * 2048, v_base_column)
            emit_apply_transforms(
                v_chunks[index],
                s_valid[index],
                preloaded_weight=v_preloaded_weight,
                preloaded_scale=v_preloaded_scale,
                preloaded_shift=v_preloaded_shift,
            )
            for element in range(8):
                kernel.v_max_num_f32(v_maximum_absolute, v_chunks[index][element], v_maximum_absolute, absolute_a=True)

        if v_preloaded_weight is not None:
            kernel.free_vgpr(v_preloaded_weight)
        if v_preloaded_scale is not None:
            kernel.free_vgpr(v_preloaded_scale)

        _emit_reduce_and_store_row_scale(
            kernel,
            s_row,
            s_output_scale,
            v_maximum_absolute,
            v_inverse_scale_pair,
            v_lane,
            v_wave_lds,
            v_scratch0,
            v_scratch1,
            v_offset,
            s_permute_low,
            s_permute_high,
            lds_base=64,
        )

        for index in range(chunk_count):
            kernel.v_mov_b32(v_column, v_base_column) if index == 0 else kernel.v_add_u32(v_column, index * 2048, v_base_column)
            _emit_tile128_i8_chunk_store(
                kernel,
                v_chunks[index],
                s_valid[index],
                s_output_q,
                s_local_row_bytes,
                v_column,
                v_inverse_scale_pair,
                v_raw,
                v_offset,
                v_scratch0,
                v_scratch1,
            )
    else:
        # General two-pass fallback for hidden > 12288
        v_values = kernel.allocate_vgpr(8, align=4)
        s_chunk = kernel.allocate_sgpr(1)

        if use_normalization:
            assert v_inverse_rms is not None and s_epsilon is not None
            with kernel.vgprs(2, align=2) as v_statistics:
                kernel.v_mov_b32(v_statistics[0], 0)
                kernel.v_mov_b32(v_statistics[1], 0)
                with kernel.for_range_u32(s_chunk, s_hidden, 2048, prefix="statistics"):
                    kernel.v_lshlrev_b32(v_column, 3, kernel.v_tid)
                    kernel.v_add_u32(v_column, s_chunk, v_column)
                    with kernel.if_lane_lt_u32(v_column, s_hidden):
                        kernel.v_lshlrev_b32(v_offset, 1, v_column)
                        kernel.global_load_b128(v_raw, v_offset, s_x_row)
                        kernel.wait_loadcnt(0)
                        for word in range(4):
                            unpack_bf16x2(kernel, v_scratch0, v_scratch1, v_raw[word])
                            if use_layernorm:
                                kernel.v_add_f32(v_statistics[0], v_statistics[0], v_scratch0)
                                kernel.v_add_f32(v_statistics[0], v_statistics[0], v_scratch1)
                            kernel.v_fma_f32(v_statistics[1], v_scratch0, v_scratch0, v_statistics[1])
                            kernel.v_fma_f32(v_statistics[1], v_scratch1, v_scratch1, v_statistics[1])
                _emit_finalize_normalization_statistics(
                    kernel,
                    use_layernorm=use_layernorm,
                    v_statistics=v_statistics if use_layernorm else v_statistics[1],
                    v_mean=v_mean,
                    v_inverse_rms=v_inverse_rms,
                    s_inverse_hidden=s_inverse_hidden,
                    s_epsilon=s_epsilon,
                    v_lane=v_lane,
                    v_wave_lds=v_wave_lds,
                    v_scratch0=v_scratch0,
                    v_offset=v_offset,
                    s_permute_low=s_permute_low,
                    s_permute_high=s_permute_high,
                )

        def load_and_transform_chunk() -> Register:
            s_valid_mask = kernel.allocate_sgpr(1)
            kernel.v_lshlrev_b32(v_column, 3, kernel.v_tid)
            kernel.v_add_u32(v_column, s_chunk, v_column)
            kernel.v_cmp_lt_u32_e64(s_valid_mask, v_column, s_hidden)
            for element in range(8):
                kernel.v_mov_b32(v_values[element], 0)
            with kernel.exec_mask(s_valid_mask):
                kernel.v_lshlrev_b32(v_offset, 1, v_column)
                kernel.global_load_b128(v_raw, v_offset, s_x_row)
                kernel.wait_loadcnt(0)
                for word in range(4):
                    unpack_bf16x2(kernel, v_values[word * 2 + 0], v_values[word * 2 + 1], v_raw[word])
            emit_apply_transforms(v_values, s_valid_mask)
            return s_valid_mask

        kernel.v_mov_b32(v_maximum_absolute, 0)
        with kernel.for_range_u32(s_chunk, s_hidden, 2048, prefix="maximum_loop"):
            s_valid_a = load_and_transform_chunk()
            for element in range(8):
                kernel.v_max_num_f32(v_maximum_absolute, v_values[element], v_maximum_absolute, absolute_a=True)
            kernel.free_sgpr(s_valid_a)

        _emit_reduce_and_store_row_scale(
            kernel,
            s_row,
            s_output_scale,
            v_maximum_absolute,
            v_inverse_scale_pair,
            v_lane,
            v_wave_lds,
            v_scratch0,
            v_scratch1,
            v_offset,
            s_permute_low,
            s_permute_high,
            lds_base=64,
        )

        with kernel.for_range_u32(s_chunk, s_hidden, 2048, prefix="pack_loop"):
            s_valid_b = load_and_transform_chunk()
            _emit_tile128_i8_chunk_store(
                kernel,
                v_values,
                s_valid_b,
                s_output_q,
                s_local_row_bytes,
                v_column,
                v_inverse_scale_pair,
                v_raw,
                v_offset,
                v_scratch0,
                v_scratch1,
            )
            kernel.free_sgpr(s_valid_b)

    kernel.wait_storecnt(0)
    return kernel


def build_gated_quantize_int8_kernel(
    activation: str = "silu",
    use_hadamard: bool = True,
    chunk_count: int = 1,
) -> Kernel:
    """
    Fused SwiGLU (silu(gate) * up) or GeGLU (gelu_tanh(gate) * up) -> H_64 -> per-row INT8 LayoutTile128<128>.
    Supports both contiguous (gate, up) and zero-copy strided gate_up.chunk(2, dim=-1) via row_stride_bytes.
    """
    if activation not in ("silu", "gelu"):
        raise ValueError(f"Unsupported gated activation {activation!r}; expected 'silu' or 'gelu'")
    if not (0 <= chunk_count <= 8):
        raise ValueError(f"chunk_count must be in 0..8, got {chunk_count}")
    name = f"neon_{'swiglu' if activation == 'silu' else 'geglu'}_{'h64_' if use_hadamard else ''}i8_tile128_c{chunk_count}"

    kernel = Kernel(
        name=name,
        arguments=[
            ("gate", "ptr"),
            ("up", "ptr"),
            ("output_q", "ptr"),
            ("output_scale", "ptr"),
            ("hidden", "i32"),
            ("row_stride_bytes", "i32"),
        ],
        workgroup_size=256,
        lds_bytes=64,
        maximum_vgprs=128,
    )
    s_gate, s_up, s_output_q, s_output_scale, s_hidden, s_row_stride_bytes = kernel.load_arguments(
        "gate", "up", "output_q", "output_scale", "hidden", "row_stride_bytes"
    )

    s_row = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_row, kernel.s_tgid_x)
    kernel.s_mad_pointer(s_gate, s_row, s_row_stride_bytes)
    kernel.s_mad_pointer(s_up, s_row, s_row_stride_bytes)

    s_permute_low, s_permute_high, v_lane, v_wave_lds, s_local_row_bytes, _ = _emit_row_tile128_i8_setup(
        kernel, s_row, s_hidden, s_output_q
    )

    v_raw_gate = kernel.allocate_vgpr(4, align=4)
    v_raw_up = kernel.allocate_vgpr(4, align=4)
    v_column = kernel.allocate_vgpr(1)
    v_offset = kernel.allocate_vgpr(1)
    v_scratch = kernel.allocate_vgpr(4, align=4)
    v_scratch0, v_scratch1, v_scratch2, v_scratch3 = v_scratch[0], v_scratch[1], v_scratch[2], v_scratch[3]
    v_maximum_absolute = kernel.allocate_vgpr(1)
    v_inverse_scale_pair = kernel.allocate_vgpr(2, align=2)
    s_clamp_low = kernel.allocate_sgpr(1)
    s_activation_scale = kernel.allocate_sgpr(1)
    s_activation_kappa = kernel.allocate_sgpr(1) if activation == "gelu" else None
    v_clamp_high = kernel.allocate_vgpr(1)
    kernel.s_mov_b32(s_clamp_low, -80.0)
    kernel.v_mov_b32(v_clamp_high, 80.0)
    if activation == "gelu":
        assert s_activation_kappa is not None
        kernel.s_mov_b32(s_activation_scale, GELU_SCALE)
        kernel.s_mov_b32(s_activation_kappa, GELU_KAPPA)
    else:
        kernel.s_mov_b32(s_activation_scale, -LOG2_E)

    def emit_compute_chunk(v_values: Register, s_valid_mask: Register) -> None:
        for element in range(8):
            kernel.v_mov_b32(v_values[element], 0)
        with kernel.exec_mask(s_valid_mask):
            kernel.v_lshlrev_b32(v_offset, 1, v_column)
            kernel.global_load_b128(v_raw_gate, v_offset, s_gate)
            kernel.global_load_b128(v_raw_up, v_offset, s_up)
            kernel.wait_loadcnt(0)
            for word in range(4):
                e0, e1 = word * 2, word * 2 + 1
                unpack_bf16x2(kernel, v_values[e0], v_values[e1], v_raw_gate[word])
                if activation == "silu":
                    fast_silu_x2(
                        kernel,
                        v_values[e0],
                        v_values[e1],
                        v_scratch0,
                        v_scratch1,
                        s_scale=s_activation_scale,
                        s_clamp_low=s_clamp_low,
                        v_clamp_high=v_clamp_high,
                    )
                else:
                    fast_gelu_tanh_x2(
                        kernel,
                        v_values[e0],
                        v_values[e1],
                        v_scratch0,
                        v_scratch1,
                        s_kappa=s_activation_kappa,
                        s_scale=s_activation_scale,
                        s_clamp_low=s_clamp_low,
                        v_clamp_high=v_clamp_high,
                    )
                unpack_bf16x2(kernel, v_scratch0, v_scratch1, v_raw_up[word])
                kernel.dual(
                    ("v_dual_mul_f32", v_values[e0], v_values[e0], v_scratch0),
                    ("v_dual_mul_f32", v_values[e1], v_values[e1], v_scratch1),
                )
            if use_hadamard:
                hadamard_64_wave_8(
                    kernel, [v_values[e] for e in range(8)], v_scratch0, v_scratch1, v_scratch2, v_scratch3
                )

    if chunk_count > 0:
        v_chunks = [kernel.allocate_vgpr(8, align=4) for _ in range(chunk_count)]
        s_valid = kernel.allocate_sgpr(chunk_count)
        v_base_column = kernel.allocate_vgpr(1)
        kernel.v_lshlrev_b32(v_base_column, 3, kernel.v_tid)

        kernel.v_mov_b32(v_maximum_absolute, 0)
        for index in range(chunk_count):
            kernel.v_mov_b32(v_column, v_base_column) if index == 0 else kernel.v_add_u32(v_column, index * 2048, v_base_column)
            kernel.v_cmp_lt_u32_e64(s_valid[index], v_column, s_hidden)
            emit_compute_chunk(v_chunks[index], s_valid[index])
            for element in range(8):
                kernel.v_max_num_f32(v_maximum_absolute, v_chunks[index][element], v_maximum_absolute, absolute_a=True)

        _emit_reduce_and_store_row_scale(
            kernel,
            s_row,
            s_output_scale,
            v_maximum_absolute,
            v_inverse_scale_pair,
            v_lane,
            v_wave_lds,
            v_scratch0,
            v_scratch1,
            v_offset,
            s_permute_low,
            s_permute_high,
            lds_base=0,
        )

        for index in range(chunk_count):
            kernel.v_mov_b32(v_column, v_base_column) if index == 0 else kernel.v_add_u32(v_column, index * 2048, v_base_column)
            _emit_tile128_i8_chunk_store(
                kernel,
                v_chunks[index],
                s_valid[index],
                s_output_q,
                s_local_row_bytes,
                v_column,
                v_inverse_scale_pair,
                v_raw_gate,
                v_offset,
                v_scratch0,
                v_scratch1,
            )
    else:
        v_values = kernel.allocate_vgpr(8, align=4)
        s_chunk = kernel.allocate_sgpr(1)
        s_valid_mask = kernel.allocate_sgpr(1)

        kernel.v_mov_b32(v_maximum_absolute, 0)
        with kernel.for_range_u32(s_chunk, s_hidden, 2048, prefix="maximum_loop"):
            kernel.v_lshlrev_b32(v_column, 3, kernel.v_tid)
            kernel.v_add_u32(v_column, s_chunk, v_column)
            kernel.v_cmp_lt_u32_e64(s_valid_mask, v_column, s_hidden)
            emit_compute_chunk(v_values, s_valid_mask)
            for element in range(8):
                kernel.v_max_num_f32(v_maximum_absolute, v_values[element], v_maximum_absolute, absolute_a=True)

        _emit_reduce_and_store_row_scale(
            kernel,
            s_row,
            s_output_scale,
            v_maximum_absolute,
            v_inverse_scale_pair,
            v_lane,
            v_wave_lds,
            v_scratch0,
            v_scratch1,
            v_offset,
            s_permute_low,
            s_permute_high,
            lds_base=0,
        )

        with kernel.for_range_u32(s_chunk, s_hidden, 2048, prefix="pack_loop"):
            kernel.v_lshlrev_b32(v_column, 3, kernel.v_tid)
            kernel.v_add_u32(v_column, s_chunk, v_column)
            kernel.v_cmp_lt_u32_e64(s_valid_mask, v_column, s_hidden)
            emit_compute_chunk(v_values, s_valid_mask)
            _emit_tile128_i8_chunk_store(
                kernel,
                v_values,
                s_valid_mask,
                s_output_q,
                s_local_row_bytes,
                v_column,
                v_inverse_scale_pair,
                v_raw_gate,
                v_offset,
                v_scratch0,
                v_scratch1,
            )

    kernel.wait_storecnt(0)
    return kernel
