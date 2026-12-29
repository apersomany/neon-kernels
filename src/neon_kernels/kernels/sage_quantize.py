from __future__ import annotations

from typing import Sequence

from ..isa import Kernel, Register
from ..isa.encode import VCC_LO
from ..isa.primitives import (
    pack_fp8_e4m3_x4,
    quantize_i8_x4,
    unpack_bf16x2,
    wave_reduce_f32,
    workgroup_reduce_f32,
)


def _emit_bshd_or_bhsd_input_pointer(
    kernel: Kernel,
    s_input: Register,
    s_length: Register,
    s_head: Register,
    s_heads: Register | None,
    head_dimension: int,
    in_bshd: bool,
    s_frequencies: Register | None = None,
    s_frequencies_batch_stride: Register | None = None,
) -> tuple[Register, Register | None]:
    row_shift_bf16 = 7 if head_dimension == 64 else 8
    s_bh = kernel.allocate_sgpr(1) if in_bshd else s_head
    s_in_row_bytes = kernel.allocate_sgpr(1) if in_bshd else None
    if in_bshd:
        assert s_heads is not None and s_in_row_bytes is not None
        kernel.s_mul_i32(s_bh, kernel.s_tgid_z, s_heads)
        kernel.s_add_u32(s_bh, s_bh, s_head)
        kernel.s_lshl_b32(s_in_row_bytes, s_heads, row_shift_bf16)
        with kernel.sgprs(1) as s_batch_rows:
            kernel.s_mul_i32(s_batch_rows, kernel.s_tgid_z, s_length)
            kernel.s_mad_pointer(s_input, s_batch_rows, s_in_row_bytes)
        kernel.s_mad_pointer(s_input, s_head, head_dimension * 2)
        if s_frequencies is not None and s_frequencies_batch_stride is not None:
            kernel.s_mad_pointer(s_frequencies, kernel.s_tgid_z, s_frequencies_batch_stride)
    else:
        kernel.s_mad_pointer(s_input, s_bh, s_length, shift=row_shift_bf16)
    return s_bh, s_in_row_bytes


def _emit_load_bf16_lane_head(
    kernel: Kernel,
    v_raw: Register,
    v_address: Register,
    s_pointer: Register,
    head_dimension: int,
    split_half: bool,
) -> None:
    half_dimension = head_dimension // 2
    if split_half:
        if head_dimension == 128:
            kernel.global_load_b32(v_raw[0], v_address, s_pointer, offset=0)
            kernel.global_load_b32(v_raw[1], v_address, s_pointer, offset=half_dimension * 2)
        else:
            kernel.global_load_u16(v_raw[0], v_address, s_pointer, offset=0)
            kernel.global_load_u16(v_raw[1], v_address, s_pointer, offset=half_dimension * 2)
    else:
        if head_dimension == 128:
            kernel.global_load_b64(v_raw, v_address, s_pointer, offset=0)
        else:
            kernel.global_load_b32(v_raw[0], v_address, s_pointer, offset=0)


def _emit_unpack_bf16_lane_head(
    kernel: Kernel,
    values: Sequence[Register],
    v_raw: Register,
    head_dimension: int,
    split_half: bool,
) -> None:
    if split_half:
        if head_dimension == 128:
            unpack_bf16x2(kernel, values[0], values[1], v_raw[0])
            unpack_bf16x2(kernel, values[2], values[3], v_raw[1])
        else:
            kernel.v_lshlrev_b32(values[0], 16, v_raw[0])
            kernel.v_lshlrev_b32(values[1], 16, v_raw[1])
    else:
        for word in range(len(values) // 2):
            unpack_bf16x2(kernel, values[word * 2 + 0], values[word * 2 + 1], v_raw[word])


def _emit_rope_2x2(
    kernel: Kernel,
    x0: Register,
    x1: Register,
    frequencies: Register,
    scratch0: Register,
    scratch1: Register,
) -> None:
    """In-place 2x2 RoPE matrix [[c00, c01], [c10, c11]] on (x0, x1)."""
    kernel.v_mul_f32(scratch0, frequencies[0], x0)
    kernel.v_fma_f32(scratch0, frequencies[1], x1, scratch0)
    kernel.v_mul_f32(scratch1, frequencies[2], x0)
    kernel.v_fma_f32(scratch1, frequencies[3], x1, scratch1)
    kernel.v_mov_b32(x0, scratch0)
    kernel.v_mov_b32(x1, scratch1)


def _emit_rmsnorm_and_rope_lanes(
    kernel: Kernel,
    values: Sequence[Register],
    v_weight: Register,
    v_frequencies0: Register,
    v_frequencies1: Register | None,
    s_epsilon: Register,
    s_permute_low: Register,
    s_permute_high: Register,
    v_scratch0: Register,
    v_scratch1: Register,
    head_dimension: int,
    split_half: bool,
) -> None:
    elements_per_lane = len(values)
    inverse_head_dimension = 1.0 / head_dimension
    kernel.v_mul_f32(v_scratch0, values[0], values[0])
    for element in range(1, elements_per_lane):
        kernel.v_fma_f32(v_scratch0, values[element], values[element], v_scratch0)
    wave_reduce_f32(kernel, v_scratch0, v_scratch1, "add", s_permute_low, s_permute_high, width=32)
    kernel.v_fma_f32(v_scratch0, inverse_head_dimension, v_scratch0, s_epsilon)
    kernel.v_rsq_f32(v_scratch0, v_scratch0)
    for element in range(elements_per_lane):
        kernel.v_mul_f32(values[element], values[element], v_scratch0)
        kernel.v_mul_f32(values[element], values[element], v_weight[element])

    if split_half:
        if head_dimension == 128:
            assert v_frequencies1 is not None
            _emit_rope_2x2(kernel, values[0], values[2], v_frequencies0, v_scratch0, v_scratch1)
            _emit_rope_2x2(kernel, values[1], values[3], v_frequencies1, v_scratch0, v_scratch1)
        else:
            _emit_rope_2x2(kernel, values[0], values[1], v_frequencies0, v_scratch0, v_scratch1)
    else:
        _emit_rope_2x2(kernel, values[0], values[1], v_frequencies0, v_scratch0, v_scratch1)
        if v_frequencies1 is not None:
            _emit_rope_2x2(kernel, values[2], values[3], v_frequencies1, v_scratch0, v_scratch1)


def _emit_store_quantized_qk_lanes(
    kernel: Kernel,
    values: Sequence[Register],
    v_token: Register,
    v_lane: Register,
    lane_output_offset: Register,
    s_output: Register,
    v_pack_pair: Register,
    v_scratch0: Register,
    v_scratch1: Register,
    head_dimension: int,
    split_half: bool,
) -> None:
    """Quantize and emit one full-cache-line coalesced store per wave (using DPP 0xB1 for split-half)."""
    row_shift_i8 = 6 if head_dimension == 64 else 7
    if split_half:
        if head_dimension == 128:
            for value in values:
                kernel.v_rndne_f32(value, value)
            for value in values:
                kernel.v_cvt_i32_f32(value, value)
            kernel.v_perm_b32(v_pack_pair[0], values[1], values[0], 0x0C0C0400)
            kernel.v_perm_b32(v_pack_pair[1], values[3], values[2], 0x0C0C0400)
            pack_shift = 16
        else:
            quantize_i8_x4(kernel, v_pack_pair[0], [values[0]], v_scratch1, clamped=True)
            quantize_i8_x4(kernel, v_pack_pair[1], [values[1]], v_scratch1, clamped=True)
            pack_shift = 8
        # Pair (2k, 2k+1) exchanges high/low halves via quad_perm:[1,0,3,2] so 32 lanes issue 1 coalesced store
        kernel.v_lshlrev_b32(v_scratch0, row_shift_i8, v_token)
        kernel.v_add_u32(v_scratch0, v_scratch0, lane_output_offset)
        with kernel.vgprs(2) as v_exchange:
            kernel.v_and_b32(v_scratch1, 1, v_lane)
            kernel.v_cmp_eq_u32(0, v_scratch1)
            kernel.v_cndmask_b32(v_exchange[0], v_pack_pair[0], v_pack_pair[1])
            kernel.v_mov_b32_dpp(v_exchange[1], v_exchange[0], dpp_control=0xB1)
            kernel.v_cndmask_b32(v_scratch1, v_exchange[1], v_pack_pair[0])
            kernel.v_cndmask_b32(v_exchange[0], v_pack_pair[1], v_exchange[1])
            kernel.v_lshl_or_b32(v_pack_pair[0], v_exchange[0], pack_shift, v_scratch1)
        if head_dimension == 128:
            kernel.global_store_b32(v_scratch0, v_pack_pair[0], s_output, offset=0)
        else:
            kernel.global_store_b16(v_scratch0, v_pack_pair[0], s_output, offset=0)
    else:
        quantize_i8_x4(
            kernel,
            v_pack_pair[0],
            values,
            v_scratch0,
            clamped=True,
            scratch1=v_scratch1 if head_dimension == 128 else None,
            in_place=(head_dimension == 128),
        )
        kernel.v_lshlrev_b32(v_scratch0, row_shift_i8, v_token)
        kernel.v_add_u32(v_scratch0, v_scratch0, lane_output_offset)
        if head_dimension == 128:
            kernel.global_store_b32(v_scratch0, v_pack_pair[0], s_output, offset=0)
        else:
            kernel.global_store_b16(v_scratch0, v_pack_pair[0], s_output, offset=0)


def build_sage_quantize_qk_kernel(
    head_dimension: int = 128,
    is_key: bool = False,
    in_bshd: bool = False,
    *,
    with_rmsnorm_rope: bool = False,
    split_half: bool = False,
) -> Kernel:
    """
    Unified SageAttention-2 Q/K INT8 quantizer with optional fused per-head RMSNorm + 2x2 RoPE.
    When in_bshd=True, grid=(heads, blocks, batch) so concurrent WGs read all heads contiguously
    across all L2/MALL channels and share RoPE frequency rows in L2.
    """
    if head_dimension not in (64, 128):
        raise ValueError(f"head_dimension must be 64 or 128, got {head_dimension}")
    elements_per_lane = head_dimension // 32
    pairs_per_lane = elements_per_lane // 2
    half_dimension = head_dimension // 2
    use_split = with_rmsnorm_rope and split_half

    if with_rmsnorm_rope:
        name = (
            f"neon_sage_qknorm_rope_{'k' if is_key else 'q'}_d{head_dimension}"
            f"_{'split' if split_half else 'interleaved'}{'_bshd' if in_bshd else ''}"
        )
    else:
        name = f"neon_sage_quantize_{'k' if is_key else 'q'}_d{head_dimension}{'_bshd' if in_bshd else ''}"

    arguments: list[tuple[str, str]] = [("input", "ptr")]
    if with_rmsnorm_rope:
        arguments.extend([("frequencies", "ptr"), ("normalization_weight", "ptr")])
    arguments.extend([("output", "ptr"), ("scales", "ptr")])
    if is_key:
        arguments.append(("k_mean", "ptr"))
    arguments.extend([("length", "i32"), ("scale_factor", "f32")])
    if with_rmsnorm_rope:
        arguments.extend([("epsilon", "f32"), ("frequencies_batch_stride_bytes", "i32")])
    if in_bshd:
        arguments.append(("heads", "i32"))

    kernel = Kernel(
        name=name,
        arguments=arguments,
        workgroup_size=256,
        lds_bytes=64 if is_key else 0,
        enable_tgid_y=True,
        enable_tgid_z=in_bshd,
        maximum_vgprs=128 if with_rmsnorm_rope else 96,
    )
    s_input = kernel.load_argument("input")
    s_frequencies = kernel.load_argument("frequencies") if with_rmsnorm_rope else None
    s_normalization_weight = kernel.load_argument("normalization_weight") if with_rmsnorm_rope else None
    s_output = kernel.load_argument("output")
    s_scales = kernel.load_argument("scales")
    s_k_mean = kernel.load_argument("k_mean") if is_key else None
    s_length = kernel.load_argument("length")
    s_scale_factor = kernel.load_argument("scale_factor")
    s_epsilon = kernel.load_argument("epsilon") if with_rmsnorm_rope else None
    s_frequencies_batch_stride = kernel.load_argument("frequencies_batch_stride_bytes") if with_rmsnorm_rope else None
    s_heads = kernel.load_argument("heads") if in_bshd else None
    kernel.wait_kmcnt(0)

    # BSHD grid=(heads, blocks, batch) spreads adjacent WGs across all heads (full L2 channels + RoPE L2 reuse)
    s_head = kernel.s_tgid_x if in_bshd else kernel.s_tgid_y
    s_block = kernel.s_tgid_y if in_bshd else kernel.s_tgid_x

    s_permute_low = kernel.allocate_sgpr(1)
    s_permute_high = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_permute_low, 0x76543210)
    kernel.s_mov_b32(s_permute_high, 0xFEDCBA98)

    row_shift_bf16 = 7 if head_dimension == 64 else 8
    row_shift_i8 = 6 if head_dimension == 64 else 7
    frequencies_row_shift = 9 if head_dimension == 64 else 10

    s_bh, s_in_row_bytes = _emit_bshd_or_bhsd_input_pointer(
        kernel,
        s_input,
        s_length,
        s_head,
        s_heads,
        head_dimension,
        in_bshd,
        s_frequencies=s_frequencies,
        s_frequencies_batch_stride=s_frequencies_batch_stride,
    )
    kernel.s_mad_pointer(s_output, s_bh, s_length, shift=row_shift_i8)
    if is_key:
        assert s_k_mean is not None
        with kernel.sgprs(1) as s_block_count:
            kernel.s_add_u32(s_block_count, s_length, 31)
            kernel.s_lshr_b32(s_block_count, s_block_count, 5)
            kernel.s_mad_pointer(s_scales, s_bh, s_block_count, shift=2)
        kernel.s_mad_pointer(s_k_mean, s_bh, head_dimension, shift=2)
    else:
        kernel.s_mad_pointer(s_scales, s_bh, s_length, shift=2)

    v_wave = kernel.allocate_vgpr(1)
    v_lane = kernel.allocate_vgpr(1)
    v_token_base = kernel.allocate_vgpr(1)
    v_scratch0 = kernel.allocate_vgpr(1)
    v_scratch1 = kernel.allocate_vgpr(1)
    kernel.v_lshrrev_b32(v_wave, 5, kernel.v_tid)
    kernel.v_and_b32(v_lane, 31, kernel.v_tid)
    kernel.v_lshlrev_b32(v_token_base, 2, v_wave)
    with kernel.sgprs(1) as s_token0:
        kernel.s_lshl_b32(s_token0, s_block, 5)
        kernel.v_add_u32(v_token_base, s_token0, v_token_base)

    lane_in_offset = kernel.allocate_vgpr(1)
    lane_output_offset = kernel.allocate_vgpr(1)
    lane_frequencies_offset = kernel.allocate_vgpr(1) if with_rmsnorm_rope else None
    if use_split:
        kernel.v_lshlrev_b32(lane_in_offset, 2 if head_dimension == 128 else 1, v_lane)
        # Coalesced DPP 0xB1 output offset: even 2k -> low half, odd 2k+1 -> high half
        kernel.v_and_b32(v_scratch0, 1, v_lane)
        kernel.v_and_b32(v_scratch1, 30, v_lane)
        if head_dimension == 128:
            kernel.v_lshlrev_b32(v_scratch1, 1, v_scratch1)
            kernel.v_lshl_or_b32(lane_output_offset, v_scratch0, 6, v_scratch1)
        else:
            kernel.v_lshl_or_b32(lane_output_offset, v_scratch0, 5, v_scratch1)
    else:
        kernel.v_lshlrev_b32(lane_in_offset, 3 if head_dimension == 128 else 2, v_lane)
        kernel.v_lshlrev_b32(lane_output_offset, 2 if head_dimension == 128 else 1, v_lane)
    if lane_frequencies_offset is not None:
        kernel.v_lshlrev_b32(lane_frequencies_offset, 5 if head_dimension == 128 else 4, v_lane)

    v_weight = kernel.allocate_vgpr(elements_per_lane, align=2) if with_rmsnorm_rope else None
    v_raw_weight = kernel.allocate_vgpr(2, align=2) if with_rmsnorm_rope else None
    v_mean = kernel.allocate_vgpr(elements_per_lane, align=2) if is_key else None

    if with_rmsnorm_rope:
        assert v_raw_weight is not None and s_normalization_weight is not None
        _emit_load_bf16_lane_head(kernel, v_raw_weight, lane_in_offset, s_normalization_weight, head_dimension, use_split)
    if is_key:
        assert v_mean is not None and s_k_mean is not None
        kernel.v_lshlrev_b32(v_scratch1, 1, lane_in_offset)
        if use_split:
            if head_dimension == 128:
                kernel.global_load_b64(v_mean[0:2], v_scratch1, s_k_mean, offset=0)
                kernel.global_load_b64(v_mean[2:4], v_scratch1, s_k_mean, offset=half_dimension * 4)
            else:
                kernel.global_load_b32(v_mean[0], v_scratch1, s_k_mean, offset=0)
                kernel.global_load_b32(v_mean[1], v_scratch1, s_k_mean, offset=half_dimension * 4)
        else:
            if head_dimension == 128:
                kernel.global_load_b128(v_mean, v_scratch1, s_k_mean, offset=0)
            else:
                kernel.global_load_b64(v_mean, v_scratch1, s_k_mean, offset=0)

    # 2-way double-buffered loads keep VGPR pressure low while overlapping memory and compute
    v_raw_x_buffers = [kernel.allocate_vgpr(2, align=2) for _ in range(2)]
    v_frequencies0_buffers = [kernel.allocate_vgpr(4, align=4) for _ in range(2)] if with_rmsnorm_rope else None
    v_frequencies1_buffers = (
        [kernel.allocate_vgpr(4, align=4) for _ in range(2)] if (with_rmsnorm_rope and pairs_per_lane == 2) else None
    )
    v_token = kernel.allocate_vgpr(1)
    s_valid = kernel.allocate_sgpr(4)
    s_exec_save = kernel.allocate_sgpr(1)

    def emit_issue_token_loads(step: int, slot: int) -> None:
        kernel.v_add_u32(v_token, step, v_token_base) if step else kernel.v_mov_b32(v_token, v_token_base)
        kernel.v_cmp_lt_u32_e64(s_valid[step], v_token, s_length)
        with kernel.exec_mask(s_valid[step], s_exec_save):
            if in_bshd:
                assert s_in_row_bytes is not None
                kernel.v_mul_lo_u32(v_scratch0, v_token, s_in_row_bytes)
            else:
                kernel.v_lshlrev_b32(v_scratch0, row_shift_bf16, v_token)
            kernel.v_add_u32(v_scratch0, v_scratch0, lane_in_offset)
            _emit_load_bf16_lane_head(kernel, v_raw_x_buffers[slot], v_scratch0, s_input, head_dimension, use_split)
            if with_rmsnorm_rope:
                assert v_frequencies0_buffers is not None and lane_frequencies_offset is not None and s_frequencies is not None
                kernel.v_lshlrev_b32(v_scratch1, frequencies_row_shift, v_token)
                kernel.v_add_u32(v_scratch1, v_scratch1, lane_frequencies_offset)
                kernel.global_load_b128(v_frequencies0_buffers[slot], v_scratch1, s_frequencies, offset=0)
                if v_frequencies1_buffers is not None:
                    kernel.global_load_b128(v_frequencies1_buffers[slot], v_scratch1, s_frequencies, offset=16)

    v_block_maximum = kernel.allocate_vgpr(1)
    v_registers = kernel.allocate_vgpr_grid((4,), width=elements_per_lane, align=2) if is_key else None
    v_values_q = kernel.allocate_vgpr(elements_per_lane, align=2) if not is_key else None
    if is_key:
        kernel.v_mov_b32(v_block_maximum, 0)

    # Process tokens in 2-way pipelined pairs ((0, 1), (2, 3)): halves VGPR pressure vs 4-way and avoids EXEC=0 races
    for pair_base in (0, 2):
        emit_issue_token_loads(pair_base, 0)
        emit_issue_token_loads(pair_base + 1, 1)
        kernel.wait_loadcnt(0)
        if pair_base == 0 and with_rmsnorm_rope:
            assert v_weight is not None and v_raw_weight is not None
            _emit_unpack_bf16_lane_head(
                kernel, [v_weight[e] for e in range(elements_per_lane)], v_raw_weight, head_dimension, use_split
            )
            kernel.free_vgpr(v_raw_weight)

        for slot in (0, 1):
            step = pair_base + slot
            kernel.v_add_u32(v_token, step, v_token_base) if step else kernel.v_mov_b32(v_token, v_token_base)
            values = (
                [v_registers[step][e] for e in range(elements_per_lane)]
                if is_key
                else [v_values_q[e] for e in range(elements_per_lane)]
            )
            if is_key:
                for element in range(elements_per_lane):
                    kernel.v_mov_b32(values[element], 0)

            with kernel.exec_mask(s_valid[step], s_exec_save):
                _emit_unpack_bf16_lane_head(kernel, values, v_raw_x_buffers[slot], head_dimension, use_split)
                if with_rmsnorm_rope:
                    assert v_weight is not None and v_frequencies0_buffers is not None and s_epsilon is not None
                    _emit_rmsnorm_and_rope_lanes(
                        kernel,
                        values,
                        v_weight,
                        v_frequencies0_buffers[slot],
                        v_frequencies1_buffers[slot] if v_frequencies1_buffers is not None else None,
                        s_epsilon,
                        s_permute_low,
                        s_permute_high,
                        v_scratch0,
                        v_scratch1,
                        head_dimension,
                        use_split,
                    )

                if is_key:
                    assert v_mean is not None
                    for element in range(elements_per_lane):
                        kernel.v_sub_f32(values[element], values[element], v_mean[element])
                        kernel.v_max_num_f32(v_block_maximum, values[element], v_block_maximum, absolute_a=True)
                else:
                    kernel.v_mov_b32(v_block_maximum, 0)
                    for element in range(elements_per_lane):
                        kernel.v_max_num_f32(v_block_maximum, values[element], v_block_maximum, absolute_a=True)
                    wave_reduce_f32(kernel, v_block_maximum, v_scratch0, "max", s_permute_low, s_permute_high, width=32)
                    kernel.v_max_num_f32(v_block_maximum, 1e-6, v_block_maximum)
                    kernel.v_cmp_eq_u32(0, v_lane)
                    with kernel.exec_mask(VCC_LO):
                        kernel.v_mul_f32(v_scratch0, 1.0 / 127.0, v_block_maximum)
                        kernel.v_mul_f32(v_scratch0, s_scale_factor, v_scratch0)
                        kernel.v_lshlrev_b32(v_scratch1, 2, v_token)
                        kernel.global_store_b32(v_scratch1, v_scratch0, s_scales)
                    kernel.v_rcp_f32(v_scratch0, v_block_maximum)
                    kernel.v_mul_f32(v_block_maximum, 127.0, v_scratch0)
                    for element in range(elements_per_lane):
                        kernel.v_mul_f32(values[element], values[element], v_block_maximum)
                    _emit_store_quantized_qk_lanes(
                        kernel,
                        values,
                        v_token,
                        v_lane,
                        lane_output_offset,
                        s_output,
                        v_raw_x_buffers[slot],
                        v_scratch0,
                        v_scratch1,
                        head_dimension,
                        use_split,
                    )

    if v_frequencies0_buffers is not None:
        for register in v_frequencies0_buffers:
            kernel.free_vgpr(register)
    if v_frequencies1_buffers is not None:
        for register in v_frequencies1_buffers:
            kernel.free_vgpr(register)
    if v_weight is not None:
        kernel.free_vgpr(v_weight)
    if v_mean is not None:
        kernel.free_vgpr(v_mean)

    if is_key:
        assert v_registers is not None
        with kernel.vgprs(1) as v_wave_lds:
            kernel.v_lshlrev_b32(v_wave_lds, 2, v_wave)
            workgroup_reduce_f32(
                kernel,
                v_block_maximum,
                v_lane,
                v_wave_lds,
                v_scratch0,
                v_scratch1,
                "max",
                s_permute_low,
                s_permute_high,
                initial=1e-6,
                trailing_barrier=False,
            )
        kernel.v_max_num_f32(v_block_maximum, 1e-6, v_block_maximum)
        kernel.v_cmp_eq_u32(0, kernel.v_tid)
        with kernel.exec_mask(VCC_LO):
            kernel.v_mul_f32(v_scratch0, 1.0 / 127.0, v_block_maximum)
            kernel.v_mov_b32(v_scratch1, s_block)
            kernel.v_lshlrev_b32(v_scratch1, 2, v_scratch1)
            kernel.global_store_b32(v_scratch1, v_scratch0, s_scales)
        kernel.v_rcp_f32(v_scratch0, v_block_maximum)
        kernel.v_mul_f32(v_block_maximum, 127.0, v_scratch0)

        for step in range(4):
            kernel.v_add_u32(v_token, step, v_token_base) if step else kernel.v_mov_b32(v_token, v_token_base)
            with kernel.exec_mask(s_valid[step], s_exec_save):
                values = [v_registers[step][e] for e in range(elements_per_lane)]
                for element in range(elements_per_lane):
                    kernel.v_mul_f32(values[element], values[element], v_block_maximum)
                _emit_store_quantized_qk_lanes(
                    kernel,
                    values,
                    v_token,
                    v_lane,
                    lane_output_offset,
                    s_output,
                    v_raw_x_buffers[0],
                    v_scratch0,
                    v_scratch1,
                    head_dimension,
                    use_split,
                )

    kernel.wait_storecnt(0)
    return kernel


def build_sage_quantize_v_maximum_kernel(head_dimension: int = 128, in_bshd: bool = False) -> Kernel:
    """2-way load-pipelined, 8-element/lane per-channel absmax reduction for SageAttention-2 V."""
    if head_dimension not in (64, 128):
        raise ValueError(f"head_dimension must be 64 or 128, got {head_dimension}")
    lanes_per_row = head_dimension // 8
    lane_shift = 4 if head_dimension == 128 else 3
    rows_per_step = 256 // lanes_per_row  # 16 for D=128, 32 for D=64
    lds_bytes = 8 * head_dimension * 4

    arguments: list[tuple[str, str]] = [("v", "ptr"), ("sv_maximum", "ptr"), ("length", "i32"), ("chunk", "i32")]
    if in_bshd:
        arguments.append(("heads", "i32"))

    kernel = Kernel(
        name=f"neon_sage_v_maximum_d{head_dimension}{'_bshd' if in_bshd else ''}",
        arguments=arguments,
        workgroup_size=256,
        lds_bytes=lds_bytes,
        enable_tgid_y=True,
        enable_tgid_z=in_bshd,
        maximum_vgprs=64,
    )
    s_v = kernel.load_argument("v")
    s_sv = kernel.load_argument("sv_maximum")
    s_length = kernel.load_argument("length")
    s_chunk = kernel.load_argument("chunk")
    s_heads = kernel.load_argument("heads") if in_bshd else None
    kernel.wait_kmcnt(0)

    s_head = kernel.s_tgid_x if in_bshd else kernel.s_tgid_y
    s_split = kernel.s_tgid_y if in_bshd else kernel.s_tgid_x
    row_shift = 7 if head_dimension == 64 else 8
    s_bh, s_in_row_bytes = _emit_bshd_or_bhsd_input_pointer(
        kernel, s_v, s_length, s_head, s_heads, head_dimension, in_bshd
    )
    kernel.s_mad_pointer(s_sv, s_bh, head_dimension, shift=2)
    s_step_bytes = kernel.allocate_sgpr(1) if in_bshd else None
    if in_bshd:
        assert s_in_row_bytes is not None and s_step_bytes is not None
        kernel.s_lshl_b32(s_step_bytes, s_in_row_bytes, 4 if rows_per_step == 16 else 5)

    s_t_start = kernel.allocate_sgpr(1)
    s_t_end = kernel.allocate_sgpr(1)
    kernel.s_mul_i32(s_t_start, s_split, s_chunk)
    kernel.s_add_u32(s_t_end, s_t_start, s_chunk)
    kernel.s_min_u32(s_t_end, s_t_end, s_length)

    v_column_lane = kernel.allocate_vgpr(1)
    v_row_lane = kernel.allocate_vgpr(1)
    v_token = kernel.allocate_vgpr(1)
    v_token_next = kernel.allocate_vgpr(1)
    v_offset = kernel.allocate_vgpr(1)
    v_offset_next = kernel.allocate_vgpr(1)
    v_maximum = kernel.allocate_vgpr(8, align=4)
    v_raw = [kernel.allocate_vgpr(4, align=4) for _ in range(2)]
    v_scratch0 = kernel.allocate_vgpr(1)
    v_scratch1 = kernel.allocate_vgpr(1)

    kernel.v_and_b32(v_column_lane, lanes_per_row - 1, kernel.v_tid)
    kernel.v_lshrrev_b32(v_row_lane, lane_shift, kernel.v_tid)
    for element in range(8):
        kernel.v_mov_b32(v_maximum[element], 0)

    kernel.v_add_u32(v_token, s_t_start, v_row_lane)
    if in_bshd:
        assert s_in_row_bytes is not None
        kernel.v_mul_lo_u32(v_offset, v_token, s_in_row_bytes)
    else:
        kernel.v_lshlrev_b32(v_offset, row_shift, v_token)
    kernel.v_lshl_or_b32(v_offset, v_column_lane, 4, v_offset)

    s_t = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_t, s_t_start)
    done = kernel.new_label("done")
    loop = kernel.new_label("loop")
    kernel.s_cmp_lt_u32(s_t, s_t_end)
    kernel.s_cbranch_scc0(done)

    step_stride = s_step_bytes if in_bshd else (rows_per_step * head_dimension * 2)
    s_valid = kernel.allocate_sgpr(2)
    s_exec_save = kernel.allocate_sgpr(1)

    kernel.place_label(loop)
    kernel.v_add_u32(v_token_next, rows_per_step, v_token)
    kernel.v_add_u32(v_offset_next, step_stride, v_offset)
    for stage, (v_stage_token, v_stage_offset) in enumerate(((v_token, v_offset), (v_token_next, v_offset_next))):
        kernel.v_cmp_lt_u32_e64(s_valid[stage], v_stage_token, s_t_end)
        with kernel.exec_mask(s_valid[stage], s_exec_save):
            kernel.global_load_b128(v_raw[stage], v_stage_offset, s_v)
    kernel.wait_loadcnt(0)
    for stage in range(2):
        with kernel.exec_mask(s_valid[stage], s_exec_save):
            for word in range(4):
                unpack_bf16x2(kernel, v_scratch0, v_scratch1, v_raw[stage][word])
                kernel.v_max_num_f32(v_maximum[word * 2 + 0], v_scratch0, v_maximum[word * 2 + 0], absolute_a=True)
                kernel.v_max_num_f32(v_maximum[word * 2 + 1], v_scratch1, v_maximum[word * 2 + 1], absolute_a=True)
    kernel.v_add_u32(v_token, rows_per_step * 2, v_token)
    kernel.v_add_u32(v_offset, step_stride, v_offset_next)
    kernel.s_add_u32(s_t, s_t, rows_per_step * 2)
    kernel.s_cmp_lt_u32(s_t, s_t_end)
    kernel.s_cbranch_scc1(loop)

    # Reduce across rows inside each wave (2 rows/wave for D=128, 4 rows/wave for D=64)
    s_permute_low = kernel.allocate_sgpr(1)
    s_permute_high = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_permute_low, 0x76543210)
    kernel.s_mov_b32(s_permute_high, 0xFEDCBA98)
    for element in range(8):
        if head_dimension == 64:
            kernel.v_max_num_f32_dpp(v_maximum[element], v_maximum[element], v_maximum[element], dpp_control=0x168)
        kernel.v_permlanex16_b32(v_scratch0, v_maximum[element], s_permute_low, s_permute_high)
        kernel.v_max_num_f32(v_maximum[element], v_maximum[element], v_scratch0)

    v_wave = kernel.allocate_vgpr(1)
    v_lane = kernel.allocate_vgpr(1)
    kernel.v_lshrrev_b32(v_wave, 5, kernel.v_tid)
    kernel.v_and_b32(v_lane, 31, kernel.v_tid)
    kernel.v_lshlrev_b32(v_offset, 5, v_column_lane)
    kernel.v_mad_u32_u24(v_offset, v_wave, head_dimension * 4, v_offset)
    with kernel.if_lane_lt_u32(v_lane, lanes_per_row):
        kernel.ds_store_b128(v_offset, v_maximum[0:4], offset=0)
        kernel.ds_store_b128(v_offset, v_maximum[4:8], offset=16)
    kernel.lds_barrier()

    with kernel.if_lane_lt_u32(kernel.v_tid, lanes_per_row):
        kernel.v_lshlrev_b32(v_offset, 5, v_column_lane)
        for wave_index in range(1, 8):
            base = wave_index * head_dimension * 4
            kernel.ds_load_b128(v_raw[0], v_offset, offset=base)
            kernel.ds_load_b128(v_raw[1], v_offset, offset=base + 16)
            kernel.wait_dscnt(0)
            for element in range(4):
                kernel.v_max_num_f32(v_maximum[element], v_maximum[element], v_raw[0][element])
                kernel.v_max_num_f32(v_maximum[4 + element], v_maximum[4 + element], v_raw[1][element])
        # IEEE-754 non-negative floats preserve order under unsigned uint32 atomicMax
        for element in range(8):
            kernel.global_atomic_max_u32(v_offset, v_maximum[element], s_sv, offset=element * 4)

    kernel.wait_storecnt(0)
    kernel.place_label(done)
    return kernel


def build_sage_quantize_v_pack_kernel(head_dimension: int = 128, in_bshd: bool = False) -> Kernel:
    """Vectorized 8-element/lane (global_load_b128 -> global_store_b64) FP8 E4M3 V packer."""
    if head_dimension not in (64, 128):
        raise ValueError(f"head_dimension must be 64 or 128, got {head_dimension}")
    lanes_per_row = head_dimension // 8
    lane_shift = 4 if head_dimension == 128 else 3
    rows_per_step = 256 // lanes_per_row  # 16 for D=128, 32 for D=64
    steps = 4
    rows_per_workgroup_shift = 6 if head_dimension == 128 else 7

    arguments: list[tuple[str, str]] = [
        ("v", "ptr"),
        ("sv_maximum", "ptr"),
        ("sv_output", "ptr"),
        ("v_output", "ptr"),
        ("length", "i32"),
    ]
    if in_bshd:
        arguments.append(("heads", "i32"))

    kernel = Kernel(
        name=f"neon_sage_v_pack_d{head_dimension}{'_bshd' if in_bshd else ''}",
        arguments=arguments,
        workgroup_size=256,
        enable_tgid_y=True,
        enable_tgid_z=in_bshd,
        maximum_vgprs=64,
    )
    s_v = kernel.load_argument("v")
    s_sv_maximum = kernel.load_argument("sv_maximum")
    s_sv_output = kernel.load_argument("sv_output")
    s_v_output = kernel.load_argument("v_output")
    s_length = kernel.load_argument("length")
    s_heads = kernel.load_argument("heads") if in_bshd else None
    kernel.wait_kmcnt(0)

    s_head = kernel.s_tgid_x if in_bshd else kernel.s_tgid_y
    s_block = kernel.s_tgid_y if in_bshd else kernel.s_tgid_x
    row_shift_in = 7 if head_dimension == 64 else 8
    row_shift_output = 6 if head_dimension == 64 else 7
    s_bh, s_in_row_bytes = _emit_bshd_or_bhsd_input_pointer(
        kernel, s_v, s_length, s_head, s_heads, head_dimension, in_bshd
    )
    kernel.s_mad_pointer(s_v_output, s_bh, s_length, shift=row_shift_output)
    kernel.s_mad_pointer(s_sv_maximum, s_bh, head_dimension, shift=2)
    kernel.s_mad_pointer(s_sv_output, s_bh, head_dimension, shift=2)
    s_step_bytes = kernel.allocate_sgpr(1) if in_bshd else None
    if in_bshd:
        assert s_in_row_bytes is not None and s_step_bytes is not None
        kernel.s_lshl_b32(s_step_bytes, s_in_row_bytes, 4 if rows_per_step == 16 else 5)

    v_column_lane = kernel.allocate_vgpr(1)
    v_row_lane = kernel.allocate_vgpr(1)
    v_scale_offset = kernel.allocate_vgpr(1)
    v_inverse = kernel.allocate_vgpr(8, align=4)
    v_raw = [kernel.allocate_vgpr(4, align=4) for _ in range(steps)]
    v_packed = kernel.allocate_vgpr(2, align=2)
    v_values = kernel.allocate_vgpr(8, align=4)

    kernel.v_and_b32(v_column_lane, lanes_per_row - 1, kernel.v_tid)
    kernel.v_lshrrev_b32(v_row_lane, lane_shift, kernel.v_tid)
    kernel.v_lshlrev_b32(v_scale_offset, 5, v_column_lane)
    kernel.global_load_b128(v_inverse[0:4], v_scale_offset, s_sv_maximum, offset=0)
    kernel.global_load_b128(v_inverse[4:8], v_scale_offset, s_sv_maximum, offset=16)

    s_base_token = kernel.allocate_sgpr(1)
    kernel.s_lshl_b32(s_base_token, s_block, rows_per_workgroup_shift)

    v_token = kernel.allocate_vgpr(1)
    v_offset_in = kernel.allocate_vgpr(1)
    v_offset_output = kernel.allocate_vgpr(1)
    kernel.v_add_u32(v_token, s_base_token, v_row_lane)
    if in_bshd:
        assert s_in_row_bytes is not None
        kernel.v_mul_lo_u32(v_offset_in, v_token, s_in_row_bytes)
    else:
        kernel.v_lshlrev_b32(v_offset_in, row_shift_in, v_token)
    kernel.v_lshl_or_b32(v_offset_in, v_column_lane, 4, v_offset_in)
    kernel.v_lshlrev_b32(v_offset_output, row_shift_output, v_token)
    kernel.v_lshl_or_b32(v_offset_output, v_column_lane, 3, v_offset_output)

    s_valid = kernel.allocate_sgpr(steps)
    s_exec_save = kernel.allocate_sgpr(1)
    for step in range(steps):
        if step > 0:
            kernel.v_add_u32(v_token, rows_per_step, v_token)
            if in_bshd:
                assert s_step_bytes is not None
                kernel.v_add_u32(v_offset_in, s_step_bytes, v_offset_in)
        kernel.v_cmp_lt_u32_e64(s_valid[step], v_token, s_length)
        with kernel.exec_mask(s_valid[step], s_exec_save):
            load_offset = 0 if in_bshd else (step * rows_per_step * head_dimension * 2)
            kernel.global_load_b128(v_raw[step], v_offset_in, s_v, offset=load_offset)

    kernel.wait_loadcnt(0)
    for element in range(8):
        kernel.v_max_num_f32(v_inverse[element], 1e-6, v_inverse[element])

    skip_write = kernel.new_label("skip_sv")
    kernel.s_cmp_eq_u32(s_block, 0)
    kernel.s_cbranch_scc0(skip_write)
    with kernel.if_lane_lt_u32(kernel.v_tid, lanes_per_row):
        for element in range(8):
            kernel.v_mul_f32(v_values[element], 1.0 / 448.0, v_inverse[element])
        kernel.global_store_b128(v_scale_offset, v_values[0:4], s_sv_output, offset=0)
        kernel.global_store_b128(v_scale_offset, v_values[4:8], s_sv_output, offset=16)
    kernel.place_label(skip_write)

    for element in range(8):
        kernel.v_rcp_f32(v_values[0], v_inverse[element])
        kernel.v_mul_f32(v_inverse[element], 448.0, v_values[0])

    with kernel.sgprs(1) as s_clamp_low, kernel.vgprs(1) as v_clamp_high:
        kernel.s_mov_b32(s_clamp_low, -448.0)
        kernel.v_mov_b32(v_clamp_high, 448.0)
        for step in range(steps):
            with kernel.exec_mask(s_valid[step], s_exec_save):
                for word in range(4):
                    e0, e1 = word * 2, word * 2 + 1
                    unpack_bf16x2(kernel, v_values[e0], v_values[e1], v_raw[step][word])
                    kernel.dual(
                        ("v_dual_mul_f32", v_values[e0], v_inverse[e0], v_values[e0]),
                        ("v_dual_mul_f32", v_values[e1], v_inverse[e1], v_values[e1]),
                    )
                pack_fp8_e4m3_x4(
                    kernel,
                    v_packed[0],
                    v_values[0],
                    v_values[1],
                    v_values[2],
                    v_values[3],
                    s_clamp_low=s_clamp_low,
                    v_clamp_high=v_clamp_high,
                )
                pack_fp8_e4m3_x4(
                    kernel,
                    v_packed[1],
                    v_values[4],
                    v_values[5],
                    v_values[6],
                    v_values[7],
                    s_clamp_low=s_clamp_low,
                    v_clamp_high=v_clamp_high,
                )
                kernel.global_store_b64(v_offset_output, v_packed, s_v_output, offset=step * rows_per_step * head_dimension)

    kernel.wait_storecnt(0)
    return kernel


def build_sage_k_mean_kernel(
    head_dimension: int = 128,
    split_half: bool = True,
    in_bshd: bool = True,
) -> Kernel:
    """
    Deterministic split-sequence partial channel sum of RMSNorm+RoPE(K) without writing K_roped to DRAM.
    2-way load-pipelined across 16 tokens/iteration. Grid: (heads_kv, splits, batch) when in_bshd=True.
    """
    if head_dimension not in (64, 128):
        raise ValueError(f"head_dimension must be 64 or 128, got {head_dimension}")
    elements_per_lane = head_dimension // 32
    pairs_per_lane = elements_per_lane // 2
    half_dimension = head_dimension // 2
    lds_bytes = 8 * head_dimension * 4
    name = (
        f"neon_sage_k_norm_rope_mean_d{head_dimension}"
        f"_{'split' if split_half else 'interleaved'}{'_bshd' if in_bshd else ''}"
    )

    arguments: list[tuple[str, str]] = [
        ("input", "ptr"),
        ("frequencies", "ptr"),
        ("normalization_weight", "ptr"),
        ("partials", "ptr"),
        ("length", "i32"),
        ("chunk", "i32"),
        ("flat_heads", "i32"),
        ("epsilon", "f32"),
        ("frequencies_batch_stride_bytes", "i32"),
    ]
    if in_bshd:
        arguments.append(("heads", "i32"))

    kernel = Kernel(
        name=name,
        arguments=arguments,
        workgroup_size=256,
        lds_bytes=lds_bytes,
        enable_tgid_y=True,
        enable_tgid_z=in_bshd,
        maximum_vgprs=96,
    )
    s_input = kernel.load_argument("input")
    s_frequencies = kernel.load_argument("frequencies")
    s_normalization_weight = kernel.load_argument("normalization_weight")
    s_partials = kernel.load_argument("partials")
    s_length = kernel.load_argument("length")
    s_chunk = kernel.load_argument("chunk")
    s_flat_heads = kernel.load_argument("flat_heads")
    s_epsilon = kernel.load_argument("epsilon")
    s_frequencies_batch_stride = kernel.load_argument("frequencies_batch_stride_bytes")
    s_heads = kernel.load_argument("heads") if in_bshd else None
    kernel.wait_kmcnt(0)

    s_head = kernel.s_tgid_x if in_bshd else kernel.s_tgid_y
    s_split = kernel.s_tgid_y if in_bshd else kernel.s_tgid_x
    row_shift_bf16 = 7 if head_dimension == 64 else 8
    frequencies_row_shift = 9 if head_dimension == 64 else 10

    s_bh, s_in_row_bytes = _emit_bshd_or_bhsd_input_pointer(
        kernel,
        s_input,
        s_length,
        s_head,
        s_heads,
        head_dimension,
        in_bshd,
        s_frequencies=s_frequencies,
        s_frequencies_batch_stride=s_frequencies_batch_stride,
    )

    with kernel.sgprs(1) as s_partial_row:
        kernel.s_mul_i32(s_partial_row, s_split, s_flat_heads)
        kernel.s_add_u32(s_partial_row, s_partial_row, s_bh)
        kernel.s_mad_pointer(s_partials, s_partial_row, head_dimension, shift=2)

    s_t_start = kernel.allocate_sgpr(1)
    s_t_end = kernel.allocate_sgpr(1)
    kernel.s_mul_i32(s_t_start, s_split, s_chunk)
    kernel.s_add_u32(s_t_end, s_t_start, s_chunk)
    kernel.s_min_u32(s_t_end, s_t_end, s_length)

    s_permute_low = kernel.allocate_sgpr(1)
    s_permute_high = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_permute_low, 0x76543210)
    kernel.s_mov_b32(s_permute_high, 0xFEDCBA98)

    v_wave = kernel.allocate_vgpr(1)
    v_lane = kernel.allocate_vgpr(1)
    kernel.v_lshrrev_b32(v_wave, 5, kernel.v_tid)
    kernel.v_and_b32(v_lane, 31, kernel.v_tid)

    v_weight = kernel.allocate_vgpr(elements_per_lane, align=2)
    v_sum = kernel.allocate_vgpr(elements_per_lane, align=2)
    v_values = kernel.allocate_vgpr(elements_per_lane, align=2)
    v_raw_x = [kernel.allocate_vgpr(2, align=2) for _ in range(2)]
    v_frequencies0 = [kernel.allocate_vgpr(4, align=4) for _ in range(2)]
    v_frequencies1 = [kernel.allocate_vgpr(4, align=4) for _ in range(2)] if pairs_per_lane == 2 else None
    v_scratch0 = kernel.allocate_vgpr(1)
    v_scratch1 = kernel.allocate_vgpr(1)

    lane_in_offset = kernel.allocate_vgpr(1)
    lane_frequencies_offset = kernel.allocate_vgpr(1)
    if split_half:
        kernel.v_lshlrev_b32(lane_in_offset, 2 if head_dimension == 128 else 1, v_lane)
    else:
        kernel.v_lshlrev_b32(lane_in_offset, 3 if head_dimension == 128 else 2, v_lane)
    kernel.v_lshlrev_b32(lane_frequencies_offset, 5 if head_dimension == 128 else 4, v_lane)

    _emit_load_bf16_lane_head(kernel, v_raw_x[0], lane_in_offset, s_normalization_weight, head_dimension, split_half)
    kernel.wait_loadcnt(0)
    _emit_unpack_bf16_lane_head(
        kernel, [v_weight[e] for e in range(elements_per_lane)], v_raw_x[0], head_dimension, split_half
    )

    for element in range(elements_per_lane):
        kernel.v_mov_b32(v_sum[element], 0)

    v_token = kernel.allocate_vgpr(1)
    v_token_next = kernel.allocate_vgpr(1)
    kernel.v_add_u32(v_token, s_t_start, v_wave)
    s_t = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_t, s_t_start)
    loop = kernel.new_label("loop")
    after_loop = kernel.new_label("after_loop")
    kernel.s_cmp_lt_u32(s_t, s_t_end)
    kernel.s_cbranch_scc0(after_loop)

    s_valid = kernel.allocate_sgpr(2)
    s_exec_save = kernel.allocate_sgpr(1)

    kernel.place_label(loop)
    kernel.v_add_u32(v_token_next, 8, v_token)
    for stage, v_current_token in enumerate((v_token, v_token_next)):
        kernel.v_cmp_lt_u32_e64(s_valid[stage], v_current_token, s_t_end)
        with kernel.exec_mask(s_valid[stage], s_exec_save):
            if in_bshd:
                assert s_in_row_bytes is not None
                kernel.v_mul_lo_u32(v_scratch0, v_current_token, s_in_row_bytes)
            else:
                kernel.v_lshlrev_b32(v_scratch0, row_shift_bf16, v_current_token)
            kernel.v_add_u32(v_scratch0, v_scratch0, lane_in_offset)
            _emit_load_bf16_lane_head(kernel, v_raw_x[stage], v_scratch0, s_input, head_dimension, split_half)

            kernel.v_lshlrev_b32(v_scratch1, frequencies_row_shift, v_current_token)
            kernel.v_add_u32(v_scratch1, v_scratch1, lane_frequencies_offset)
            kernel.global_load_b128(v_frequencies0[stage], v_scratch1, s_frequencies, offset=0)
            if v_frequencies1 is not None:
                kernel.global_load_b128(v_frequencies1[stage], v_scratch1, s_frequencies, offset=16)

    kernel.wait_loadcnt(0)
    for stage in range(2):
        with kernel.exec_mask(s_valid[stage], s_exec_save):
            values = [v_values[e] for e in range(elements_per_lane)]
            _emit_unpack_bf16_lane_head(kernel, values, v_raw_x[stage], head_dimension, split_half)
            _emit_rmsnorm_and_rope_lanes(
                kernel,
                values,
                v_weight,
                v_frequencies0[stage],
                v_frequencies1[stage] if v_frequencies1 is not None else None,
                s_epsilon,
                s_permute_low,
                s_permute_high,
                v_scratch0,
                v_scratch1,
                head_dimension,
                split_half,
            )
            for element in range(elements_per_lane):
                kernel.v_add_f32(v_sum[element], v_sum[element], v_values[element])

    kernel.v_add_u32(v_token, 16, v_token)
    kernel.s_add_u32(s_t, s_t, 16)
    kernel.s_cmp_lt_u32(s_t, s_t_end)
    kernel.s_cbranch_scc1(loop)
    kernel.place_label(after_loop)

    v_lds_offset = kernel.allocate_vgpr(1)
    kernel.v_lshlrev_b32(v_lds_offset, 4 if elements_per_lane == 4 else 3, v_lane)
    kernel.v_mad_u32_u24(v_lds_offset, v_wave, head_dimension * 4, v_lds_offset)
    if elements_per_lane == 4:
        kernel.ds_store_b128(v_lds_offset, v_sum)
    else:
        kernel.ds_store_b64(v_lds_offset, v_sum)
    kernel.lds_barrier()

    with kernel.if_lane_lt_u32(kernel.v_tid, 32):
        kernel.v_lshlrev_b32(v_lds_offset, 4 if elements_per_lane == 4 else 3, v_lane)
        for wave_index in range(1, 8):
            base = wave_index * head_dimension * 4
            if elements_per_lane == 4:
                kernel.ds_load_b128(v_values, v_lds_offset, offset=base)
            else:
                kernel.ds_load_b64(v_values, v_lds_offset, offset=base)
            kernel.wait_dscnt(0)
            for element in range(elements_per_lane):
                kernel.v_add_f32(v_sum[element], v_sum[element], v_values[element])

        if split_half:
            kernel.v_lshlrev_b32(v_scratch0, 3 if head_dimension == 128 else 2, v_lane)
            if head_dimension == 128:
                kernel.global_store_b64(v_scratch0, v_sum[0:2], s_partials, offset=0)
                kernel.global_store_b64(v_scratch0, v_sum[2:4], s_partials, offset=half_dimension * 4)
            else:
                kernel.global_store_b32(v_scratch0, v_sum[0], s_partials, offset=0)
                kernel.global_store_b32(v_scratch0, v_sum[1], s_partials, offset=half_dimension * 4)
        else:
            kernel.v_lshlrev_b32(v_scratch0, 4 if head_dimension == 128 else 3, v_lane)
            if head_dimension == 128:
                kernel.global_store_b128(v_scratch0, v_sum, s_partials, offset=0)
            else:
                kernel.global_store_b64(v_scratch0, v_sum, s_partials, offset=0)

    kernel.wait_storecnt(0)
    return kernel
