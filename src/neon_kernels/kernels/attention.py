from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..isa import Kernel, Register
from ..isa.primitives import pack_bf16x2_rne, unpack_bf16x2

NEGATIVE_INFINITY_F32 = 0xFF800000
INITIAL_MAXIMUM_F32 = 0xF149F2CA  # -1e30f; stays above -inf so exp2(-inf - initial_maximum) = 0.0
LOG2_440_F32 = 0x410C806E  # log2(440.0) cancels in O / l_i while scaling P into FP8 E4M3 range


@dataclass(frozen=True)
class AttentionConfiguration:
    mode: Literal["bf16", "sage2"] = "bf16"
    head_dimension: Literal[64, 128] = 128
    causal: bool = False
    gqa: bool = False
    out_tiled: bool = False
    swizzle_heads: bool = False
    tail_q: bool = False
    tail_kv: bool = False
    in_bshd: bool = False
    out_bshd: bool = False

    @property
    def kernel_name(self) -> str:
        parts = ["neon_attention", self.mode, f"d{self.head_dimension}"]
        if self.causal:
            parts.append("causal")
        if self.gqa:
            parts.append("gqa")
        if self.out_tiled:
            parts.append("tiled")
        if self.swizzle_heads:
            parts.append("swizzled")
        if self.tail_q:
            parts.append("tail_q")
        if self.tail_kv:
            parts.append("tail_kv")
        if self.in_bshd:
            parts.append("in_bshd")
        if self.out_bshd:
            parts.append("out_bshd")
        return "_".join(parts)


def _emit_prescale_q_bf16(kernel: Kernel, q_registers, s_scale: Register, temporary: Register, d_tiles: int) -> None:
    v_low, v_high, v_b0, v_b1 = temporary[0], temporary[1], temporary[2], temporary[3]
    for qi in range(2):
        for d in range(d_tiles):
            for word in range(4):
                register = q_registers[qi, d][word]
                unpack_bf16x2(kernel, v_low, v_high, register)
                kernel.dual(
                    ("v_dual_mul_f32", v_low, s_scale, v_low),
                    ("v_dual_mul_f32", v_high, s_scale, v_high),
                )
                pack_bf16x2_rne(kernel, register, v_low, v_high, v_b0, v_b1)


def _emit_vopd_row_maximum_2q(
    kernel: Kernel,
    s_accumulators,
    v_temporary: Register,
    v_mi: Register,
    s_permute_low: Register,
    s_permute_high: Register,
) -> None:
    kernel.dual(("v_dual_max_num_f32", v_temporary[0], s_accumulators[0, 0][0], s_accumulators[0, 0][1]), ("v_dual_max_num_f32", v_temporary[1], s_accumulators[0, 0][2], s_accumulators[0, 0][3]))
    kernel.dual(("v_dual_max_num_f32", v_temporary[2], s_accumulators[0, 1][0], s_accumulators[0, 1][1]), ("v_dual_max_num_f32", v_temporary[3], s_accumulators[0, 1][2], s_accumulators[0, 1][3]))
    kernel.dual(("v_dual_max_num_f32", v_temporary[4], s_accumulators[1, 0][0], s_accumulators[1, 0][1]), ("v_dual_max_num_f32", v_temporary[5], s_accumulators[1, 0][2], s_accumulators[1, 0][3]))
    kernel.dual(("v_dual_max_num_f32", v_temporary[6], s_accumulators[1, 1][0], s_accumulators[1, 1][1]), ("v_dual_max_num_f32", v_temporary[7], s_accumulators[1, 1][2], s_accumulators[1, 1][3]))
    for e0, e1 in ((4, 5), (6, 7)):
        kernel.dual(("v_dual_max_num_f32", v_temporary[0], s_accumulators[0, 0][e0], v_temporary[0]), ("v_dual_max_num_f32", v_temporary[1], s_accumulators[0, 0][e1], v_temporary[1]))
        kernel.dual(("v_dual_max_num_f32", v_temporary[2], s_accumulators[0, 1][e0], v_temporary[2]), ("v_dual_max_num_f32", v_temporary[3], s_accumulators[0, 1][e1], v_temporary[3]))
        kernel.dual(("v_dual_max_num_f32", v_temporary[4], s_accumulators[1, 0][e0], v_temporary[4]), ("v_dual_max_num_f32", v_temporary[5], s_accumulators[1, 0][e1], v_temporary[5]))
        kernel.dual(("v_dual_max_num_f32", v_temporary[6], s_accumulators[1, 1][e0], v_temporary[6]), ("v_dual_max_num_f32", v_temporary[7], s_accumulators[1, 1][e1], v_temporary[7]))
    kernel.dual(("v_dual_max_num_f32", v_temporary[0], v_temporary[1], v_temporary[0]), ("v_dual_max_num_f32", v_temporary[3], v_temporary[2], v_temporary[3]))
    kernel.dual(("v_dual_max_num_f32", v_temporary[4], v_temporary[5], v_temporary[4]), ("v_dual_max_num_f32", v_temporary[7], v_temporary[6], v_temporary[7]))
    kernel.dual(("v_dual_max_num_f32", v_temporary[0], v_temporary[3], v_temporary[0]), ("v_dual_max_num_f32", v_temporary[7], v_temporary[4], v_temporary[7]))
    kernel.v_permlanex16_b32(v_temporary[1], v_temporary[0], s_permute_low, s_permute_high)
    kernel.v_permlanex16_b32(v_temporary[6], v_temporary[7], s_permute_low, s_permute_high)
    kernel.dual(("v_dual_max_num_f32", v_temporary[0], v_temporary[1], v_temporary[0]), ("v_dual_max_num_f32", v_temporary[7], v_temporary[6], v_temporary[7]))
    kernel.dual(("v_dual_max_num_f32", v_temporary[4], v_mi[0], v_temporary[0]), ("v_dual_max_num_f32", v_temporary[5], v_mi[1], v_temporary[7]))


def _emit_extract_lane_column_base(
    kernel: Kernel,
    destination: Register,
    v_q_offset: Register,
    s_column_base: Register,
    is_sage: bool,
) -> None:
    if is_sage:
        kernel.v_and_b32(destination, 8, v_q_offset)
    else:
        kernel.v_and_b32(destination, 16, v_q_offset)
        kernel.v_lshrrev_b32(destination, 1, destination)
    kernel.v_add_u32(destination, s_column_base, destination)


def _emit_clamped_tile_load(
    kernel: Kernel,
    load_instruction,
    buffers: list[Register],
    v_global: Register,
    s_pointer: Register,
    s_tile_index: Register,
    s_length_kv_minus_1: Register,
    row_bytes: int,
    row_shift: int,
    v_address: Register,
    v_column_bytes: Register,
    s_row_stride_bytes: Register | None = None,
) -> None:
    kernel.v_and_b32(v_column_bytes, row_bytes - 1, v_global)
    with kernel.sgprs(1) as s_token0:
        kernel.s_lshl_b32(s_token0, s_tile_index, 5)
        for load_index, destination in enumerate(buffers):
            kernel.v_lshrrev_b32(v_address, row_shift, v_global)
            kernel.v_add_u32(v_address, s_token0, v_address)
            if load_index:
                kernel.v_add_u32(v_address, 16, v_address)
            kernel.v_cmp_gt_u32(s_length_kv_minus_1, v_address)
            kernel.v_cndmask_b32(v_address, s_length_kv_minus_1, v_address)
            if s_row_stride_bytes is not None:
                kernel.v_mul_lo_u32(v_address, v_address, s_row_stride_bytes)
            else:
                kernel.v_lshlrev_b32(v_address, row_shift, v_address)
            kernel.v_add_u32(v_address, v_address, v_column_bytes)
            load_instruction(destination, v_address, s_pointer)


def build_attention_kernel(configuration: AttentionConfiguration) -> Kernel:
    is_sage = configuration.mode == "sage2"
    assert not (is_sage and configuration.in_bshd), "Sage2 expects BHSD quantized inputs from BSHD quantizers"
    assert not (configuration.out_tiled and configuration.out_bshd), "out_tiled and out_bshd are mutually exclusive"
    d_tiles = configuration.head_dimension // 16
    element_bytes = 1 if is_sage else 2
    row_bytes = configuration.head_dimension * element_bytes
    row_shift = {64: 6, 128: 7, 256: 8}[row_bytes]
    o_row_bytes = configuration.head_dimension * 2
    o_row_shift = 7 if configuration.head_dimension == 64 else 8
    fragment_registers = 2 if is_sage else 4
    v_tile_bytes = 256 if is_sage else 512
    lds_k_stride = row_bytes + 16  # +16 B avoids LDS bank conflicts
    lds_k_bytes = 32 * lds_k_stride
    lds_v_base = lds_k_bytes
    lds_v_bytes = 2 * d_tiles * v_tile_bytes
    lds_total = lds_k_bytes + lds_v_bytes

    k_loads = 2 if (not is_sage and configuration.head_dimension == 128) else 1
    v_loads = 2 if configuration.head_dimension == 128 else 1
    k_total_tiles = 2 * d_tiles
    prefetch_depth = 3

    use_batch_axis = configuration.in_bshd or configuration.out_bshd
    arguments: list[tuple[str, str]] = [
        ("q", "ptr"),
        ("k", "ptr"),
        ("v", "ptr"),
    ]
    if is_sage:
        arguments.extend([("sq", "ptr"), ("sk", "ptr"), ("sv", "ptr")])
    arguments.extend([("o", "ptr"), ("length_q", "i32"), ("length_kv", "i32")])
    if not is_sage:
        arguments.append(("scale_log2e", "f32"))
    arguments.append(("heads_q", "i32"))
    if use_batch_axis:
        arguments.append(("heads_kv", "i32"))
    if configuration.gqa:
        arguments.append(("gqa_magic", "u32"))

    kernel = Kernel(
        name=configuration.kernel_name,
        arguments=arguments,
        workgroup_size=256,
        lds_bytes=lds_total,
        enable_tgid_y=True,
        enable_tgid_z=use_batch_axis,
        maximum_vgprs=256,
    )

    s_q = kernel.load_argument("q")
    s_k = kernel.load_argument("k")
    s_v = kernel.load_argument("v")
    s_sq = kernel.load_argument("sq") if is_sage else None
    s_sk = kernel.load_argument("sk") if is_sage else None
    s_sv = kernel.load_argument("sv") if is_sage else None
    s_o = kernel.load_argument("o")
    s_length_q = kernel.load_argument("length_q")
    s_length_kv = kernel.load_argument("length_kv")
    s_scale = kernel.load_argument("scale_log2e") if not is_sage else None
    s_heads_q = kernel.load_argument("heads_q")
    s_heads_kv = kernel.load_argument("heads_kv") if use_batch_axis else None
    s_gqa_magic = kernel.load_argument("gqa_magic") if configuration.gqa else None
    kernel.wait_kmcnt(0)

    s_permute_low = kernel.allocate_sgpr(1)
    s_permute_high = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_permute_low, 0x76543210)
    kernel.s_mov_b32(s_permute_high, 0xFEDCBA98)

    s_q_head = kernel.s_tgid_x if configuration.swizzle_heads else kernel.s_tgid_y
    s_q_block = kernel.s_tgid_y if configuration.swizzle_heads else kernel.s_tgid_x

    s_kv_head = kernel.allocate_sgpr(1)
    if configuration.gqa:
        kernel.s_mul_hi_u32(s_kv_head, s_q_head, s_gqa_magic)
    else:
        kernel.s_mov_b32(s_kv_head, s_q_head)

    s_tile_count = kernel.allocate_sgpr(1)
    s_tile_count_total = kernel.allocate_sgpr(1)
    kernel.s_add_u32(s_tile_count_total, s_length_kv, 31)
    kernel.s_lshr_b32(s_tile_count_total, s_tile_count_total, 5)
    if configuration.causal:
        with kernel.sgprs(1) as s_q_end_tiles:
            kernel.s_add_u32(s_q_end_tiles, s_q_block, 1)
            kernel.s_lshl_b32(s_q_end_tiles, s_q_end_tiles, 3)
            kernel.s_min_u32(s_tile_count, s_tile_count_total, s_q_end_tiles)
    else:
        kernel.s_mov_b32(s_tile_count, s_tile_count_total)

    s_q_base_row = kernel.allocate_sgpr(1)
    kernel.s_lshl_b32(s_q_base_row, s_q_block, 8)

    s_q_row_bytes = kernel.allocate_sgpr(1) if configuration.in_bshd else None
    s_kv_row_bytes = kernel.allocate_sgpr(1) if configuration.in_bshd else None
    s_kv_tile_bytes = kernel.allocate_sgpr(1) if configuration.in_bshd else None
    s_o_row_bytes = kernel.allocate_sgpr(1) if configuration.out_bshd else None
    if configuration.in_bshd:
        kernel.s_lshl_b32(s_q_row_bytes, s_heads_q, row_shift)
        kernel.s_lshl_b32(s_kv_row_bytes, s_heads_kv, row_shift)
        kernel.s_lshl_b32(s_kv_tile_bytes, s_kv_row_bytes, 5)
    if configuration.out_bshd:
        kernel.s_lshl_b32(s_o_row_bytes, s_heads_q, o_row_shift)

    # Flattened (batch * heads + head) indices for BHSD tensors when batch lives in tgid_z
    s_q_flat_head = kernel.allocate_sgpr(1) if use_batch_axis else s_q_head
    s_kv_flat_head = kernel.allocate_sgpr(1) if use_batch_axis else s_kv_head
    if use_batch_axis:
        kernel.s_mul_i32(s_q_flat_head, kernel.s_tgid_z, s_heads_q)
        kernel.s_add_u32(s_q_flat_head, s_q_flat_head, s_q_head)
        kernel.s_mul_i32(s_kv_flat_head, kernel.s_tgid_z, s_heads_kv)
        kernel.s_add_u32(s_kv_flat_head, s_kv_flat_head, s_kv_head)

    with kernel.sgprs(2, align=2) as s_temporary:
        # Q and sq base pointers (always pre-advanced by s_q_base_row in 64-bit so VGPR offsets stay < 256 rows)
        if configuration.in_bshd:
            kernel.s_mul_i32(s_temporary[0], kernel.s_tgid_z, s_length_q)
            kernel.s_add_u32(s_temporary[0], s_temporary[0], s_q_base_row)
            kernel.s_mad_pointer(s_q, s_temporary[0], s_q_row_bytes)
            kernel.s_mad_pointer(s_q, s_q_head, row_bytes)
        else:
            kernel.s_mul_i32(s_temporary[0], s_q_flat_head, s_length_q)
            kernel.s_mul_hi_u32(s_temporary[1], s_q_flat_head, s_length_q)
            kernel.s_add_co_u32(s_temporary[0], s_temporary[0], s_q_base_row)
            kernel.s_add_co_ci_u32(s_temporary[1], s_temporary[1], 0)
            if is_sage:
                with kernel.sgprs(2, align=2) as s_sq_offset:
                    kernel.s_lshl_b64(s_sq_offset, s_temporary, 2)
                    kernel.s_add64(s_sq, s_sq_offset)
            with kernel.sgprs(2, align=2) as s_q_offset:
                kernel.s_lshl_b64(s_q_offset, s_temporary, row_shift)
                kernel.s_add64(s_q, s_q_offset)

        # Output O base pointer
        if configuration.out_bshd:
            kernel.s_mul_i32(s_temporary[0], kernel.s_tgid_z, s_length_q)
            kernel.s_add_u32(s_temporary[0], s_temporary[0], s_q_base_row)
            kernel.s_mad_pointer(s_o, s_temporary[0], s_o_row_bytes)
            kernel.s_mad_pointer(s_o, s_q_head, o_row_bytes)
        elif not configuration.out_tiled:
            kernel.s_mul_i32(s_temporary[0], s_q_flat_head, s_length_q)
            kernel.s_mul_hi_u32(s_temporary[1], s_q_flat_head, s_length_q)
            kernel.s_add_co_u32(s_temporary[0], s_temporary[0], s_q_base_row)
            kernel.s_add_co_ci_u32(s_temporary[1], s_temporary[1], 0)
            kernel.s_lshl_b64(s_temporary, s_temporary, o_row_shift)
            kernel.s_add64(s_o, s_temporary)
        else:
            tiles_per_head = configuration.head_dimension // 32
            shift_h = 2 if tiles_per_head == 2 else 3
            shift_head = 1 if tiles_per_head == 2 else 2
            kernel.s_lshl_b32(s_temporary[0], s_heads_q, shift_h)
            kernel.s_mul_i32(s_temporary[0], s_q_block, s_temporary[0])
            with kernel.sgprs(1) as s_head_offset:
                kernel.s_lshl_b32(s_head_offset, s_q_head, shift_head)
                kernel.s_add_u32(s_temporary[0], s_temporary[0], s_head_offset)
            kernel.s_mov_b32(s_temporary[1], 0)
            kernel.s_lshl_b64(s_temporary, s_temporary, 13)
            kernel.s_add64(s_o, s_temporary)

        # K and V base pointers
        if configuration.in_bshd:
            kernel.s_mul_i32(s_temporary[0], kernel.s_tgid_z, s_length_kv)
            kernel.s_mad_pointer(s_k, s_temporary[0], s_kv_row_bytes)
            kernel.s_mad_pointer(s_k, s_kv_head, row_bytes)
            kernel.s_mad_pointer(s_v, s_temporary[0], s_kv_row_bytes)
            kernel.s_mad_pointer(s_v, s_kv_head, row_bytes)
        else:
            kernel.s_mul_i32(s_temporary[0], s_kv_flat_head, s_length_kv)
            kernel.s_mul_hi_u32(s_temporary[1], s_kv_flat_head, s_length_kv)
            kernel.s_lshl_b64(s_temporary, s_temporary, row_shift)
            kernel.s_add64(s_k, s_temporary)
            kernel.s_add64(s_v, s_temporary)

        if is_sage:
            kernel.s_mul_i32(s_temporary[0], s_kv_flat_head, s_tile_count_total)
            kernel.s_mul_hi_u32(s_temporary[1], s_kv_flat_head, s_tile_count_total)
            kernel.s_lshl_b64(s_temporary, s_temporary, 2)
            kernel.s_add64(s_sk, s_temporary)

            kernel.s_lshl_b32(s_temporary[0], s_kv_flat_head, 8 if configuration.head_dimension == 64 else 9)
            kernel.s_mov_b32(s_temporary[1], 0)
            kernel.s_add64(s_sv, s_temporary)

    s_k_high = kernel.allocate_sgpr(2, align=2) if (configuration.in_bshd and k_loads == 2 and not configuration.tail_kv) else None
    s_v_high = kernel.allocate_sgpr(2, align=2) if (configuration.in_bshd and v_loads == 2 and not configuration.tail_kv) else None
    if s_k_high is not None or s_v_high is not None:
        with kernel.sgprs(1) as s_half_tile:
            kernel.s_lshl_b32(s_half_tile, s_kv_row_bytes, 4)
            if s_k_high is not None:
                kernel.s_mov_b32(s_k_high[0], s_k[0])
                kernel.s_mov_b32(s_k_high[1], s_k[1])
                kernel.s_add64(s_k_high, s_half_tile)
            if s_v_high is not None:
                kernel.s_mov_b32(s_v_high[0], s_v[0])
                kernel.s_mov_b32(s_v_high[1], s_v[1])
                kernel.s_add64(s_v_high, s_half_tile)

    s_length_kv_minus_1 = kernel.allocate_sgpr(1)
    kernel.s_sub_u32(s_length_kv_minus_1, s_length_kv, 1)

    v_k_global = kernel.allocate_vgpr(1)
    v_k_lds_write = None if is_sage else kernel.allocate_vgpr(1)
    v_q_offset = kernel.allocate_vgpr(1)
    v_k_lds_read = kernel.allocate_vgpr(1)
    v_v_global = kernel.allocate_vgpr(1)
    v_v_lds_write = kernel.allocate_vgpr(1)

    with kernel.vgprs(6) as v_temporary:
        v_wave, v_lane, v_lane_row, v_lane_half, v_t0, v_t1 = (
            v_temporary[0],
            v_temporary[1],
            v_temporary[2],
            v_temporary[3],
            v_temporary[4],
            v_temporary[5],
        )
        kernel.v_lshrrev_b32(v_wave, 5, kernel.v_tid)
        kernel.v_and_b32(v_lane, 31, kernel.v_tid)
        kernel.v_and_b32(v_lane_row, 15, v_lane)
        kernel.v_lshrrev_b32(v_lane_half, 4, v_lane)

        if not is_sage and configuration.head_dimension == 128:
            kernel.v_lshrrev_b32(v_t0, 4, kernel.v_tid)
            kernel.v_and_b32(v_t1, 15, kernel.v_tid)
            kernel.v_lshlrev_b32(v_t1, 4, v_t1)
        elif is_sage and configuration.head_dimension == 64:
            kernel.v_lshrrev_b32(v_t0, 3, kernel.v_tid)
            kernel.v_and_b32(v_t1, 7, kernel.v_tid)
            kernel.v_lshlrev_b32(v_t1, 3, v_t1)
        else:
            kernel.v_lshrrev_b32(v_t0, 3, kernel.v_tid)
            kernel.v_and_b32(v_t1, 7, kernel.v_tid)
            kernel.v_lshlrev_b32(v_t1, 4, v_t1)
        if configuration.in_bshd and not configuration.tail_kv:
            kernel.v_mul_lo_u32(v_k_global, v_t0, s_kv_row_bytes)
            kernel.v_add_u32(v_k_global, v_k_global, v_t1)
        else:
            kernel.v_mad_u32_u24(v_k_global, v_t0, row_bytes, v_t1)
        if v_k_lds_write is not None:
            kernel.v_mad_u32_u24(v_k_lds_write, v_t0, lds_k_stride, v_t1)

        kernel.release_tid()
        # Allocate v_v_lds_read into freed v0 so permanent VGPRs pack densely with zero alignment holes
        v_v_lds_read = kernel.allocate_vgpr(1)

        kernel.v_lshl_or_b32(v_t0, v_wave, 5, v_lane_row)
        kernel.v_lshlrev_b32(v_q_offset, row_shift, v_t0)
        kernel.v_lshl_or_b32(v_q_offset, v_lane_half, 3 if is_sage else 4, v_q_offset)

        kernel.v_lshlrev_b32(v_k_lds_read, 3 if is_sage else 4, v_lane_half)
        kernel.v_mad_u32_u24(v_k_lds_read, v_lane_row, lds_k_stride, v_k_lds_read)

        if not is_sage:
            # global_load_tr_b128 lane mapping: row = lhalf*8 + (lane&7), col = ((lane>>3)&1)*16
            kernel.v_and_b32(v_t0, 7, v_lane)
            kernel.v_lshl_or_b32(v_t0, v_lane_half, 3, v_t0)
            kernel.v_bfe_u32(v_t1, v_lane, 3, 1)
            kernel.v_lshlrev_b32(v_t1, 4, v_t1)
            tile_column_bytes = 32
        else:
            # global_load_tr_b64 lane mapping: row = ((lane>>3)<<2)|(lane&3), col = ((lane>>2)&1)*8
            kernel.v_and_b32(v_t0, 3, v_lane)
            kernel.v_bfe_u32(v_t1, v_lane, 3, 2)
            kernel.v_lshl_or_b32(v_t0, v_t1, 2, v_t0)
            kernel.v_bfe_u32(v_t1, v_lane, 2, 1)
            kernel.v_lshlrev_b32(v_t1, 3, v_t1)
            tile_column_bytes = 16

        if configuration.head_dimension == 128:
            kernel.v_mad_u32_u24(v_t1, v_wave, tile_column_bytes, v_t1)
        else:
            with kernel.vgprs(2) as v_wave_split:
                kernel.v_lshrrev_b32(v_wave_split[0], 2, v_wave)
                kernel.v_and_b32(v_wave_split[1], 3, v_wave)
                kernel.v_lshl_or_b32(v_t0, v_wave_split[0], 4, v_t0)
                kernel.v_mad_u32_u24(v_t1, v_wave_split[1], tile_column_bytes, v_t1)

        if configuration.in_bshd and not configuration.tail_kv:
            kernel.v_mul_lo_u32(v_v_global, v_t0, s_kv_row_bytes)
            kernel.v_add_u32(v_v_global, v_v_global, v_t1)
        else:
            kernel.v_mad_u32_u24(v_v_global, v_t0, row_bytes, v_t1)

        kernel.v_lshlrev_b32(v_v_lds_read, 3 if is_sage else 4, v_lane)
        kernel.v_add_u32(v_v_lds_read, lds_v_base, v_v_lds_read)
        kernel.v_mad_u32_u24(v_v_lds_write, v_wave, v_tile_bytes, v_v_lds_read)

    v_sq = kernel.allocate_vgpr(2, align=2) if is_sage else None
    if is_sage:
        with kernel.vgprs(2) as v_temporary:
            kernel.v_lshrrev_b32(v_temporary[0], row_shift, v_q_offset)
            if not configuration.tail_q:
                kernel.v_lshlrev_b32(v_temporary[1], 2, v_temporary[0])
                kernel.global_load_b32(v_sq[0], v_temporary[1], s_sq, offset=0)
                kernel.global_load_b32(v_sq[1], v_temporary[1], s_sq, offset=64)
            else:
                with kernel.sgprs(1) as s_remaining_q_minus_1:
                    kernel.s_sub_u32(s_remaining_q_minus_1, s_length_q, 1)
                    kernel.s_sub_u32(s_remaining_q_minus_1, s_remaining_q_minus_1, s_q_base_row)
                    for qi in range(2):
                        if qi:
                            kernel.v_add_u32(v_temporary[1], 16, v_temporary[0])
                        else:
                            kernel.v_mov_b32(v_temporary[1], v_temporary[0])
                        kernel.v_cmp_gt_u32(s_remaining_q_minus_1, v_temporary[1])
                        kernel.v_cndmask_b32(v_temporary[1], s_remaining_q_minus_1, v_temporary[1])
                        kernel.v_lshlrev_b32(v_temporary[1], 2, v_temporary[1])
                        kernel.global_load_b32(v_sq[qi], v_temporary[1], s_sq, offset=0)

    o_accumulators = kernel.allocate_vgpr_grid((2, d_tiles), width=8, align=4)
    q_registers = kernel.allocate_vgpr_grid((2, d_tiles), width=fragment_registers, align=fragment_registers)
    s_accumulators = kernel.allocate_vgpr_grid((2, 2), width=8, align=4)
    # Sage2 ring_buffers use 6 VGPRs and Stage 2 fits in 8 VGPRs -> 216 VGPRs total (7 waves/SIMD on D=128)
    v_temporary_all = kernel.allocate_vgpr(8 if is_sage else 12, align=4)
    ring_buffers = (
        [v_temporary_all[0:2], v_temporary_all[2:4], v_temporary_all[4:6]]
        if is_sage
        else [v_temporary_all[0:4], v_temporary_all[4:8], v_temporary_all[8:12]]
    )
    k_load_width = 2 if (is_sage and configuration.head_dimension == 64) else 4
    global_buffer_k = [kernel.allocate_vgpr(k_load_width, align=k_load_width) for _ in range(k_loads)]
    # K and V global loads have disjoint lifetimes, so V reuses K's staging VGPRs
    if is_sage and configuration.head_dimension == 128:
        global_buffer_v = [global_buffer_k[0][0:2], global_buffer_k[0][2:4]]
    else:
        global_buffer_v = global_buffer_k
    v_mi = kernel.allocate_vgpr(2, align=2)
    v_li = kernel.allocate_vgpr(2, align=2)

    k_schedule = [(d, kk) for d in range(d_tiles) for kk in range(2)]
    v_schedule = [(kk, d) for kk in range(2) for d in range(d_tiles)]
    s3_slot = lambda index: (index + 1) % prefetch_depth
    last_s3_slot = s3_slot(k_total_tiles - 1)
    # Offset Stage 1 ring slots so Cold-LDS Hide #2 never clobbers the final Stage 3 slot
    s1_slot = lambda index: (index + last_s3_slot + 1) % prefetch_depth

    def emit_load_k_tile(s_tile_index: Register) -> None:
        k_load = kernel.global_load_b64 if (is_sage and configuration.head_dimension == 64) else kernel.global_load_b128
        if not configuration.tail_kv:
            if configuration.in_bshd:
                k_load(global_buffer_k[0], v_k_global, s_k)
                if k_loads == 2:
                    k_load(global_buffer_k[1], v_k_global, s_k_high)
            else:
                for load_index in range(k_loads):
                    k_load(global_buffer_k[load_index], v_k_global, s_k, offset=load_index * 16 * row_bytes)
        else:
            _emit_clamped_tile_load(
                kernel,
                k_load,
                global_buffer_k,
                v_k_global,
                s_k,
                s_tile_index,
                s_length_kv_minus_1,
                row_bytes,
                row_shift,
                v_temporary_all[6],
                v_temporary_all[7],
                s_row_stride_bytes=s_kv_row_bytes,
            )

    def emit_load_v_tile(s_tile_index: Register) -> None:
        load_transpose = kernel.global_load_tr_b64 if is_sage else kernel.global_load_tr_b128
        if not configuration.tail_kv:
            if configuration.in_bshd:
                load_transpose(global_buffer_v[0], v_v_global, s_v)
                if v_loads == 2:
                    load_transpose(global_buffer_v[1], v_v_global, s_v_high)
            else:
                for load_index in range(v_loads):
                    load_transpose(global_buffer_v[load_index], v_v_global, s_v, offset=load_index * 16 * row_bytes)
        else:
            # s_accumulators[0, 0][4:6] is dead in prologue and after Stage 2 P-pack
            _emit_clamped_tile_load(
                kernel,
                load_transpose,
                global_buffer_v,
                v_v_global,
                s_v,
                s_tile_index,
                s_length_kv_minus_1,
                row_bytes,
                row_shift,
                s_accumulators[0, 0][4],
                s_accumulators[0, 0][5],
                s_row_stride_bytes=s_kv_row_bytes,
            )

    def emit_store_k_lds() -> None:
        if is_sage:
            # Recompute K LDS write offset in v_temporary_all[6] (free while ring_buffers[0:3] occupy v_temporary_all[0:6])
            kernel.v_lshrrev_b32(v_temporary_all[6], row_shift, v_k_global)
            kernel.v_mad_u32_u24(v_temporary_all[6], v_temporary_all[6], 16, v_k_global)
            if configuration.head_dimension == 64:
                kernel.ds_store_b64(v_temporary_all[6], global_buffer_k[0])
            else:
                kernel.ds_store_b128(v_temporary_all[6], global_buffer_k[0])
        else:
            for load_index in range(k_loads):
                kernel.ds_store_b128(v_k_lds_write, global_buffer_k[load_index], offset=load_index * 16 * lds_k_stride)

    def emit_store_v_lds() -> None:
        ds_store = kernel.ds_store_b64 if is_sage else kernel.ds_store_b128
        for load_index in range(v_loads):
            ds_store(v_v_lds_write, global_buffer_v[load_index], offset=load_index * d_tiles * v_tile_bytes)

    def emit_ds_load_k(slot: int, d: int, kk: int) -> None:
        ds_load = kernel.ds_load_b64 if is_sage else kernel.ds_load_b128
        ds_load(ring_buffers[slot], v_k_lds_read, offset=kk * 16 * lds_k_stride + d * (16 if is_sage else 32))

    def emit_ds_load_v(slot: int, kk: int, d: int) -> None:
        ds_load = kernel.ds_load_b64 if is_sage else kernel.ds_load_b128
        ds_load(ring_buffers[slot], v_v_lds_read, offset=kk * d_tiles * v_tile_bytes + d * v_tile_bytes)

    s_t = kernel.allocate_sgpr(1)
    s_sk_current = kernel.allocate_sgpr(1) if is_sage else None
    s_sk_next = kernel.allocate_sgpr(1) if is_sage else None
    kernel.s_mov_b32(s_t, 0)

    q_load = kernel.global_load_b64 if is_sage else kernel.global_load_b128
    q_d_step = 16 if is_sage else 32
    if not configuration.tail_q and not configuration.in_bshd:
        for qi in range(2):
            for d in range(d_tiles):
                q_load(q_registers[qi, d], v_q_offset, s_q, offset=qi * 16 * row_bytes + d * q_d_step)
    elif configuration.in_bshd and not configuration.tail_q:
        kernel.v_lshrrev_b32(v_temporary_all[0], row_shift, v_q_offset)
        kernel.v_and_b32(v_temporary_all[1], row_bytes - 1, v_q_offset)
        for qi in range(2):
            if qi:
                kernel.v_add_u32(v_temporary_all[0], 16, v_temporary_all[0])
            kernel.v_mul_lo_u32(v_temporary_all[2], v_temporary_all[0], s_q_row_bytes)
            kernel.v_add_u32(v_temporary_all[2], v_temporary_all[2], v_temporary_all[1])
            for d in range(d_tiles):
                q_load(q_registers[qi, d], v_temporary_all[2], s_q, offset=d * q_d_step)
    else:
        with kernel.sgprs(1) as s_remaining_q_minus_1:
            kernel.s_sub_u32(s_remaining_q_minus_1, s_length_q, 1)
            kernel.s_sub_u32(s_remaining_q_minus_1, s_remaining_q_minus_1, s_q_base_row)
            kernel.v_lshrrev_b32(v_temporary_all[0], row_shift, v_q_offset)
            kernel.v_and_b32(v_temporary_all[1], row_bytes - 1, v_q_offset)
            for qi in range(2):
                if qi:
                    kernel.v_add_u32(v_temporary_all[2], 16, v_temporary_all[0])
                else:
                    kernel.v_mov_b32(v_temporary_all[2], v_temporary_all[0])
                kernel.v_cmp_gt_u32(s_remaining_q_minus_1, v_temporary_all[2])
                kernel.v_cndmask_b32(v_temporary_all[2], s_remaining_q_minus_1, v_temporary_all[2])
                if configuration.in_bshd:
                    kernel.v_mul_lo_u32(v_temporary_all[2], v_temporary_all[2], s_q_row_bytes)
                else:
                    kernel.v_lshlrev_b32(v_temporary_all[2], row_shift, v_temporary_all[2])
                kernel.v_add_u32(v_temporary_all[2], v_temporary_all[2], v_temporary_all[1])
                for d in range(d_tiles):
                    q_load(q_registers[qi, d], v_temporary_all[2], s_q, offset=d * q_d_step)

    emit_load_k_tile(s_t)
    if is_sage:
        kernel.s_load_b32(s_sk_current, s_sk, 0)

    for qi in range(2):
        for d in range(d_tiles):
            for element in range(8):
                kernel.v_mov_b32(o_accumulators[qi, d][element], 0)
        kernel.v_mov_b32(v_mi[qi], INITIAL_MAXIMUM_F32)
        kernel.v_mov_b32(v_li[qi], 0)

    kernel.wait_loadcnt(0)
    emit_store_k_lds()
    kernel.wait_dscnt(0)
    kernel.barrier_signal()

    emit_load_v_tile(s_t)
    if not is_sage:
        _emit_prescale_q_bf16(kernel, q_registers, s_scale, v_temporary_all[0:4], d_tiles)
    else:
        kernel.wait_kmcnt(0)
    kernel.barrier_wait()

    for p in (0, 1):
        d0, k0 = k_schedule[p]
        emit_ds_load_k(s1_slot(p), d0, k0)

    loop_label = kernel.place_label(kernel.new_label("kv_loop"))

    d2, k2 = k_schedule[2]
    emit_ds_load_k(s1_slot(2), d2, k2)

    s1_wmma = kernel.wmma_i8 if is_sage else kernel.wmma_bf16
    for index in range(k_total_tiles):
        d, kk = k_schedule[index]
        slot = s1_slot(index)
        kernel.wait_dscnt((prefetch_depth - 1) if index < k_total_tiles - prefetch_depth else (k_total_tiles - 1 - index))
        c0 = 0 if d == 0 else s_accumulators[0, kk]
        c1 = 0 if d == 0 else s_accumulators[1, kk]
        s1_wmma(s_accumulators[0, kk], ring_buffers[slot], q_registers[0, d], c0)
        s1_wmma(s_accumulators[1, kk], ring_buffers[slot], q_registers[1, d], c1)
        if index < k_total_tiles - prefetch_depth:
            dn, kn = k_schedule[index + prefetch_depth]
            emit_ds_load_k(slot, dn, kn)

    kernel.wait_loadcnt(0)
    emit_store_v_lds()
    kernel.wait_dscnt(0)
    kernel.barrier_signal()

    if not configuration.tail_kv:
        if configuration.in_bshd:
            kernel.s_add64(s_k, s_kv_tile_bytes)
            if s_k_high is not None:
                kernel.s_add64(s_k_high, s_kv_tile_bytes)
        else:
            kernel.s_add64(s_k, 32 * row_bytes)
    if is_sage:
        kernel.s_add64(s_sk, 4)
    kernel.s_add_u32(s_t, s_t, 1)

    with kernel.if_lt_u32(s_t, s_tile_count):
        emit_load_k_tile(s_t)
        if is_sage:
            kernel.s_load_b32(s_sk_next, s_sk, 0)

    v_temporary = v_temporary_all
    if is_sage:
        kernel.v_mul_f32(v_temporary[0], s_sk_current, v_sq[0])
        kernel.v_mul_f32(v_temporary[2], s_sk_current, v_sq[1])
        kernel.v_mov_b32(v_temporary[1], v_temporary[0])
        kernel.v_mov_b32(v_temporary[3], v_temporary[2])
        # Convert all 32 INT32 scores before VOPD scaling to avoid back-to-back VALU RAW stalls
        for qi in range(2):
            for kk in range(2):
                for element in range(8):
                    kernel.v_cvt_f32_i32(s_accumulators[qi, kk][element], s_accumulators[qi, kk][element])
        for qi, (scale0, scale1) in enumerate(((v_temporary[0], v_temporary[1]), (v_temporary[2], v_temporary[3]))):
            for kk in range(2):
                for p in range(4):
                    e0, e1 = p * 2, p * 2 + 1
                    kernel.dual(
                        ("v_dual_mul_f32", s_accumulators[qi, kk][e0], scale0, s_accumulators[qi, kk][e0]),
                        ("v_dual_mul_f32", s_accumulators[qi, kk][e1], scale1, s_accumulators[qi, kk][e1]),
                    )

    if configuration.tail_kv:
        skip_tail_kv = kernel.new_label("skip_tail_kv")
        kernel.s_cmp_eq_u32(s_t, s_tile_count_total)
        kernel.s_cbranch_scc0(skip_tail_kv)
        with kernel.sgprs(1) as s_column_base:
            kernel.s_sub_u32(s_column_base, s_t, 1)
            kernel.s_lshl_b32(s_column_base, s_column_base, 5)
            _emit_extract_lane_column_base(kernel, v_temporary[0], v_q_offset, s_column_base, is_sage)
            for kk in range(2):
                for e in range(8):
                    column_offset = kk * 16 + e
                    kernel.v_add_u32(v_temporary[1], column_offset, v_temporary[0]) if column_offset else kernel.v_mov_b32(v_temporary[1], v_temporary[0])
                    kernel.v_cmp_gt_u32(s_length_kv, v_temporary[1])
                    kernel.v_cndmask_b32(s_accumulators[0, kk][e], NEGATIVE_INFINITY_F32, s_accumulators[0, kk][e])
                    kernel.v_cndmask_b32(s_accumulators[1, kk][e], NEGATIVE_INFINITY_F32, s_accumulators[1, kk][e])
        kernel.place_label(skip_tail_kv)

    if configuration.causal:
        skip_causal = kernel.new_label("skip_causal")
        with kernel.sgprs(2) as s_c:
            kernel.s_lshl_b32(s_c[0], s_t, 5)
            kernel.s_cmp_lt_u32(s_q_base_row, s_c[0])
            kernel.s_cbranch_scc0(skip_causal)
            kernel.s_sub_u32(s_c[1], s_t, 1)
            kernel.s_lshl_b32(s_c[1], s_c[1], 5)
            _emit_extract_lane_column_base(kernel, v_temporary[0], v_q_offset, s_c[1], is_sage)
            kernel.v_lshrrev_b32(v_temporary[2], row_shift, v_q_offset)
            kernel.v_add_u32(v_temporary[2], s_q_base_row, v_temporary[2])
            kernel.v_add_u32(v_temporary[3], 16, v_temporary[2])
            kernel.v_mov_b32(v_temporary[4], NEGATIVE_INFINITY_F32)
            for kk in range(2):
                for e in range(8):
                    column_offset = kk * 16 + e
                    kernel.v_add_u32(v_temporary[1], column_offset, v_temporary[0]) if column_offset else kernel.v_mov_b32(v_temporary[1], v_temporary[0])
                    kernel.v_cmp_gt_i32(v_temporary[1], v_temporary[2])
                    kernel.v_cndmask_b32(s_accumulators[0, kk][e], s_accumulators[0, kk][e], v_temporary[4])
                    kernel.v_cmp_gt_i32(v_temporary[1], v_temporary[3])
                    kernel.v_cndmask_b32(s_accumulators[1, kk][e], s_accumulators[1, kk][e], v_temporary[4])
        kernel.place_label(skip_causal)

    # VOPD online softmax keeps <= 3 VOPD ops per v_exp_f32 (RDNA 4 TRANS/VOPD co-issue limit)
    _emit_vopd_row_maximum_2q(kernel, s_accumulators, v_temporary, v_mi, s_permute_low, s_permute_high)

    if is_sage:
        kernel.v_sub_f32(v_temporary[0], LOG2_440_F32, v_temporary[4])
        kernel.v_sub_f32(v_temporary[2], LOG2_440_F32, v_temporary[5])
    else:
        kernel.v_xor_b32(v_temporary[0], 0x80000000, v_temporary[4])
        kernel.v_xor_b32(v_temporary[2], 0x80000000, v_temporary[5])
    kernel.v_mov_b32(v_temporary[1], v_temporary[0])
    kernel.v_mov_b32(v_temporary[3], v_temporary[2])

    for kk in range(2):
        for p in range(4):
            e0, e1 = p * 2, p * 2 + 1
            kernel.dual(
                ("v_dual_add_f32", s_accumulators[0, kk][e0], v_temporary[0], s_accumulators[0, kk][e0]),
                ("v_dual_add_f32", s_accumulators[0, kk][e1], v_temporary[1], s_accumulators[0, kk][e1]),
            )

    def emit_q1_subtract(index: int) -> None:
        kk, p = index // 4, index % 4
        e0, e1 = p * 2, p * 2 + 1
        kernel.dual(
            ("v_dual_add_f32", s_accumulators[1, kk][e0], v_temporary[2], s_accumulators[1, kk][e0]),
            ("v_dual_add_f32", s_accumulators[1, kk][e1], v_temporary[3], s_accumulators[1, kk][e1]),
        )

    def emit_q0_sum_and_pack(index: int) -> None:
        if index == 0:
            kernel.dual(("v_dual_add_f32", v_temporary[0], s_accumulators[0, 0][0], s_accumulators[0, 0][1]), ("v_dual_add_f32", v_temporary[1], s_accumulators[0, 0][2], s_accumulators[0, 0][3]))
        elif index == 1:
            kernel.dual(("v_dual_add_f32", v_temporary[2], s_accumulators[0, 1][0], s_accumulators[0, 1][1]), ("v_dual_add_f32", v_temporary[3], s_accumulators[0, 1][2], s_accumulators[0, 1][3]))
        elif index == 2:
            kernel.dual(("v_dual_add_f32", v_temporary[0], s_accumulators[0, 0][4], v_temporary[0]), ("v_dual_add_f32", v_temporary[1], s_accumulators[0, 0][5], v_temporary[1]))
        elif index == 3:
            kernel.dual(("v_dual_add_f32", v_temporary[2], s_accumulators[0, 1][4], v_temporary[2]), ("v_dual_add_f32", v_temporary[3], s_accumulators[0, 1][5], v_temporary[3]))
        elif index == 4:
            kernel.dual(("v_dual_add_f32", v_temporary[0], s_accumulators[0, 0][6], v_temporary[0]), ("v_dual_add_f32", v_temporary[1], s_accumulators[0, 0][7], v_temporary[1]))
        elif index == 5:
            kernel.dual(("v_dual_add_f32", v_temporary[2], s_accumulators[0, 1][6], v_temporary[2]), ("v_dual_add_f32", v_temporary[3], s_accumulators[0, 1][7], v_temporary[3]))
        elif index == 6:
            kernel.dual(("v_dual_add_f32", v_temporary[0], v_temporary[1], v_temporary[0]), ("v_dual_add_f32", v_temporary[3], v_temporary[2], v_temporary[3]))
        elif index == 7:
            kernel.v_add_f32(v_temporary[0], v_temporary[0], v_temporary[3])
        else:
            pack_step = index - 8
            if not is_sage:
                kk, word = pack_step // 4, pack_step % 4
                kernel.v_perm_b32(
                    s_accumulators[0, kk][word],
                    s_accumulators[0, kk][word * 2 + 1],
                    s_accumulators[0, kk][word * 2 + 0],
                    0x07060302,
                )
            else:
                kk = pack_step // 4
                substep = pack_step % 4
                word = substep // 2
                high = (substep & 1) == 1
                base = word * 4 + (2 if high else 0)
                kernel.v_cvt_pk_fp8_f32(
                    s_accumulators[0, kk][word],
                    s_accumulators[0, kk][base],
                    s_accumulators[0, kk][base + 1],
                    high_half=high,
                )

    def emit_exponential_and_rescale(
        qi: int, m_new_register: Register, alpha_a: Register, alpha_b: Register, interleave
    ) -> None:
        fast_label = kernel.new_label(f"q{qi}_fast")
        done_label = kernel.new_label(f"q{qi}_done")
        kernel.v_cmp_lt_f32(v_mi[qi], m_new_register)
        kernel.s_cbranch_vccz(fast_label)

        kernel.v_sub_f32(alpha_b, v_mi[qi], m_new_register)
        kernel.v_mov_b32(v_mi[qi], m_new_register)
        kernel.v_exp_f32(alpha_a, alpha_b)
        kernel.v_mov_b32(alpha_b, alpha_a)
        total_o_quads = d_tiles * 2
        for index in range(16):
            kk, element = index // 8, index % 8
            kernel.v_exp_f32(s_accumulators[qi, kk][element], s_accumulators[qi, kk][element])
            if index < total_o_quads:
                od, be = index // 2, (index % 2) * 4
                kernel.dual(
                    ("v_dual_mul_f32", o_accumulators[qi, od][be + 0], alpha_a, o_accumulators[qi, od][be + 0]),
                    ("v_dual_mul_f32", o_accumulators[qi, od][be + 1], alpha_b, o_accumulators[qi, od][be + 1]),
                )
                kernel.dual(
                    ("v_dual_mul_f32", o_accumulators[qi, od][be + 2], alpha_a, o_accumulators[qi, od][be + 2]),
                    ("v_dual_mul_f32", o_accumulators[qi, od][be + 3], alpha_b, o_accumulators[qi, od][be + 3]),
                )
            interleave(index)
        kernel.s_branch(done_label)

        kernel.place_label(fast_label)
        kernel.v_mov_b32(alpha_a, 1.0)
        for index in range(16):
            kk, element = index // 8, index % 8
            kernel.v_exp_f32(s_accumulators[qi, kk][element], s_accumulators[qi, kk][element])
            interleave(index)
        kernel.place_label(done_label)

    emit_exponential_and_rescale(0, v_temporary[4], v_temporary[4], v_temporary[7], lambda index: emit_q1_subtract(index) if index < 8 else None)
    emit_exponential_and_rescale(1, v_temporary[5], v_temporary[6], v_temporary[7], emit_q0_sum_and_pack)

    kernel.v_permlanex16_b32(v_temporary[1], v_temporary[0], s_permute_low, s_permute_high)
    kernel.v_add_f32(v_temporary[0], v_temporary[0], v_temporary[1])
    kernel.v_fma_f32(v_li[0], v_li[0], v_temporary[4], v_temporary[0])
    kernel.v_mul_f32(v_li[1], v_li[1], v_temporary[6])

    kernel.barrier_wait()

    emit_ds_load_v(s3_slot(0), v_schedule[0][0], v_schedule[0][1])
    emit_ds_load_v(s3_slot(1), v_schedule[1][0], v_schedule[1][1])

    # s3_slot(0)=1 and s3_slot(1)=2 are in flight: BF16 leaves v_temporary[0:4] free; Sage2 leaves [0:2] and [6:8] free
    q1_v0, q1_v1, q1_v2, q1_v3 = (
        (v_temporary[0], v_temporary[1], v_temporary[6], v_temporary[7])
        if is_sage
        else (v_temporary[0], v_temporary[1], v_temporary[2], v_temporary[3])
    )
    kernel.dual(("v_dual_add_f32", q1_v0, s_accumulators[1, 0][0], s_accumulators[1, 0][1]), ("v_dual_add_f32", q1_v1, s_accumulators[1, 0][2], s_accumulators[1, 0][3]))
    kernel.dual(("v_dual_add_f32", q1_v2, s_accumulators[1, 1][0], s_accumulators[1, 1][1]), ("v_dual_add_f32", q1_v3, s_accumulators[1, 1][2], s_accumulators[1, 1][3]))
    for e0, e1 in ((4, 5), (6, 7)):
        kernel.dual(("v_dual_add_f32", q1_v0, s_accumulators[1, 0][e0], q1_v0), ("v_dual_add_f32", q1_v1, s_accumulators[1, 0][e1], q1_v1))
        kernel.dual(("v_dual_add_f32", q1_v2, s_accumulators[1, 1][e0], q1_v2), ("v_dual_add_f32", q1_v3, s_accumulators[1, 1][e1], q1_v3))
    kernel.dual(("v_dual_add_f32", q1_v0, q1_v1, q1_v0), ("v_dual_add_f32", q1_v3, q1_v2, q1_v3))
    for kk in range(2):
        if not is_sage:
            for word in range(4):
                kernel.v_perm_b32(
                    s_accumulators[1, kk][word],
                    s_accumulators[1, kk][word * 2 + 1],
                    s_accumulators[1, kk][word * 2 + 0],
                    0x07060302,
                )
        else:
            for word in range(2):
                kernel.v_cvt_pk_fp8_f32(
                    s_accumulators[1, kk][word], s_accumulators[1, kk][word * 4 + 0], s_accumulators[1, kk][word * 4 + 1], high_half=False
                )
                kernel.v_cvt_pk_fp8_f32(
                    s_accumulators[1, kk][word], s_accumulators[1, kk][word * 4 + 2], s_accumulators[1, kk][word * 4 + 3], high_half=True
                )
    kernel.v_add_f32(q1_v0, q1_v0, q1_v3)
    kernel.v_permlanex16_b32(q1_v1, q1_v0, s_permute_low, s_permute_high)
    kernel.v_add_f32(q1_v0, q1_v0, q1_v1)
    kernel.v_add_f32(v_li[1], v_li[1], q1_v0)

    s3_wmma = kernel.wmma_fp8 if is_sage else kernel.wmma_bf16
    p_slice = slice(0, 2) if is_sage else slice(0, 4)

    emit_ds_load_v(s3_slot(2), v_schedule[2][0], v_schedule[2][1])
    for index in range(k_total_tiles - prefetch_depth):
        kk, d = v_schedule[index]
        slot = s3_slot(index)
        kernel.wait_dscnt(prefetch_depth - 1)
        s3_wmma(o_accumulators[0, d], ring_buffers[slot], s_accumulators[0, kk][p_slice])
        s3_wmma(o_accumulators[1, d], ring_buffers[slot], s_accumulators[1, kk][p_slice])
        kn, dn = v_schedule[index + prefetch_depth]
        emit_ds_load_v(slot, kn, dn)

    last_tile_label = kernel.new_label("last_tile")
    kernel.s_cmp_lt_u32(s_t, s_tile_count)
    kernel.s_cbranch_scc0(last_tile_label)

    kernel.wait_loadcnt(0)
    emit_store_k_lds()
    kernel.wait_dscnt(0)
    kernel.barrier_signal()
    if not configuration.tail_kv:
        if configuration.in_bshd:
            kernel.s_add64(s_v, s_kv_tile_bytes)
            if s_v_high is not None:
                kernel.s_add64(s_v_high, s_kv_tile_bytes)
        else:
            kernel.s_add64(s_v, 32 * row_bytes)
    emit_load_v_tile(s_t)
    if is_sage:
        kernel.wait_kmcnt(0)
        kernel.s_mov_b32(s_sk_current, s_sk_next)

    for index in (k_total_tiles - 3, k_total_tiles - 2):
        kk, d = v_schedule[index]
        slot = s3_slot(index)
        s3_wmma(o_accumulators[0, d], ring_buffers[slot], s_accumulators[0, kk][p_slice])
        s3_wmma(o_accumulators[1, d], ring_buffers[slot], s_accumulators[1, kk][p_slice])
    kernel.barrier_wait()

    for p in (0, 1):
        d0, k0 = k_schedule[p]
        emit_ds_load_k(s1_slot(p), d0, k0)
    kk, d = v_schedule[k_total_tiles - 1]
    slot = s3_slot(k_total_tiles - 1)
    s3_wmma(o_accumulators[0, d], ring_buffers[slot], s_accumulators[0, kk][p_slice])
    s3_wmma(o_accumulators[1, d], ring_buffers[slot], s_accumulators[1, kk][p_slice])
    kernel.s_branch(loop_label)

    kernel.place_label(last_tile_label)
    kernel.wait_dscnt(0)
    for index in range(k_total_tiles - 3, k_total_tiles):
        kk, d = v_schedule[index]
        slot = s3_slot(index)
        s3_wmma(o_accumulators[0, d], ring_buffers[slot], s_accumulators[0, kk][p_slice])
        s3_wmma(o_accumulators[1, d], ring_buffers[slot], s_accumulators[1, kk][p_slice])

    kernel.free_vgpr(q_registers)
    kernel.free_vgpr(s_accumulators)

    v_inverse0, v_inverse1, v_b0, v_b1 = v_temporary_all[0], v_temporary_all[1], v_temporary_all[2], v_temporary_all[3]
    v_out = kernel.allocate_vgpr(4, align=4)
    v_o_offset = kernel.allocate_vgpr(1)
    v_q_row_epilogue = kernel.allocate_vgpr(1)
    v_lane_half_epilogue = kernel.allocate_vgpr(1)
    kernel.v_lshrrev_b32(v_q_row_epilogue, row_shift, v_q_offset)
    kernel.v_lshrrev_b32(v_lane_half_epilogue, 3 if is_sage else 4, v_q_offset)
    kernel.v_and_b32(v_lane_half_epilogue, 1, v_lane_half_epilogue)

    v_sv_offset = kernel.allocate_vgpr(1) if is_sage else None
    if is_sage:
        kernel.v_lshlrev_b32(v_sv_offset, 5, v_lane_half_epilogue)

    s_o_high = None
    if configuration.out_tiled:
        v_wave_bm = kernel.allocate_vgpr(1)
        v_local_row = kernel.allocate_vgpr(1)
        kernel.v_lshrrev_b32(v_wave_bm, 7, v_q_row_epilogue)
        kernel.v_and_b32(v_local_row, 127, v_q_row_epilogue)
        kernel.v_lshlrev_b32(v_o_offset, 6, v_local_row)
        kernel.v_lshl_or_b32(v_o_offset, v_lane_half_epilogue, 4, v_o_offset)
        with kernel.sgprs(1) as s_bm_stride:
            kernel.s_lshl_b32(s_bm_stride, s_heads_q, 14 if configuration.head_dimension == 64 else 15)
            kernel.v_mul_lo_u32(v_wave_bm, v_wave_bm, s_bm_stride)
            kernel.v_add_u32(v_o_offset, v_wave_bm, v_o_offset)
        kernel.free_vgpr(v_wave_bm)
        kernel.free_vgpr(v_local_row)
    elif configuration.out_bshd:
        s_o_high = kernel.allocate_sgpr(2, align=2)
        with kernel.sgprs(1) as s_o_half_tile:
            kernel.s_lshl_b32(s_o_half_tile, s_o_row_bytes, 4)
            kernel.s_mov_b32(s_o_high[0], s_o[0])
            kernel.s_mov_b32(s_o_high[1], s_o[1])
            kernel.s_add64(s_o_high, s_o_half_tile)
        kernel.v_mul_lo_u32(v_o_offset, v_q_row_epilogue, s_o_row_bytes)
        kernel.v_lshl_or_b32(v_o_offset, v_lane_half_epilogue, 4, v_o_offset)
    else:
        kernel.v_lshlrev_b32(v_o_offset, o_row_shift, v_q_row_epilogue)
        kernel.v_lshl_or_b32(v_o_offset, v_lane_half_epilogue, 4, v_o_offset)

    v_sv_buffers = [kernel.allocate_vgpr(8, align=4), kernel.allocate_vgpr(8, align=4)] if is_sage else None
    v_global_row = kernel.allocate_vgpr(2) if configuration.tail_q else None

    for qi in range(2):
        kernel.v_max_num_f32(v_li[qi], 1e-30, v_li[qi])
        kernel.v_rcp_f32(v_li[qi], v_li[qi])
        if configuration.tail_q:
            kernel.v_add_u32(v_global_row[qi], s_q_base_row, v_q_row_epilogue)
            if qi:
                kernel.v_add_u32(v_global_row[qi], 16, v_global_row[qi])

    # Double-buffer per-channel sv[d] loads so tile d+1 loads overlap tile d scaling, packing, and stores
    if is_sage:
        assert v_sv_buffers is not None and v_sv_offset is not None and s_sv is not None
        kernel.global_load_b128(v_sv_buffers[0][0:4], v_sv_offset, s_sv, offset=0)
        kernel.global_load_b128(v_sv_buffers[0][4:8], v_sv_offset, s_sv, offset=16)

    for d in range(d_tiles):
        if is_sage:
            assert v_sv_buffers is not None and v_sv_offset is not None and s_sv is not None
            v_sv_vector = v_sv_buffers[d & 1]
            if d + 1 < d_tiles:
                next_buffer = v_sv_buffers[(d + 1) & 1]
                kernel.global_load_b128(next_buffer[0:4], v_sv_offset, s_sv, offset=(d + 1) * 64)
                kernel.global_load_b128(next_buffer[4:8], v_sv_offset, s_sv, offset=(d + 1) * 64 + 16)
                kernel.wait_loadcnt(2)
            else:
                kernel.wait_loadcnt(0)
        for qi in range(2):
            kernel.v_mov_b32(v_inverse0, v_li[qi])
            kernel.v_mov_b32(v_inverse1, v_inverse0)
            for p in range(4):
                e0, e1 = p * 2, p * 2 + 1
                kernel.dual(
                    ("v_dual_mul_f32", o_accumulators[qi, d][e0], v_inverse0, o_accumulators[qi, d][e0]),
                    ("v_dual_mul_f32", o_accumulators[qi, d][e1], v_inverse1, o_accumulators[qi, d][e1]),
                )
                if is_sage:
                    kernel.dual(
                        ("v_dual_mul_f32", o_accumulators[qi, d][e0], v_sv_vector[e0], o_accumulators[qi, d][e0]),
                        ("v_dual_mul_f32", o_accumulators[qi, d][e1], v_sv_vector[e1], o_accumulators[qi, d][e1]),
                    )

            for word in range(4):
                pack_bf16x2_rne(
                    kernel, v_out[word], o_accumulators[qi, d][word * 2], o_accumulators[qi, d][word * 2 + 1], v_b0, v_b1
                )

            if configuration.out_tiled:
                store_pointer = s_o
                store_offset = (d // 2) * 8192 + (d & 1) * 32 + qi * 1024
            elif configuration.out_bshd:
                store_pointer = s_o_high if qi else s_o
                store_offset = d * 32
            else:
                store_pointer = s_o
                store_offset = qi * 16 * o_row_bytes + d * 32

            if configuration.tail_q:
                with kernel.if_lane_lt_u32(v_global_row[qi], s_length_q):
                    kernel.global_store_b128(v_o_offset, v_out, store_pointer, offset=store_offset)
            else:
                kernel.global_store_b128(v_o_offset, v_out, store_pointer, offset=store_offset)

    kernel.wait_storecnt(0)
    return kernel
