from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..isa import Kernel, Register
from ..isa.encode import EXEC_LO
from ..isa.primitives import (
    GELU_KAPPA,
    GELU_SCALE,
    LOG2_E,
    dpp_quad_transpose_i8x4,
    fast_gelu_tanh_x2,
    fast_silu_x2,
    hadamard_64_wmma_row_x2,
    initialize_dpp_quad_transpose_selectors,
    pack_fp8_e4m3_x4,
    quantize_i8_x4,
)


@dataclass(frozen=True)
class GemmConfiguration:
    dtype: Literal["bf16", "int8", "fp8"]
    a_layout: Literal["tile128", "flat"] = "tile128"
    output_layout: Literal["tile128", "flat"] = "flat"
    output_dtype: Literal["bf16", "int8", "fp8_hadamard64"] = "bf16"
    scale_mode: Literal["none", "row_col", "scalar_col"] = "none"
    bias: bool = False
    activation: Literal["none", "gelu", "silu"] = "none"
    residual_gate: bool = False
    group_n: bool = False
    bounds_check: bool = False

    @property
    def block_k_bytes(self) -> int:
        return 64 if self.dtype == "bf16" else 128

    @property
    def element_bytes(self) -> int:
        return 2 if self.dtype == "bf16" else 1

    @property
    def output_element_bytes(self) -> int:
        return 2 if self.output_dtype == "bf16" else 1

    @property
    def output_tile_bytes(self) -> int:
        return 64 if self.output_dtype == "bf16" else 128

    @property
    def double_buffered(self) -> bool:
        return self.block_k_bytes == 64

    @property
    def kernel_name(self) -> str:
        parts = [
            "neon_gemm",
            self.dtype,
            self.a_layout,
            self.output_layout,
            self.output_dtype,
            self.scale_mode,
        ]
        if self.bias:
            parts.append("bias")
        if self.activation != "none":
            parts.append(self.activation)
        if self.residual_gate:
            parts.append("residual_gate")
        if self.group_n:
            parts.append("gn")
        if self.bounds_check:
            parts.append("oob")
        return "_".join(parts)


def _swizzle_lds_address(
    kernel: Kernel,
    destination: Register,
    row: Register,
    chunk: Register,
    block_k_bytes: int,
    temporary: Register,
) -> None:
    if block_k_bytes == 64:
        kernel.v_lshrrev_b32(temporary, 1, row)
        kernel.v_and_b32(temporary, 3, temporary)
        kernel.v_xor_b32(temporary, temporary, chunk)
        kernel.v_lshl_or_b32(destination, row, 2, temporary)
    else:
        kernel.v_and_b32(temporary, 7, row)
        kernel.v_xor_b32(temporary, temporary, chunk)
        kernel.v_lshl_or_b32(destination, row, 3, temporary)
    kernel.v_lshlrev_b32(destination, 4, destination)


def _emit_store_row_quad_u32(
    kernel: Kernel,
    configuration: GemmConfiguration,
    s_c: Register,
    s_block_m: Register,
    s_block_n_bytes: Register,
    s_n_bytes: Register,
    s_m: Register,
    v_local_row: Register,
    v_local_column_bytes: Register,
    values: list[Register],
    row_delta: int,
    column_step_bytes: int,
    temporary0: Register,
    temporary1: Register,
) -> None:
    """Store 4 packed u32 values for j = 0..3 of a single output row, hoisting row address math."""
    if configuration.output_layout == "tile128":
        if row_delta:
            kernel.v_add_u32(temporary0, row_delta, v_local_row)
        else:
            kernel.v_mov_b32(temporary0, v_local_row)
        if configuration.output_tile_bytes == 128:
            # s_c is pre-advanced to this (bm, bn) 16 KiB tile; all 4 j-stores sit inside 128 B
            kernel.v_lshl_or_b32(temporary0, temporary0, 7, v_local_column_bytes)
            for j in range(4):
                kernel.global_store_b32(temporary0, values[j], s_c, offset=j * 16)
        else:
            # s_c is pre-advanced to this (bm, bn*4) 32 KiB group; v_local_column_bytes holds wave_n*16384 + lane_col
            kernel.v_lshlrev_b32(temporary0, 6, temporary0)
            kernel.v_add_u32(temporary0, temporary0, v_local_column_bytes)
            for j, store_offset in enumerate((0, 32, 8192, 8224)):
                kernel.global_store_b32(temporary0, values[j], s_c, offset=store_offset)
        return

    # Flat row-major output: s_c is pre-advanced by s_block_m * s_n_bytes (64-bit) so offsets stay small
    if row_delta:
        kernel.v_add_u32(temporary0, row_delta, v_local_row)
    else:
        kernel.v_mov_b32(temporary0, v_local_row)
    kernel.v_add_u32(temporary1, s_block_n_bytes, v_local_column_bytes)

    if not configuration.bounds_check:
        kernel.v_mul_lo_u32(temporary0, temporary0, s_n_bytes)
        kernel.v_add_u32(temporary0, temporary0, temporary1)
        for j in range(4):
            kernel.global_store_b32(temporary0, values[j], s_c, offset=j * column_step_bytes)
        return

    with kernel.sgprs(3) as s_mask, kernel.vgprs(1) as v_global_row:
        kernel.v_add_u32(v_global_row, s_block_m, temporary0)
        kernel.v_cmp_lt_u32_e64(s_mask[0], v_global_row, s_m)
        kernel.v_mul_lo_u32(temporary0, temporary0, s_n_bytes)
        kernel.v_add_u32(temporary0, temporary0, temporary1)
        for j in range(4):
            if j:
                kernel.v_add_u32(temporary1, column_step_bytes, temporary1)
            kernel.v_cmp_lt_u32_e64(s_mask[1], temporary1, s_n_bytes)
            kernel.s_and_b32(s_mask[1], s_mask[0], s_mask[1])
            kernel.s_and_saveexec_b32(s_mask[2], s_mask[1])
            kernel.global_store_b32(temporary0, values[j], s_c, offset=j * column_step_bytes)
            kernel.s_mov_b32(EXEC_LO, s_mask[2])


def build_gemm_kernel(configuration: GemmConfiguration) -> Kernel:
    block_k_bytes = configuration.block_k_bytes
    double_buffered = configuration.double_buffered
    buffers = 2 if double_buffered else 1
    chunks_per_row = block_k_bytes // 16              # 4 or 8
    rows_per_step = 256 // chunks_per_row   # 64 or 32
    loads = 128 // rows_per_step            # 2 or 4
    tile_bytes = 128 * block_k_bytes                  # 8192 or 16384
    row_step_lds_bytes = 16 * block_k_bytes           # 1024 or 2048
    lds_total = 32768                       # 32 KiB -> 4 WGs/WGP (8 waves/SIMD)
    k_steps = block_k_bytes // 32                     # 2 (DB64) or 4 (SB128)

    arguments: list[tuple[str, str]] = [
        ("a", "ptr"),
        ("b", "ptr"),
        ("c", "ptr"),
    ]
    if configuration.scale_mode == "row_col":
        arguments.extend([("scale_a", "ptr"), ("scale_b", "ptr")])
    elif configuration.scale_mode == "scalar_col":
        arguments.extend([("scale_a", "f32"), ("scale_b", "ptr")])
    if configuration.output_dtype in ("int8", "fp8_hadamard64"):
        arguments.append(("inverse_scale_out", "f32"))
    if configuration.bias:
        arguments.append(("bias", "ptr"))
    if configuration.residual_gate:
        arguments.extend([("residual", "ptr"), ("gate", "ptr")])
    arguments.extend([("m", "i32"), ("n", "i32"), ("k", "i32"), ("grid_m", "i32"), ("grid_n", "i32")])

    kernel = Kernel(
        name=configuration.kernel_name,
        arguments=arguments,
        workgroup_size=256,
        lds_bytes=lds_total,
        enable_tgid_y=True,
        maximum_vgprs=192,
    )

    s_a = kernel.load_argument("a")
    s_b = kernel.load_argument("b")
    s_c = kernel.load_argument("c")
    s_scale_a = kernel.load_argument("scale_a") if configuration.scale_mode != "none" else None
    s_scale_b = kernel.load_argument("scale_b") if configuration.scale_mode != "none" else None
    s_inverse_scale_out = (
        kernel.load_argument("inverse_scale_out")
        if configuration.output_dtype in ("int8", "fp8_hadamard64")
        else None
    )
    s_bias = kernel.load_argument("bias") if configuration.bias else None
    s_residual = kernel.load_argument("residual") if configuration.residual_gate else None
    s_gate = kernel.load_argument("gate") if configuration.residual_gate else None
    s_m = kernel.load_argument("m")
    s_n = kernel.load_argument("n")
    s_k = kernel.load_argument("k")
    s_grid_m = kernel.load_argument("grid_m")
    s_grid_n = kernel.load_argument("grid_n")
    kernel.wait_kmcnt(0)

    # Division-free GROUP=4 L2 swizzle via 2D launch grid
    s_bm = kernel.allocate_sgpr(1)
    s_bn = kernel.allocate_sgpr(1)
    exit_label = kernel.new_label("exit")
    with kernel.sgprs(1) as s_lane4:
        kernel.s_and_b32(s_lane4, kernel.s_tgid_x, 3)
        if configuration.group_n:
            kernel.s_lshl_b32(s_bn, kernel.s_tgid_y, 2)
            kernel.s_or_b32(s_bn, s_bn, s_lane4)
            kernel.s_lshr_b32(s_bm, kernel.s_tgid_x, 2)
            kernel.s_cmp_lt_u32(s_bn, s_grid_n)
            kernel.s_cbranch_scc0(exit_label)
        else:
            kernel.s_lshl_b32(s_bm, kernel.s_tgid_y, 2)
            kernel.s_or_b32(s_bm, s_bm, s_lane4)
            kernel.s_lshr_b32(s_bn, kernel.s_tgid_x, 2)
            kernel.s_cmp_lt_u32(s_bm, s_grid_m)
            kernel.s_cbranch_scc0(exit_label)

    s_block_m = kernel.allocate_sgpr(1)
    s_block_n = kernel.allocate_sgpr(1)
    s_k_bytes = kernel.allocate_sgpr(1)
    s_nk = kernel.allocate_sgpr(1)
    kernel.s_lshl_b32(s_block_m, s_bm, 7)
    kernel.s_lshl_b32(s_block_n, s_bn, 7)
    if configuration.element_bytes == 2:
        kernel.s_lshl_b32(s_k_bytes, s_k, 1)
    else:
        kernel.s_mov_b32(s_k_bytes, s_k)
    kernel.s_lshr_b32(s_nk, s_k_bytes, 6 if block_k_bytes == 64 else 7)

    # Build VBUFFER descriptors for A (tile128 or flat) and B (always tile128)
    s_resource_a = kernel.allocate_sgpr(4, align=4)
    s_resource_b = kernel.allocate_sgpr(4, align=4)
    with kernel.sgprs(2) as s_rows_bytes:
        kernel.s_mad_pointer(s_a, s_block_m, s_k_bytes)
        kernel.s_mad_pointer(s_b, s_block_n, s_k_bytes)
        if configuration.a_layout == "flat" and configuration.bounds_check:
            kernel.s_sub_u32(s_rows_bytes[0], s_m, s_block_m)
            kernel.s_min_u32(s_rows_bytes[0], s_rows_bytes[0], 128)
            kernel.s_mul_i32(s_rows_bytes[0], s_rows_bytes[0], s_k_bytes)
        else:
            kernel.s_lshl_b32(s_rows_bytes[0], s_k_bytes, 7)
        kernel.s_lshl_b32(s_rows_bytes[1], s_k_bytes, 7)
        kernel.make_vbuffer_resource(s_resource_a, s_a, s_rows_bytes[0])
        kernel.make_vbuffer_resource(s_resource_b, s_b, s_rows_bytes[1])

    # Precompute thread & wave addresses (zero address ALU inside hot K-loop)
    v_vector_offset_a = kernel.allocate_vgpr(1)
    v_vector_offset_b = kernel.allocate_vgpr(1)
    v_lds_write = kernel.allocate_vgpr(1)
    v_a_lds_read = [kernel.allocate_vgpr(1) for _ in range(k_steps)]
    v_b_lds_read = [kernel.allocate_vgpr(1) for _ in range(k_steps)]

    s_row_step_a = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_row_step_a, 4096) if configuration.a_layout == "tile128" else kernel.s_lshl_b32(
        s_row_step_a, s_k_bytes, 6 if rows_per_step == 64 else 5
    )

    with kernel.vgprs(7) as temporary:
        v_load_row, v_load_chunk, v_wave, v_lane, v_lane_row, v_lane_half, v_scratch = [
            temporary[x] for x in range(7)
        ]
        kernel.v_lshrrev_b32(v_load_row, 2 if chunks_per_row == 4 else 3, kernel.v_tid)
        kernel.v_and_b32(v_load_chunk, chunks_per_row - 1, kernel.v_tid)
        _swizzle_lds_address(kernel, v_lds_write, v_load_row, v_load_chunk, block_k_bytes, v_scratch)

        kernel.v_lshlrev_b32(v_vector_offset_b, 4, kernel.v_tid)
        if configuration.a_layout == "tile128":
            kernel.v_mov_b32(v_vector_offset_a, v_vector_offset_b)
        else:
            kernel.v_lshlrev_b32(v_scratch, 4, v_load_chunk)
            kernel.v_mul_lo_u32(v_vector_offset_a, v_load_row, s_k_bytes)
            kernel.v_add_u32(v_vector_offset_a, v_vector_offset_a, v_scratch)

        kernel.v_lshrrev_b32(v_wave, 5, kernel.v_tid)
        kernel.v_and_b32(v_lane, 31, kernel.v_tid)
        kernel.v_and_b32(v_lane_row, 15, v_lane)
        kernel.v_lshrrev_b32(v_lane_half, 4, v_lane)

        kernel.v_lshrrev_b32(v_load_row, 1, v_wave)
        kernel.v_lshl_or_b32(v_load_row, v_load_row, 5, v_lane_row)
        kernel.v_and_b32(v_load_chunk, 1, v_wave)
        kernel.v_lshl_or_b32(v_load_chunk, v_load_chunk, 6, v_lane_row)

        for kp in range(k_steps):
            if kp == 0:
                v_chunk = v_lane_half
            else:
                kernel.v_or_b32(v_wave, kp << 1, v_lane_half)
                v_chunk = v_wave
            _swizzle_lds_address(kernel, v_a_lds_read[kp], v_load_row, v_chunk, block_k_bytes, v_scratch)
            _swizzle_lds_address(kernel, v_b_lds_read[kp], v_load_chunk, v_chunk, block_k_bytes, v_scratch)

    # Permanent compute VGPRs (zero spills by construction)
    accumulators = kernel.allocate_vgpr_grid((2, 4), width=8, align=4)  # 64
    fragments_a = kernel.allocate_vgpr_grid((2, 2), width=4, align=4)   # 16
    fragments_b = kernel.allocate_vgpr_grid((2, 4), width=4, align=4)   # 32
    stage_a = [kernel.allocate_vgpr(4, align=4) for _ in range(loads)]  # 8 or 16
    stage_b = [kernel.allocate_vgpr(4, align=4) for _ in range(loads)]  # 8 or 16

    for i in range(2):
        for j in range(4):
            for element in range(8):
                kernel.v_mov_b32(accumulators[i, j][element], 0)

    s_scalar_offset_a = kernel.allocate_sgpr(1)
    s_scalar_offset_b = kernel.allocate_sgpr(1)
    s_t = kernel.allocate_sgpr(1)
    s_nk_minus_1 = kernel.allocate_sgpr(1)
    kernel.s_sub_u32(s_nk_minus_1, s_nk, 1)

    as_base = [buffer_index * tile_bytes for buffer_index in range(buffers)]
    bs_base = [(buffers + buffer_index) * tile_bytes for buffer_index in range(buffers)]
    tile_shift_a = (
        (13 if block_k_bytes == 64 else 14)
        if configuration.a_layout == "tile128"
        else (6 if block_k_bytes == 64 else 7)
    )
    tile_shift_b = 13 if block_k_bytes == 64 else 14

    def issue_a(s_tile_index: Register) -> None:
        kernel.s_lshl_b32(s_scalar_offset_a, s_tile_index, tile_shift_a)
        for load_index in range(loads):
            if configuration.a_layout == "tile128":
                kernel.buffer_load_b128(stage_a[load_index], v_vector_offset_a, s_resource_a, s_scalar_offset_a, offset=load_index * 4096)
            else:
                if load_index > 0:
                    kernel.s_add_u32(s_scalar_offset_a, s_scalar_offset_a, s_row_step_a)
                kernel.buffer_load_b128(stage_a[load_index], v_vector_offset_a, s_resource_a, s_scalar_offset_a)

    def issue_b(s_tile_index: Register) -> None:
        kernel.s_lshl_b32(s_scalar_offset_b, s_tile_index, tile_shift_b)
        for load_index in range(loads):
            kernel.buffer_load_b128(stage_b[load_index], v_vector_offset_b, s_resource_b, s_scalar_offset_b, offset=load_index * 4096)

    def store_staged(base_offset: int, staged: list[Register], base_wait: int) -> None:
        for load_index in range(loads):
            kernel.wait_loadcnt(base_wait + (loads - 1 - load_index))
            kernel.ds_store_b128(v_lds_write, staged[load_index], offset=base_offset + load_index * 4096)

    def load_fragments(buffer_index: int, kp: int, slot: int) -> None:
        kernel.ds_load_b128(fragments_a[slot, 0], v_a_lds_read[kp], offset=as_base[buffer_index])
        for j in range(4):
            kernel.ds_load_b128(fragments_b[slot, j], v_b_lds_read[kp], offset=bs_base[buffer_index] + j * row_step_lds_bytes)
        kernel.ds_load_b128(fragments_a[slot, 1], v_a_lds_read[kp], offset=as_base[buffer_index] + row_step_lds_bytes)

    def compute_half(slot: int, k_half: int, progressive_wait: bool = False) -> None:
        wmma = kernel.wmma_i8 if configuration.dtype == "int8" else kernel.wmma_fp8
        for i in range(2):
            for j in range(4):
                if progressive_wait and k_half == 0:
                    if i == 0:
                        kernel.wait_dscnt(10 - j)
                    elif j == 0:
                        kernel.wait_dscnt(6)
                wmma(
                    accumulators[i, j],
                    fragments_a[slot, i][k_half : k_half + 2],
                    fragments_b[slot, j][k_half : k_half + 2],
                )

    def compute_step(slot: int, progressive_wait: bool = False) -> None:
        if configuration.dtype == "bf16":
            for i in range(2):
                for j in range(4):
                    kernel.wmma_bf16(accumulators[i, j], fragments_a[slot, i], fragments_b[slot, j])
        else:
            # Outer k_half loop spaces dependent writes to the same accumulator by 8 WMMAs (zero RAW stalls)
            compute_half(slot, 0, progressive_wait=progressive_wait)
            compute_half(slot, 2, progressive_wait=False)

    # Prologue: load tile 0 into LDS[0]
    s_t_next = kernel.allocate_sgpr(1)
    kernel.s_mov_b32(s_t, 0)
    issue_a(s_t)
    issue_b(s_t)
    store_staged(as_base[0], stage_a, loads)
    store_staged(bs_base[0], stage_b, 0)

    if double_buffered:
        kernel.s_mov_b32(s_t_next, 1)
        with kernel.if_lt_u32(s_t_next, s_nk):
            issue_a(s_t_next)
            issue_b(s_t_next)
        kernel.lds_barrier()
        load_fragments(0, 0, 0)

        loop_label = kernel.place_label(kernel.new_label("kloop"))

        def emit_k_block(buffer_index: int) -> None:
            next_buffer = buffer_index ^ 1
            kernel.s_add_u32(s_t_next, s_t, 2)
            store_staged(as_base[next_buffer], stage_a, loads)
            store_staged(bs_base[next_buffer], stage_b, 0)
            with kernel.if_lt_u32(s_t_next, s_nk):
                issue_a(s_t_next)
                issue_b(s_t_next)
            load_fragments(buffer_index, 1, 1)
            kernel.wait_dscnt(10)
            compute_step(0)
            kernel.wait_dscnt(0)
            kernel.barrier_signal()
            compute_step(1)
            kernel.barrier_wait()
            load_fragments(next_buffer, 0, 0)
            kernel.s_add_u32(s_t, s_t, 1)

        emit_k_block(0)
        loop_done = kernel.new_label("kdone")
        kernel.s_cmp_lt_u32(s_t, s_nk)
        kernel.s_cbranch_scc0(loop_done)
        emit_k_block(1)
        kernel.s_cmp_lt_u32(s_t, s_nk)
        kernel.s_cbranch_scc1(loop_label)
        kernel.place_label(loop_done)
        kernel.wait_loadcnt(0)
        kernel.wait_dscnt(0)
    else:
        kernel.lds_barrier()
        last_tile_label = kernel.new_label("klast")
        kernel.s_cmp_lt_u32(s_t, s_nk_minus_1)
        kernel.s_cbranch_scc0(last_tile_label)

        kernel.s_mov_b32(s_t_next, 1)
        issue_a(s_t_next)
        issue_b(s_t_next)

        # Hot loop for t = 0 .. nk - 2: hides barrier #1 in k_half=0, LDS refill in k_half=2, and next global loads in barrier #2
        loop_label = kernel.place_label(kernel.new_label("kloop"))
        load_fragments(0, 0, 0)
        load_fragments(0, 1, 1)
        compute_step(0, progressive_wait=True)
        load_fragments(0, 2, 0)
        compute_step(1, progressive_wait=True)
        load_fragments(0, 3, 1)
        compute_step(0, progressive_wait=True)
        kernel.wait_dscnt(0)
        kernel.barrier_signal()
        compute_half(1, 0)
        kernel.barrier_wait()
        store_staged(as_base[0], stage_a, loads)
        store_staged(bs_base[0], stage_b, 0)
        compute_half(1, 2)
        kernel.wait_dscnt(0)
        kernel.barrier_signal()
        kernel.s_add_u32(s_t, s_t, 1)
        kernel.s_add_u32(s_t_next, s_t, 1)
        with kernel.if_lt_u32(s_t_next, s_nk):
            issue_a(s_t_next)
            issue_b(s_t_next)
        kernel.barrier_wait()
        kernel.s_cmp_lt_u32(s_t, s_nk_minus_1)
        kernel.s_cbranch_scc1(loop_label)

        # Final tile (t == nk - 1): compute directly from LDS[0] with zero wasted global loads or LDS stores
        kernel.place_label(last_tile_label)
        load_fragments(0, 0, 0)
        load_fragments(0, 1, 1)
        compute_step(0, progressive_wait=True)
        load_fragments(0, 2, 0)
        compute_step(1, progressive_wait=True)
        load_fragments(0, 3, 1)
        compute_step(0, progressive_wait=True)
        kernel.wait_dscnt(0)
        compute_step(1)

    # Free main-loop VGPRs so epilogue reuses them at zero peak VGPR cost
    kernel.free_vgpr(fragments_a)
    kernel.free_vgpr(fragments_b)
    for register in (*stage_a, *stage_b, v_vector_offset_a, v_vector_offset_b, v_lds_write, *v_a_lds_read, *v_b_lds_read):
        kernel.free_vgpr(register)

    v_wave = kernel.allocate_vgpr(1)
    v_lane = kernel.allocate_vgpr(1)
    v_lane_row = kernel.allocate_vgpr(1)
    v_lane_half = kernel.allocate_vgpr(1)
    v_wave_m = kernel.allocate_vgpr(1)
    v_wave_n = kernel.allocate_vgpr(1)
    kernel.v_lshrrev_b32(v_wave, 5, kernel.v_tid)
    kernel.v_and_b32(v_lane, 31, kernel.v_tid)
    kernel.v_and_b32(v_lane_row, 15, v_lane)
    kernel.v_lshrrev_b32(v_lane_half, 4, v_lane)
    kernel.v_lshrrev_b32(v_wave_m, 1, v_wave)
    kernel.v_and_b32(v_wave_n, 1, v_wave)

    v_local_row_base = kernel.allocate_vgpr(1)
    v_row0 = kernel.allocate_vgpr(1)
    v_column0 = kernel.allocate_vgpr(1)
    kernel.v_lshlrev_b32(v_local_row_base, 5, v_wave_m)
    kernel.v_lshl_or_b32(v_local_row_base, v_lane_half, 3, v_local_row_base)
    kernel.v_add_u32(v_row0, s_block_m, v_local_row_base)
    kernel.v_lshlrev_b32(v_column0, 6, v_wave_n)
    kernel.v_add_u32(v_column0, s_block_n, v_column0)
    kernel.v_add_u32(v_column0, v_column0, v_lane_row)

    s_m_minus_1 = kernel.allocate_sgpr(1) if configuration.bounds_check else None
    s_n_minus_1 = kernel.allocate_sgpr(1) if configuration.bounds_check else None
    if configuration.bounds_check:
        kernel.s_sub_u32(s_m_minus_1, s_m, 1)
        kernel.s_sub_u32(s_n_minus_1, s_n, 1)

    def emit_clamped_column_vector_load(load_instruction, destinations, s_pointer: Register, element_shift: int) -> None:
        with kernel.vgprs(1) as v_offset:
            if not configuration.bounds_check:
                kernel.v_lshlrev_b32(v_offset, element_shift, v_column0)
                for j in range(4):
                    load_instruction(destinations[j], v_offset, s_pointer, offset=j * (16 << element_shift))
            else:
                for j in range(4):
                    if j:
                        kernel.v_add_u32(v_offset, j * 16, v_column0)
                    else:
                        kernel.v_mov_b32(v_offset, v_column0)
                    kernel.v_cmp_gt_u32(s_n_minus_1, v_offset)
                    kernel.v_cndmask_b32(v_offset, s_n_minus_1, v_offset)
                    kernel.v_lshlrev_b32(v_offset, element_shift, v_offset)
                    load_instruction(destinations[j], v_offset, s_pointer, offset=0)

    # Issue scale loads BEFORE INT32->F32 conversion so conversions overlap memory latency
    v_column_scales = kernel.allocate_vgpr(4, align=4) if configuration.scale_mode != "none" else None
    v_row_scales = (
        kernel.allocate_vgpr_grid((2,), width=8, align=4) if configuration.scale_mode == "row_col" else None
    )
    if configuration.scale_mode != "none":
        emit_clamped_column_vector_load(kernel.global_load_b32, v_column_scales, s_scale_b, element_shift=2)
        if configuration.scale_mode == "row_col":
            with kernel.vgprs(1) as v_offset:
                if not configuration.bounds_check:
                    kernel.v_lshlrev_b32(v_offset, 2, v_row0)
                    for i in range(2):
                        kernel.global_load_b128(v_row_scales[i][0:4], v_offset, s_scale_a, offset=i * 64)
                        kernel.global_load_b128(v_row_scales[i][4:8], v_offset, s_scale_a, offset=i * 64 + 16)
                else:
                    for i in range(2):
                        for element in range(8):
                            row_offset = i * 16 + element
                            if row_offset:
                                kernel.v_add_u32(v_offset, row_offset, v_row0)
                            else:
                                kernel.v_mov_b32(v_offset, v_row0)
                            kernel.v_cmp_gt_u32(s_m_minus_1, v_offset)
                            kernel.v_cndmask_b32(v_offset, s_m_minus_1, v_offset)
                            kernel.v_lshlrev_b32(v_offset, 2, v_offset)
                            kernel.global_load_b32(v_row_scales[i][element], v_offset, s_scale_a, offset=0)

    if configuration.dtype == "int8":
        for i in range(2):
            for j in range(4):
                for element in range(8):
                    kernel.v_cvt_f32_i32(accumulators[i, j][element], accumulators[i, j][element])

    if configuration.scale_mode != "none":
        kernel.wait_loadcnt(0)
        with kernel.vgprs(2, align=2) as v_column_pair:
            if configuration.scale_mode == "scalar_col":
                for j in range(4):
                    kernel.v_mul_f32(v_column_scales[j], s_scale_a, v_column_scales[j])
            for j in range(4):
                kernel.v_mov_b32(v_column_pair[0], v_column_scales[j])
                kernel.v_mov_b32(v_column_pair[1], v_column_scales[j])
                for i in range(2):
                    for p in range(4):
                        e0, e1 = p * 2, p * 2 + 1
                        if configuration.scale_mode == "row_col":
                            kernel.dual(
                                ("v_dual_mul_f32", accumulators[i, j][e0], v_row_scales[i][e0], accumulators[i, j][e0]),
                                ("v_dual_mul_f32", accumulators[i, j][e1], v_row_scales[i][e1], accumulators[i, j][e1]),
                            )
                        kernel.dual(
                            ("v_dual_mul_f32", accumulators[i, j][e0], v_column_pair[0], accumulators[i, j][e0]),
                            ("v_dual_mul_f32", accumulators[i, j][e1], v_column_pair[1], accumulators[i, j][e1]),
                        )
        kernel.free_vgpr(v_column_scales)
        if v_row_scales is not None:
            kernel.free_vgpr(v_row_scales)

    if configuration.bias:
        with kernel.vgprs(4) as v_bias, kernel.vgprs(2, align=2) as v_pair:
            emit_clamped_column_vector_load(kernel.global_load_u16, v_bias, s_bias, element_shift=1)
            kernel.wait_loadcnt(0)
            for j in range(4):
                kernel.v_lshlrev_b32(v_bias[j], 16, v_bias[j])
                kernel.v_mov_b32(v_pair[0], v_bias[j])
                kernel.v_mov_b32(v_pair[1], v_bias[j])
                for i in range(2):
                    for p in range(4):
                        e0, e1 = p * 2, p * 2 + 1
                        kernel.dual(
                            ("v_dual_add_f32", accumulators[i, j][e0], v_pair[0], accumulators[i, j][e0]),
                            ("v_dual_add_f32", accumulators[i, j][e1], v_pair[1], accumulators[i, j][e1]),
                        )

    if configuration.activation != "none":
        with kernel.vgprs(3, align=2) as v_scratch, kernel.sgprs(3) as s_constants:
            s_clamp_low, s_scale, s_kappa = s_constants[0], s_constants[1], s_constants[2]
            v_clamp_high = v_scratch[2]
            kernel.s_mov_b32(s_clamp_low, -80.0)
            kernel.v_mov_b32(v_clamp_high, 80.0)
            if configuration.activation == "gelu":
                kernel.s_mov_b32(s_scale, GELU_SCALE)
                kernel.s_mov_b32(s_kappa, GELU_KAPPA)
            else:
                kernel.s_mov_b32(s_scale, -LOG2_E)
            for i in range(2):
                for j in range(4):
                    for p in range(4):
                        a0, a1 = accumulators[i, j][2 * p], accumulators[i, j][2 * p + 1]
                        if configuration.activation == "gelu":
                            fast_gelu_tanh_x2(
                                kernel,
                                a0,
                                a1,
                                v_scratch[0],
                                v_scratch[1],
                                s_kappa=s_kappa,
                                s_scale=s_scale,
                                s_clamp_low=s_clamp_low,
                                v_clamp_high=v_clamp_high,
                            )
                        else:
                            fast_silu_x2(
                                kernel,
                                a0,
                                a1,
                                v_scratch[0],
                                v_scratch[1],
                                s_scale=s_scale,
                                s_clamp_low=s_clamp_low,
                                v_clamp_high=v_clamp_high,
                            )

    if configuration.residual_gate:
        kernel.s_mad_pointer(s_residual, s_block_m, s_n, shift=1)
        with kernel.vgprs(4) as v_gate_column, kernel.vgprs(16) as v_residual, kernel.vgprs(2) as v_offset:
            skip_gate = kernel.new_label("no_gate")
            done_gate = kernel.new_label("done_gate")
            with kernel.sgprs(1) as s_gate_any:
                kernel.s_or_b32(s_gate_any, s_gate[0], s_gate[1])
                kernel.s_cmp_eq_u32(s_gate_any, 0)
                kernel.s_cbranch_scc1(skip_gate)
            emit_clamped_column_vector_load(kernel.global_load_u16, v_gate_column, s_gate, element_shift=1)
            kernel.wait_loadcnt(0)
            for j in range(4):
                kernel.v_lshlrev_b32(v_gate_column[j], 16, v_gate_column[j])
            kernel.s_branch(done_gate)
            kernel.place_label(skip_gate)
            for j in range(4):
                kernel.v_mov_b32(v_gate_column[j], 1.0)
            kernel.place_label(done_gate)

            s_remaining_m_minus_1 = kernel.allocate_sgpr(1) if configuration.bounds_check else None
            if configuration.bounds_check:
                kernel.s_sub_u32(s_remaining_m_minus_1, s_m_minus_1, s_block_m)

            # Batch 4 rows (16 loads) per wait to hide residual global memory latency (4 waits instead of 16)
            for i in range(2):
                for group in (0, 4):
                    for step in range(4):
                        row_offset = i * 16 + group + step
                        if row_offset:
                            kernel.v_add_u32(v_offset[0], row_offset, v_local_row_base)
                        else:
                            kernel.v_mov_b32(v_offset[0], v_local_row_base)
                        if configuration.bounds_check:
                            kernel.v_cmp_gt_u32(s_remaining_m_minus_1, v_offset[0])
                            kernel.v_cndmask_b32(v_offset[0], s_remaining_m_minus_1, v_offset[0])
                        kernel.v_mul_lo_u32(v_offset[0], v_offset[0], s_n)
                        if not configuration.bounds_check:
                            kernel.v_add_u32(v_offset[0], v_offset[0], v_column0)
                            kernel.v_lshlrev_b32(v_offset[0], 1, v_offset[0])
                            for j in range(4):
                                kernel.global_load_u16(v_residual[step * 4 + j], v_offset[0], s_residual, offset=j * 32)
                        else:
                            for j in range(4):
                                if j:
                                    kernel.v_add_u32(v_offset[1], j * 16, v_column0)
                                else:
                                    kernel.v_mov_b32(v_offset[1], v_column0)
                                kernel.v_cmp_gt_u32(s_n_minus_1, v_offset[1])
                                kernel.v_cndmask_b32(v_offset[1], s_n_minus_1, v_offset[1])
                                kernel.v_add_u32(v_offset[1], v_offset[0], v_offset[1])
                                kernel.v_lshlrev_b32(v_offset[1], 1, v_offset[1])
                                kernel.global_load_u16(v_residual[step * 4 + j], v_offset[1], s_residual, offset=0)
                    kernel.wait_loadcnt(0)
                    for step in range(4):
                        element = group + step
                        for j in range(4):
                            slot = step * 4 + j
                            kernel.v_lshlrev_b32(v_residual[slot], 16, v_residual[slot])
                            kernel.v_fma_f32(
                                accumulators[i, j][element],
                                v_gate_column[j],
                                accumulators[i, j][element],
                                v_residual[slot],
                            )
            if s_remaining_m_minus_1 is not None:
                kernel.free_sgpr(s_remaining_m_minus_1)

    # Output formatting & zero-LDS DPP packed stores
    s_n_bytes = kernel.allocate_sgpr(1)
    s_block_n_bytes = kernel.allocate_sgpr(1)
    if configuration.output_element_bytes == 2:
        kernel.s_lshl_b32(s_n_bytes, s_n, 1)
        kernel.s_lshl_b32(s_block_n_bytes, s_block_n, 1)
    else:
        kernel.s_mov_b32(s_n_bytes, s_n)
        kernel.s_mov_b32(s_block_n_bytes, s_block_n)

    if configuration.output_layout == "tile128":
        # Each (bm, bn) covers 128 x 128 elements: 4 x 8 KiB = 32 KiB for BF16, 1 x 16 KiB = 16 KiB for 1-byte
        block_stride_shift = 15 if configuration.output_tile_bytes == 64 else 14
        kernel.s_mad_pointer(s_c, s_bm, s_grid_n, shift=block_stride_shift)
        kernel.s_mad_pointer(s_c, s_bn, 1 << block_stride_shift)
    else:
        kernel.s_mad_pointer(s_c, s_block_m, s_n_bytes)

    if configuration.output_dtype == "bf16":
        with kernel.vgprs(12) as v_scratch:
            v_odd, v_local_row0, v_local_column0, v_v0, v_v1, v_received, v_t0, v_t1 = [v_scratch[x] for x in range(8)]
            v_packed = [v_scratch[8 + j] for j in range(4)]
            kernel.v_and_b32(v_odd, 1, v_lane)
            kernel.v_add_u32(v_local_row0, v_local_row_base, v_odd)
            kernel.v_and_b32(v_local_column0, 14, v_lane)
            kernel.v_lshlrev_b32(v_local_column0, 1, v_local_column0)
            wave_column_stride = 16384 if configuration.output_layout == "tile128" else 128
            kernel.v_mad_u32_u24(v_local_column0, v_wave_n, wave_column_stride, v_local_column0)
            kernel.v_cmp_eq_u32(0, v_odd)

            for i in range(2):
                for p in range(4):
                    for j in range(4):
                        a0 = accumulators[i, j][2 * p]
                        a1 = accumulators[i, j][2 * p + 1]
                        kernel.v_bfe_u32(v_t0, a0, 16, 1)
                        kernel.v_bfe_u32(v_t1, a1, 16, 1)
                        kernel.v_add3_u32(v_v0, a0, v_t0, 0x7FFF)
                        kernel.v_add3_u32(v_v1, a1, v_t1, 0x7FFF)
                        # Even lanes send v1, odd lanes send v0 across quad_perm:[1,0,3,2] (0xB1)
                        kernel.v_cndmask_b32(v_t0, v_v0, v_v1)
                        kernel.v_mov_b32_dpp(v_received, v_t0, dpp_control=0xB1)
                        kernel.v_cndmask_b32(v_t0, v_received, v_v0)
                        kernel.v_cndmask_b32(v_t1, v_v1, v_received)
                        kernel.v_perm_b32(v_packed[j], v_t1, v_t0, 0x07060302)
                    _emit_store_row_quad_u32(
                        kernel,
                        configuration,
                        s_c,
                        s_block_m,
                        s_block_n_bytes,
                        s_n_bytes,
                        s_m,
                        v_local_row0,
                        v_local_column0,
                        v_packed,
                        i * 16 + 2 * p,
                        32,
                        v_t0,
                        v_t1,
                    )
    else:
        # Shared byte-output epilogue for int8 and fp8_hadamard64
        with kernel.vgprs(4, align=4) as v_h64_scratch, kernel.vgprs(11) as v_scratch, kernel.sgprs(1) as s_clamp_low:
            v_t0, v_t1, v_extra0, v_extra1 = v_h64_scratch[0], v_h64_scratch[1], v_h64_scratch[2], v_h64_scratch[3]
            v_q, v_selector1, v_selector2, v_local_row0, v_local_column0, v_packed, v_clamp_high = [
                v_scratch[x] for x in range(7)
            ]
            v_transposed = [v_scratch[7 + j] for j in range(4)]
            kernel.v_and_b32(v_q, 3, v_lane)
            initialize_dpp_quad_transpose_selectors(kernel, v_q, v_selector1, v_selector2, v_t0)
            kernel.v_add_u32(v_local_row0, v_local_row_base, v_q)
            kernel.v_and_b32(v_local_column0, 12, v_lane)
            kernel.v_mad_u32_u24(v_local_column0, v_wave_n, 64, v_local_column0)

            v_inverse_pair = kernel.allocate_vgpr(2, align=2) if configuration.output_dtype == "fp8_hadamard64" else None
            if v_inverse_pair is not None:
                kernel.v_mov_b32(v_inverse_pair[0], s_inverse_scale_out)
                kernel.v_mov_b32(v_inverse_pair[1], s_inverse_scale_out)
                kernel.s_mov_b32(s_clamp_low, -448.0)
                kernel.v_mov_b32(v_clamp_high, 448.0)

            for i in range(2):
                for g in range(2):
                    if configuration.output_dtype == "fp8_hadamard64":
                        for pair in range(2):
                            e0, e1 = g * 4 + pair * 2, g * 4 + pair * 2 + 1
                            row0 = [accumulators[i, j][e0] for j in range(4)]
                            row1 = [accumulators[i, j][e1] for j in range(4)]
                            hadamard_64_wmma_row_x2(kernel, row0, row1, v_t0, v_t1, v_extra0, v_extra1)
                            for j in range(4):
                                kernel.dual(
                                    ("v_dual_mul_f32", row0[j], v_inverse_pair[0], row0[j]),
                                    ("v_dual_mul_f32", row1[j], v_inverse_pair[1], row1[j]),
                                )

                    for j in range(4):
                        values = [accumulators[i, j][g * 4 + r] for r in range(4)]
                        if configuration.output_dtype == "int8":
                            for value in values:
                                kernel.v_mul_f32(value, s_inverse_scale_out, value)
                            quantize_i8_x4(kernel, v_packed, values, v_t0)
                        else:
                            pack_fp8_e4m3_x4(
                                kernel,
                                v_packed,
                                values[0],
                                values[1],
                                values[2],
                                values[3],
                                s_clamp_low=s_clamp_low,
                                v_clamp_high=v_clamp_high,
                            )
                        dpp_quad_transpose_i8x4(kernel, v_transposed[j], v_packed, v_selector1, v_selector2, v_t0)

                    _emit_store_row_quad_u32(
                        kernel,
                        configuration,
                        s_c,
                        s_block_m,
                        s_block_n_bytes,
                        s_n_bytes,
                        s_m,
                        v_local_row0,
                        v_local_column0,
                        v_transposed,
                        i * 16 + g * 4,
                        16,
                        v_t0,
                        v_t1,
                    )

            if v_inverse_pair is not None:
                kernel.free_vgpr(v_inverse_pair)

    kernel.wait_storecnt(0)
    kernel.place_label(exit_label)
    return kernel
