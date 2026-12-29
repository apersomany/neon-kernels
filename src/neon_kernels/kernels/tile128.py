from __future__ import annotations

from ..isa import Kernel


def build_tile128_pack_kernel(tile_bytes: int, unpack: bool = False) -> Kernel:
    """
    Pack/unpack [Rows, K] <-> LayoutTile128<tile_bytes> (64 or 128 B).
    Each 256-thread workgroup handles 64 rows x 256 B (16 lanes/row x 16 rows/step x 4 pipelined steps),
    spreading reads across full 256 B L2 channel stripes to avoid stride-512B L0/L2 aliasing.
    Requires k_bytes % 16 == 0 (caller pads odd byte widths).
    """
    if tile_bytes not in (64, 128):
        raise ValueError(f"tile_bytes must be 64 or 128, got {tile_bytes}")
    tile_shift = 13 if tile_bytes == 64 else 14
    tile_column_shift = 6 if tile_bytes == 64 else 7
    tile_mask = tile_bytes - 1

    name = f"neon_tile128_{'unpack' if unpack else 'pack'}_b{tile_bytes}"
    kernel = Kernel(
        name=name,
        arguments=[
            ("source", "ptr"),
            ("destination", "ptr"),
            ("rows", "i32"),
            ("k_bytes", "i32"),
            ("padded_k_bytes", "i32"),
        ],
        workgroup_size=256,
        enable_tgid_y=True,
        maximum_vgprs=64,
    )
    s_source, s_destination, s_rows, s_k_bytes, s_padded_k = kernel.load_arguments(
        "source", "destination", "rows", "k_bytes", "padded_k_bytes"
    )

    # tgid_x spans 256 B column groups (spreading adjacent WGs across L2 channels); tgid_y spans 64-row bands
    s_column_group = kernel.s_tgid_x
    s_row_band = kernel.s_tgid_y
    s_br = kernel.allocate_sgpr(1)
    s_row_half = kernel.allocate_sgpr(1)
    s_tiles_k = kernel.allocate_sgpr(1)
    s_base_column = kernel.allocate_sgpr(1)
    s_base_row = kernel.allocate_sgpr(1)
    kernel.s_lshr_b32(s_br, s_row_band, 1)
    kernel.s_and_b32(s_row_half, s_row_band, 1)
    kernel.s_lshr_b32(s_tiles_k, s_padded_k, tile_column_shift)
    kernel.s_lshl_b32(s_base_column, s_column_group, 8)
    kernel.s_lshl_b32(s_base_row, s_row_band, 6)

    with kernel.sgprs(2, align=2) as s_tile_base:
        with kernel.sgprs(1) as s_tk0:
            kernel.s_lshr_b32(s_tk0, s_base_column, tile_column_shift)
            kernel.s_mul_i32(s_tile_base[0], s_br, s_tiles_k)
            kernel.s_add_u32(s_tile_base[0], s_tile_base[0], s_tk0)
            kernel.s_mov_b32(s_tile_base[1], 0)
            kernel.s_lshl_b64(s_tile_base, s_tile_base, tile_shift)
        kernel.s_add64(s_source if unpack else s_destination, s_tile_base)

    kernel.s_mad_pointer(s_destination if unpack else s_source, s_base_row, s_k_bytes)

    v_local_row0 = kernel.allocate_vgpr(1)
    v_column_in_group = kernel.allocate_vgpr(1)
    v_column_bytes = kernel.allocate_vgpr(1)
    v_tile_offset = kernel.allocate_vgpr(1)
    v_flat_offset = kernel.allocate_vgpr(1)
    v_data = [kernel.allocate_vgpr(4, align=4) for _ in range(4)]

    kernel.v_lshrrev_b32(v_local_row0, 4, kernel.v_tid)
    kernel.v_and_b32(v_column_in_group, 15, kernel.v_tid)
    kernel.v_lshlrev_b32(v_column_in_group, 4, v_column_in_group)
    kernel.v_add_u32(v_column_bytes, s_base_column, v_column_in_group)

    with kernel.vgprs(2) as v_scratch:
        kernel.v_lshrrev_b32(v_scratch[0], tile_column_shift, v_column_in_group)
        kernel.v_lshlrev_b32(v_tile_offset, tile_shift, v_scratch[0])
        kernel.v_and_b32(v_scratch[0], tile_mask, v_column_in_group)
        kernel.v_lshl_or_b32(v_scratch[1], s_row_half, 6, v_local_row0)
        kernel.v_lshlrev_b32(v_scratch[1], tile_column_shift, v_scratch[1])
        kernel.v_add_u32(v_tile_offset, v_tile_offset, v_scratch[1])
        kernel.v_add_u32(v_tile_offset, v_tile_offset, v_scratch[0])

    kernel.v_mul_lo_u32(v_flat_offset, v_local_row0, s_k_bytes)
    kernel.v_add_u32(v_flat_offset, v_flat_offset, v_column_bytes)

    s_flat_step = kernel.allocate_sgpr(1)
    kernel.s_lshl_b32(s_flat_step, s_k_bytes, 4)

    s_column_in_data = kernel.allocate_sgpr(1)
    s_column_in_tile = kernel.allocate_sgpr(1)
    s_row_valid = kernel.allocate_sgpr(4)
    s_exec_save = kernel.allocate_sgpr(1)
    kernel.v_cmp_lt_u32_e64(s_column_in_data, v_column_bytes, s_k_bytes)
    kernel.v_cmp_lt_u32_e64(s_column_in_tile, v_column_bytes, s_padded_k)

    with kernel.vgprs(1) as v_row:
        kernel.v_add_u32(v_row, s_base_row, v_local_row0)
        for step in range(4):
            if step > 0:
                kernel.v_add_u32(v_row, 16, v_row)
            kernel.v_cmp_lt_u32_e64(s_row_valid[step], v_row, s_rows)
            kernel.s_and_b32(s_row_valid[step], s_row_valid[step], s_column_in_data)

    tile_row_step = 16 * tile_bytes
    if unpack:
        with kernel.exec_mask(s_column_in_tile, s_exec_save):
            for step in range(4):
                kernel.global_load_b128(v_data[step], v_tile_offset, s_source, offset=step * tile_row_step)
        kernel.wait_loadcnt(0)
        for step in range(4):
            with kernel.exec_mask(s_row_valid[step], s_exec_save):
                kernel.global_store_b128(v_flat_offset, v_data[step], s_destination)
            if step < 3:
                kernel.v_add_u32(v_flat_offset, s_flat_step, v_flat_offset)
    else:
        for step in range(4):
            for word in range(4):
                kernel.v_mov_b32(v_data[step][word], 0)
            with kernel.exec_mask(s_row_valid[step], s_exec_save):
                kernel.global_load_b128(v_data[step], v_flat_offset, s_source)
            if step < 3:
                kernel.v_add_u32(v_flat_offset, s_flat_step, v_flat_offset)
        kernel.wait_loadcnt(0)
        with kernel.exec_mask(s_column_in_tile, s_exec_save):
            for step in range(4):
                kernel.global_store_b128(v_tile_offset, v_data[step], s_destination, offset=step * tile_row_step)

    kernel.wait_storecnt(0)
    return kernel
