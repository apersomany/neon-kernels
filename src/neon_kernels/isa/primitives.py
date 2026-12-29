from __future__ import annotations

import math
from typing import Sequence

from .dsl import Kernel
from .encode import EXEC_LO, Register, VCC_LO

LOG2_E = 1.4426950408889634
TWO_LOG2_E = 2.0 * LOG2_E
GELU_BETA = math.sqrt(2.0 / math.pi)
GELU_KAPPA = 0.044715
GELU_SCALE = -GELU_BETA * TWO_LOG2_E


def unpack_bf16x2(
    kernel: Kernel,
    destination_low: Register,
    destination_high: Register,
    packed_word: Register,
) -> None:
    """Unpack two packed BF16 values from a 32-bit word into two FP32 VGPRs."""
    kernel.v_lshlrev_b32(destination_low, 16, packed_word)
    kernel.v_and_b32(destination_high, 0xFFFF0000, packed_word)


def pack_bf16x2_rne(
    kernel: Kernel,
    destination: Register,
    low_f32: Register,
    high_f32: Register,
    temporary_low: Register,
    temporary_high: Register,
) -> None:
    kernel.v_bfe_u32(temporary_low, low_f32, 16, 1)
    kernel.v_bfe_u32(temporary_high, high_f32, 16, 1)
    kernel.v_add3_u32(temporary_low, low_f32, temporary_low, 0x7FFF)
    kernel.v_add3_u32(temporary_high, high_f32, temporary_high, 0x7FFF)
    kernel.v_perm_b32(destination, temporary_high, temporary_low, 0x07060302)


def _emit_sigmoid_gate_x2(
    kernel: Kernel,
    value0: Register,
    value1: Register,
    scratch0: Register,
    scratch1: Register,
    *,
    s_clamp_low: Register | None = None,
    v_clamp_high: Register | None = None,
) -> None:
    """Shared clamp -> exp2 -> 1/(1+exp2) -> mul tail for fast tanh-GeLU and SiLU."""
    if s_clamp_low is not None and v_clamp_high is not None:
        kernel.v_med3_f32(scratch0, s_clamp_low, scratch0, v_clamp_high)
        kernel.v_med3_f32(scratch1, s_clamp_low, scratch1, v_clamp_high)
    else:
        kernel.v_min_num_f32(scratch0, 80.0, scratch0)
        kernel.v_min_num_f32(scratch1, 80.0, scratch1)
        kernel.v_max_num_f32(scratch0, -80.0, scratch0)
        kernel.v_max_num_f32(scratch1, -80.0, scratch1)
    kernel.v_exp_f32(scratch0, scratch0)
    kernel.v_exp_f32(scratch1, scratch1)
    kernel.dual(("v_dual_add_f32", scratch0, 1.0, scratch0), ("v_dual_add_f32", scratch1, 1.0, scratch1))
    kernel.v_rcp_f32(scratch0, scratch0)
    kernel.v_rcp_f32(scratch1, scratch1)
    kernel.dual(("v_dual_mul_f32", value0, value0, scratch0), ("v_dual_mul_f32", value1, value1, scratch1))


def fast_gelu_tanh_x2(
    kernel: Kernel,
    value0: Register,
    value1: Register,
    scratch0: Register,
    scratch1: Register,
    *,
    s_kappa: Register | None = None,
    s_scale: Register | None = None,
    s_clamp_low: Register | None = None,
    v_clamp_high: Register | None = None,
) -> None:
    """2-way pipelined + VOPD fast tanh-GeLU on an (even, odd) register pair."""
    kernel.dual(("v_dual_mul_f32", scratch0, value0, value0), ("v_dual_mul_f32", scratch1, value1, value1))
    kernel.dual(("v_dual_mul_f32", scratch0, scratch0, value0), ("v_dual_mul_f32", scratch1, scratch1, value1))
    kappa = GELU_KAPPA if s_kappa is None else s_kappa
    kernel.v_fma_f32(scratch0, kappa, scratch0, value0)
    kernel.v_fma_f32(scratch1, kappa, scratch1, value1)
    if s_scale is not None:
        kernel.dual(("v_dual_mul_f32", scratch0, s_scale, scratch0), ("v_dual_mul_f32", scratch1, s_scale, scratch1))
    else:
        kernel.v_mul_f32(scratch0, GELU_SCALE, scratch0)
        kernel.v_mul_f32(scratch1, GELU_SCALE, scratch1)
    _emit_sigmoid_gate_x2(
        kernel, value0, value1, scratch0, scratch1, s_clamp_low=s_clamp_low, v_clamp_high=v_clamp_high
    )


def fast_silu_x2(
    kernel: Kernel,
    value0: Register,
    value1: Register,
    scratch0: Register,
    scratch1: Register,
    *,
    s_scale: Register | None = None,
    s_clamp_low: Register | None = None,
    v_clamp_high: Register | None = None,
) -> None:
    """2-way pipelined + VOPD fast SiLU on an (even, odd) register pair."""
    if s_scale is not None:
        kernel.dual(("v_dual_mul_f32", scratch0, s_scale, value0), ("v_dual_mul_f32", scratch1, s_scale, value1))
    else:
        kernel.v_mul_f32(scratch0, -LOG2_E, value0)
        kernel.v_mul_f32(scratch1, -LOG2_E, value1)
    _emit_sigmoid_gate_x2(
        kernel, value0, value1, scratch0, scratch1, s_clamp_low=s_clamp_low, v_clamp_high=v_clamp_high
    )


def pack_fp8_e4m3_x4(
    kernel: Kernel,
    destination: Register,
    float0: Register,
    float1: Register,
    float2: Register,
    float3: Register,
    *,
    s_clamp_low: Register | None = None,
    v_clamp_high: Register | None = None,
) -> None:
    if s_clamp_low is not None and v_clamp_high is not None:
        for item in (float0, float1, float2, float3):
            kernel.v_med3_f32(item, s_clamp_low, item, v_clamp_high)
    else:
        for item in (float0, float1, float2, float3):
            kernel.v_min_num_f32(item, 448.0, item)
            kernel.v_max_num_f32(item, -448.0, item)
    kernel.v_cvt_pk_fp8_f32(destination, float0, float1, high_half=False)
    kernel.v_cvt_pk_fp8_f32(destination, float2, float3, high_half=True)


def quantize_i8_x4(
    kernel: Kernel,
    destination: Register,
    values: Sequence[Register],
    scratch: Register,
    *,
    clamped: bool = False,
    scratch1: Register | None = None,
    in_place: bool = False,
) -> None:
    """Round, optional clamp, convert to signed INT8, and pack 4 floats into one u32."""
    if clamped and scratch1 is not None and in_place:
        # Inputs are already scaled into [-127, 127]; mutates values in-place to save 4 VGPRs
        for value in values:
            kernel.v_rndne_f32(value, value)
        for value in values:
            kernel.v_cvt_i32_f32(value, value)
        kernel.v_perm_b32(scratch, values[1], values[0], 0x0C0C0400)
        kernel.v_perm_b32(scratch1, values[3], values[2], 0x0C0C0400)
        kernel.v_perm_b32(destination, scratch1, scratch, 0x05040100)
        return

    for byte_index, value in enumerate(values):
        kernel.v_rndne_f32(scratch, value)
        if not clamped:
            kernel.v_min_num_f32(scratch, 127.0, scratch)
            kernel.v_max_num_f32(scratch, -127.0, scratch)
        kernel.v_cvt_i32_f32(scratch, scratch)
        kernel.v_and_b32(scratch, 0xFF, scratch)
        if byte_index == 0:
            kernel.v_mov_b32(destination, scratch)
        else:
            kernel.v_lshl_or_b32(destination, scratch, byte_index * 8, destination)


def initialize_dpp_quad_transpose_selectors(
    kernel: Kernel,
    v_lane_in_quad: Register,
    v_selector1: Register,
    v_selector2: Register,
    v_scratch: Register,
) -> None:
    """Precompute per-lane byte-permute masks for 4-instruction 4x4 byte quad transpose."""
    kernel.v_and_b32(v_scratch, 1, v_lane_in_quad)
    kernel.v_cmp_eq_u32(0, v_scratch)
    kernel.v_mov_b32(v_scratch, 0x06020400)
    kernel.v_cndmask_b32(v_selector1, 0x03070105, v_scratch)
    kernel.v_cmp_gt_u32(2, v_lane_in_quad)
    kernel.v_mov_b32(v_scratch, 0x05040100)
    kernel.v_cndmask_b32(v_selector2, 0x03020706, v_scratch)


def dpp_quad_transpose_i8x4(
    kernel: Kernel,
    destination: Register,
    packed: Register,
    v_selector1: Register,
    v_selector2: Register,
    scratch: Register,
) -> None:
    """4-instruction 2-stage butterfly transposing 4 packed bytes across every 4-lane quad."""
    kernel.v_mov_b32_dpp(scratch, packed, dpp_control=0xB1)
    kernel.v_perm_b32(destination, scratch, packed, v_selector1)
    kernel.v_mov_b32_dpp(scratch, destination, dpp_control=0x4E)
    kernel.v_perm_b32(destination, scratch, destination, v_selector2)


def wave_reduce_f32(
    kernel: Kernel,
    value: Register,
    scratch: Register,
    operation: str,
    permute_low: Register,
    permute_high: Register,
    width: int = 32,
) -> None:
    if operation == "add":
        combine_dpp = kernel.v_add_f32_dpp
        combine = kernel.v_add_f32
    elif operation == "max":
        combine_dpp = kernel.v_max_num_f32_dpp
        combine = kernel.v_max_num_f32
    else:
        raise ValueError(f"Unsupported reduction operation {operation}")

    # row_xmask covers xor 1, 2, 4, 8 within each 16-lane half; permlanex16 covers xor 16
    for xor_mask in (1, 2, 4, 8):
        if xor_mask < width:
            combine_dpp(value, value, value, dpp_control=0x160 | xor_mask)
    if width >= 32:
        kernel.v_permlanex16_b32(scratch, value, permute_low, permute_high)
        combine(value, value, scratch)


def workgroup_reduce_f32(
    kernel: Kernel,
    value: Register,
    lane: Register,
    wave_lds: Register,
    scratch0: Register,
    scratch1: Register,
    operation: str,
    permute_low: Register,
    permute_high: Register,
    wave_count: int = 8,
    initial: float | int = 0,
    lds_base: int = 0,
    trailing_barrier: bool = True,
) -> None:
    combine = kernel.v_add_f32 if operation == "add" else kernel.v_max_num_f32
    wave_reduce_f32(kernel, value, scratch0, operation, permute_low, permute_high, width=32)
    kernel.v_cmp_eq_u32(0, lane)
    with kernel.sgprs(1) as s_exec_save:
        kernel.s_and_saveexec_b32(s_exec_save, VCC_LO)
        kernel.ds_store_b32(wave_lds, value, offset=lds_base)
        kernel.s_mov_b32(EXEC_LO, s_exec_save)
    kernel.lds_barrier()
    kernel.v_mov_b32(scratch1, 0)
    if wave_count == 8:
        with kernel.vgprs(4, align=4) as v_low, kernel.vgprs(4, align=4) as v_high:
            kernel.ds_load_b128(v_low, scratch1, offset=lds_base)
            kernel.ds_load_b128(v_high, scratch1, offset=lds_base + 16)
            kernel.wait_dscnt(0)
            for slot in range(4):
                combine(v_low[slot], v_low[slot], v_high[slot])
            combine(v_low[0], v_low[0], v_low[1])
            combine(v_low[2], v_low[2], v_low[3])
            combine(value, v_low[0], v_low[2])
    else:
        kernel.v_mov_b32(value, initial)
        for wave_index in range(wave_count):
            kernel.ds_load_b32(scratch0, scratch1, offset=lds_base + wave_index * 4)
            kernel.wait_dscnt(0)
            combine(value, value, scratch0)
    if trailing_barrier:
        kernel.lds_barrier()


def workgroup_reduce_f32_sum_pair(
    kernel: Kernel,
    value_pair: Register,
    lane: Register,
    wave_lds: Register,
    scratch0: Register,
    scratch1: Register,
    permute_low: Register,
    permute_high: Register,
    lds_base: int = 0,
    trailing_barrier: bool = False,
) -> None:
    """Reduce a 2-register (sum, sum_squared) pair across an 8-wave workgroup with a single barrier."""
    assert value_pair.count == 2
    for xor_mask in (1, 2, 4, 8):
        kernel.v_add_f32_dpp(value_pair[0], value_pair[0], value_pair[0], dpp_control=0x160 | xor_mask)
        kernel.v_add_f32_dpp(value_pair[1], value_pair[1], value_pair[1], dpp_control=0x160 | xor_mask)
    kernel.v_permlanex16_b32(scratch0, value_pair[0], permute_low, permute_high)
    kernel.v_permlanex16_b32(scratch1, value_pair[1], permute_low, permute_high)
    kernel.v_add_f32(value_pair[0], value_pair[0], scratch0)
    kernel.v_add_f32(value_pair[1], value_pair[1], scratch1)

    kernel.v_lshlrev_b32(scratch0, 1, wave_lds)
    kernel.v_cmp_eq_u32(0, lane)
    with kernel.sgprs(1) as s_exec_save:
        kernel.s_and_saveexec_b32(s_exec_save, VCC_LO)
        kernel.ds_store_b64(scratch0, value_pair, offset=lds_base)
        kernel.s_mov_b32(EXEC_LO, s_exec_save)
    kernel.lds_barrier()

    kernel.v_mov_b32(scratch1, 0)
    with kernel.vgprs(4, align=4) as v_a, kernel.vgprs(4, align=4) as v_b, kernel.vgprs(4, align=4) as v_c, kernel.vgprs(4, align=4) as v_d:
        kernel.ds_load_b128(v_a, scratch1, offset=lds_base)
        kernel.ds_load_b128(v_b, scratch1, offset=lds_base + 16)
        kernel.ds_load_b128(v_c, scratch1, offset=lds_base + 32)
        kernel.ds_load_b128(v_d, scratch1, offset=lds_base + 48)
        kernel.wait_dscnt(0)
        for slot in range(4):
            kernel.v_add_f32(v_a[slot], v_a[slot], v_b[slot])
            kernel.v_add_f32(v_c[slot], v_c[slot], v_d[slot])
        for slot in range(4):
            kernel.v_add_f32(v_a[slot], v_a[slot], v_c[slot])
        kernel.v_add_f32(value_pair[0], v_a[0], v_a[2])
        kernel.v_add_f32(value_pair[1], v_a[1], v_a[3])
    if trailing_barrier:
        kernel.lds_barrier()


def hadamard_64_wave_8(
    kernel: Kernel,
    values: Sequence[Register],
    scratch0: Register,
    scratch1: Register,
    scratch2: Register | None = None,
    scratch3: Register | None = None,
) -> None:
    """In-place H_64 = H_4 (x) H_4 (x) H_4 across 8 consecutive lanes x 8 floats."""
    can_use_vopd = (
        scratch2 is not None
        and scratch3 is not None
        and len(values) == 8
        and all(values[i].index == values[0].index + i for i in range(8))
        and (values[0].index % 2 == 0)
        and (scratch0.index % 4 == 0)
        and scratch1.index == scratch0.index + 1
        and scratch2.index == scratch0.index + 2
        and scratch3.index == scratch0.index + 3
    )
    if can_use_vopd:
        assert scratch2 is not None and scratch3 is not None
        kernel.dual(("v_dual_add_f32", scratch0, values[0], values[1]), ("v_dual_add_f32", scratch1, values[5], values[4]))
        kernel.dual(("v_dual_add_f32", scratch2, values[2], values[3]), ("v_dual_add_f32", scratch3, values[7], values[6]))
        kernel.dual(("v_dual_add_f32", scratch0, scratch0, scratch2), ("v_dual_add_f32", scratch1, scratch1, scratch3))
        kernel.dual(("v_dual_mul_f32", scratch0, 0.5, scratch0), ("v_dual_mul_f32", scratch1, 0.5, scratch1))
        for even_index, odd_index, even_sum, odd_sum in (
            (0, 5, scratch0, scratch1),
            (4, 1, scratch1, scratch0),
            (2, 7, scratch0, scratch1),
            (6, 3, scratch1, scratch0),
        ):
            kernel.dual(
                ("v_dual_sub_f32", values[even_index], even_sum, values[even_index]),
                ("v_dual_sub_f32", values[odd_index], odd_sum, values[odd_index]),
            )

        # Stage 2: 2-way interleaved across all 4 pairs (k=0,1,2,3) to hide DPP latency
        kernel.dual(("v_dual_add_f32", scratch0, values[0], values[4]), ("v_dual_add_f32", scratch1, values[1], values[5]))
        kernel.dual(("v_dual_add_f32", scratch2, values[2], values[6]), ("v_dual_add_f32", scratch3, values[3], values[7]))
        kernel.v_add_f32_dpp(scratch0, scratch0, scratch0, dpp_control=0x161)
        kernel.v_add_f32_dpp(scratch1, scratch1, scratch1, dpp_control=0x161)
        kernel.v_add_f32_dpp(scratch2, scratch2, scratch2, dpp_control=0x161)
        kernel.v_add_f32_dpp(scratch3, scratch3, scratch3, dpp_control=0x161)
        kernel.dual(("v_dual_mul_f32", scratch0, 0.5, scratch0), ("v_dual_mul_f32", scratch1, 0.5, scratch1))
        kernel.dual(("v_dual_mul_f32", scratch2, 0.5, scratch2), ("v_dual_mul_f32", scratch3, 0.5, scratch3))
        for k0, k1, sum0, sum1 in ((0, 1, scratch0, scratch1), (4, 5, scratch0, scratch1), (2, 3, scratch2, scratch3), (6, 7, scratch2, scratch3)):
            kernel.dual(("v_dual_sub_f32", values[k0], sum0, values[k0]), ("v_dual_sub_f32", values[k1], sum1, values[k1]))

        # Stage 3: 4-way interleaved across (0,1,2,3) then (4,5,6,7)
        for base in (0, 4):
            kernel.v_add_f32_dpp(scratch0, values[base + 0], values[base + 0], dpp_control=0x162)
            kernel.v_add_f32_dpp(scratch1, values[base + 1], values[base + 1], dpp_control=0x162)
            kernel.v_add_f32_dpp(scratch2, values[base + 2], values[base + 2], dpp_control=0x162)
            kernel.v_add_f32_dpp(scratch3, values[base + 3], values[base + 3], dpp_control=0x162)
            kernel.v_add_f32_dpp(scratch0, scratch0, scratch0, dpp_control=0x164)
            kernel.v_add_f32_dpp(scratch1, scratch1, scratch1, dpp_control=0x164)
            kernel.v_add_f32_dpp(scratch2, scratch2, scratch2, dpp_control=0x164)
            kernel.v_add_f32_dpp(scratch3, scratch3, scratch3, dpp_control=0x164)
            kernel.dual(("v_dual_mul_f32", scratch0, 0.5, scratch0), ("v_dual_mul_f32", scratch1, 0.5, scratch1))
            kernel.dual(("v_dual_mul_f32", scratch2, 0.5, scratch2), ("v_dual_mul_f32", scratch3, 0.5, scratch3))
            kernel.dual(("v_dual_sub_f32", values[base + 0], scratch0, values[base + 0]), ("v_dual_sub_f32", values[base + 1], scratch1, values[base + 1]))
            kernel.dual(("v_dual_sub_f32", values[base + 2], scratch2, values[base + 2]), ("v_dual_sub_f32", values[base + 3], scratch3, values[base + 3]))
        return

    for base in (0, 4):
        kernel.v_add_f32(scratch0, values[base + 0], values[base + 1])
        kernel.v_add_f32(scratch1, values[base + 2], values[base + 3])
        kernel.v_add_f32(scratch0, scratch0, scratch1)
        kernel.v_mul_f32(scratch0, 0.5, scratch0)
        for offset in range(4):
            kernel.v_sub_f32(values[base + offset], scratch0, values[base + offset])

    for k in range(4):
        kernel.v_add_f32(scratch0, values[k], values[k + 4])
        kernel.v_add_f32_dpp(scratch0, scratch0, scratch0, dpp_control=0x161)
        kernel.v_mul_f32(scratch0, 0.5, scratch0)
        kernel.v_sub_f32(values[k], scratch0, values[k])
        kernel.v_sub_f32(values[k + 4], scratch0, values[k + 4])

    for element in range(8):
        kernel.v_add_f32_dpp(scratch0, values[element], values[element], dpp_control=0x162)
        kernel.v_add_f32_dpp(scratch0, scratch0, scratch0, dpp_control=0x164)
        kernel.v_mul_f32(scratch0, 0.5, scratch0)
        kernel.v_sub_f32(values[element], scratch0, values[element])


def hadamard_64_wmma_row_x2(
    kernel: Kernel,
    row0: Sequence[Register],
    row1: Sequence[Register],
    scratch0: Register,
    scratch1: Register,
    scratch2: Register,
    scratch3: Register,
) -> None:
    """In-place VOPD + VOP2-DPP H_64 on an (even, odd) pair of 4-register WMMA rows."""
    kernel.dual(("v_dual_add_f32", scratch0, row0[0], row0[1]), ("v_dual_add_f32", scratch1, row1[0], row1[1]))
    kernel.dual(("v_dual_add_f32", scratch2, row0[2], row0[3]), ("v_dual_add_f32", scratch3, row1[2], row1[3]))
    kernel.dual(("v_dual_add_f32", scratch0, scratch0, scratch2), ("v_dual_add_f32", scratch1, scratch1, scratch3))
    kernel.dual(("v_dual_mul_f32", scratch0, 0.5, scratch0), ("v_dual_mul_f32", scratch1, 0.5, scratch1))
    for j in range(4):
        kernel.dual(("v_dual_sub_f32", row0[j], scratch0, row0[j]), ("v_dual_sub_f32", row1[j], scratch1, row1[j]))

    # Interleave pairs (j0, j1) = (0, 1) and (2, 3) across scratch0..3 to hide DPP latency
    for xor_a, xor_b in ((0x164, 0x168), (0x161, 0x162)):
        for j0, j1 in ((0, 1), (2, 3)):
            kernel.v_add_f32_dpp(scratch0, row0[j0], row0[j0], dpp_control=xor_a)
            kernel.v_add_f32_dpp(scratch1, row1[j0], row1[j0], dpp_control=xor_a)
            kernel.v_add_f32_dpp(scratch2, row0[j1], row0[j1], dpp_control=xor_a)
            kernel.v_add_f32_dpp(scratch3, row1[j1], row1[j1], dpp_control=xor_a)
            kernel.v_add_f32_dpp(scratch0, scratch0, scratch0, dpp_control=xor_b)
            kernel.v_add_f32_dpp(scratch1, scratch1, scratch1, dpp_control=xor_b)
            kernel.v_add_f32_dpp(scratch2, scratch2, scratch2, dpp_control=xor_b)
            kernel.v_add_f32_dpp(scratch3, scratch3, scratch3, dpp_control=xor_b)
            kernel.dual(("v_dual_mul_f32", scratch0, 0.5, scratch0), ("v_dual_mul_f32", scratch1, 0.5, scratch1))
            kernel.dual(("v_dual_mul_f32", scratch2, 0.5, scratch2), ("v_dual_mul_f32", scratch3, 0.5, scratch3))
            kernel.dual(("v_dual_sub_f32", row0[j0], scratch0, row0[j0]), ("v_dual_sub_f32", row1[j0], scratch1, row1[j0]))
            kernel.dual(("v_dual_sub_f32", row0[j1], scratch2, row0[j1]), ("v_dual_sub_f32", row1[j1], scratch3, row1[j1]))
