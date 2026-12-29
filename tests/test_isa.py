from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import tempfile

import pytest
import torch

from neon_kernels.isa import Architecture, Kernel, Register
from neon_kernels.isa.dsl import RegisterGrid, RegisterPool
from neon_kernels.isa.encode import (
    EXEC_LO,
    Instruction,
    NULL,
    OFF,
    TTMP7,
    TTMP9,
    VCC_LO,
    encode_instruction_words,
    encode_program,
)
from neon_kernels.isa.primitives import wave_reduce_f32
from neon_kernels.kernels import (
    AttentionConfiguration,
    GemmConfiguration,
    build_attention_kernel,
    build_gated_quantize_int8_kernel,
    build_gemm_kernel,
    build_quantize_int8_kernel,
    build_sage_k_mean_kernel,
    build_sage_quantize_qk_kernel,
    build_sage_quantize_v_maximum_kernel,
    build_sage_quantize_v_pack_kernel,
    build_tile128_pack_kernel,
)
from neon_kernels.runtime import _load_hip_library, detect_architecture


def _clang_text_bytes(assembly: str, architecture: Architecture, llvm_tools: tuple[str, str]) -> bytes:
    clang_path, objcopy_path = llvm_tools
    with tempfile.TemporaryDirectory() as directory:
        assembly_path = os.path.join(directory, "kernel.s")
        object_path = os.path.join(directory, "kernel.o")
        binary_path = os.path.join(directory, "text.bin")
        with open(assembly_path, "w") as handle:
            handle.write(assembly)
        subprocess.run(
            [
                clang_path,
                "-x",
                "assembler",
                "--target=amdgcn-amd-amdhsa",
                f"-mcpu={architecture.value}",
                "-c",
                assembly_path,
                "-o",
                object_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [objcopy_path, "-O", "binary", "--only-section=.text", object_path, binary_path],
            check=True,
        )
        with open(binary_path, "rb") as handle:
            return handle.read()


def _assert_bit_exact_instructions(
    kernel: Kernel,
    architecture: Architecture,
    llvm_tools: tuple[str, str],
) -> None:
    items = [*kernel.items, Instruction("s_endpgm")]
    direct_bytes = encode_program(items)
    clang_bytes = _clang_text_bytes(kernel.to_assembly(architecture), architecture, llvm_tools)
    if direct_bytes == clang_bytes:
        return

    # Pinpoint the first mismatched instruction for readable failure diagnostics
    offset = 0
    for item in items:
        if not isinstance(item, Instruction):
            continue
        encoded_length = 4 * len(encode_instruction_words(item, offset, {}))
        direct_slice = direct_bytes[offset : offset + encoded_length]
        clang_slice = clang_bytes[offset : offset + encoded_length]
        if direct_slice != clang_slice:
            pytest.fail(
                f"{architecture.value} encoding mismatch at byte {offset} for {item.mnemonic} {item.operands}: "
                f"direct={direct_slice.hex()} clang={clang_slice.hex()}"
            )
        offset += encoded_length
    pytest.fail(
        f"{architecture.value} length mismatch: direct={len(direct_bytes)} bytes, clang={len(clang_bytes)} bytes"
    )


def _build_all_opcodes_kernel() -> Kernel:
    kernel = Kernel(
        name="all_opcodes",
        arguments=[("input", "ptr"), ("output", "ptr"), ("count", "i32")],
        lds_bytes=256,
        enable_tgid_y=True,
        enable_tgid_z=True,
    )
    s4 = kernel.allocate_sgpr(4, align=4)
    s8 = kernel.allocate_sgpr(4, align=4)
    s12 = kernel.allocate_sgpr(2, align=2)
    v4 = kernel.allocate_vgpr(4, align=4)
    v8 = kernel.allocate_vgpr(8, align=4)
    v16 = kernel.allocate_vgpr(8, align=4)

    # Scalar + SMEM + branches
    kernel.s_load_b64(s12, kernel.s_kernel_arguments, 0)
    kernel.s_load_b32(s8[0], kernel.s_kernel_arguments, 16)
    kernel.s_load_b128(s4, kernel.s_kernel_arguments, 0)
    kernel.wait_kmcnt(0)
    kernel.s_mov_b32(s4[0], 0)
    kernel.s_mov_b32(s4[1], 64)
    kernel.s_mov_b32(s4[2], -1)
    kernel.s_mov_b32(s4[3], 0x2003DFAC)
    kernel.s_mov_b32(s8[0], TTMP9)
    kernel.s_and_b32(s8[1], TTMP7, 0xFFFF)
    kernel.s_or_b32(s8[2], s4[0], s4[1])
    kernel.s_xor_b32(s8[3], s4[0], s4[1])
    kernel.s_lshl_b32(s4[0], s4[1], 3)
    kernel.s_lshl_b64(s4[0:2], s4[2:4], 8)
    kernel.s_lshr_b32(s4[0], TTMP7, 16)
    kernel.s_add_co_u32(s4[0], s4[1], 0x2000)
    kernel.s_add_co_ci_u32(s4[1], s4[2], 0)
    kernel.s_sub_u32(s4[0], s4[1], s4[2])
    kernel.s_mul_i32(s4[0], s4[1], s4[2])
    kernel.s_mul_hi_u32(s4[1], s4[2], s4[3])
    kernel.s_min_u32(s4[0], s4[1], s4[2])
    kernel.s_min_i32(s4[0], s4[1], s4[2])
    kernel.s_max_u32(s4[0], s4[1], s4[2])
    kernel.s_cselect_b32(s4[0], s4[1], s4[2])
    kernel.s_cmp_lt_u32(s4[0], s4[1])
    kernel.s_cmp_lt_i32(s4[0], s4[1])
    kernel.s_cmp_eq_u32(s4[0], s4[1])
    kernel.s_cmp_ge_u32(s4[0], s4[1])
    kernel.s_bitcmp1_b32(s4[0], 0)
    kernel.s_and_saveexec_b32(s8[0], VCC_LO)
    kernel.s_mov_b32(EXEC_LO, s8[0])

    top = kernel.new_label("top")
    skip = kernel.new_label("skip")
    kernel.place_label(top)
    kernel.s_cbranch_scc0(skip)
    kernel.s_cbranch_scc1(skip)
    kernel.s_cbranch_vccz(skip)
    kernel.s_cbranch_vccnz(skip)
    kernel.s_cbranch_execz(skip)

    # Vector + SFU + VOP3 + DPP + WMMA + VOPD
    kernel.v_mov_b32(v4[0], 0)
    kernel.v_mov_b32(v4[1], 1.0)
    kernel.v_mov_b32(v4[2], s4[0])
    kernel.v_mov_b32(v4[3], v4[0])
    kernel.v_cvt_f32_i32(v4[0], v4[1])
    kernel.v_cvt_i32_f32(v4[0], v4[1])
    kernel.v_rndne_f32(v4[0], v4[1])
    kernel.v_exp_f32(v4[0], v4[1])
    kernel.v_rcp_f32(v4[0], v4[1])
    kernel.v_rsq_f32(v4[0], v4[1])
    kernel.v_readfirstlane_b32(s4[0], v4[0])
    kernel.v_add_f32(v4[0], 1.0, v4[1])
    kernel.v_sub_f32(v4[0], v4[1], v4[2])
    kernel.v_subrev_f32(v4[0], v4[1], v4[2])
    kernel.v_mul_f32(v4[0], 0.5, v4[1])
    kernel.v_max_num_f32(v4[0], v4[1], v4[2])
    kernel.v_max_num_f32(v4[0], v4[1], v4[2], absolute_a=True)
    kernel.v_min_num_f32(v4[0], v4[1], v4[2])
    kernel.v_add_u32(v4[0], 0x100, v4[1])
    kernel.v_sub_u32(v4[0], v4[1], v4[2])
    kernel.v_and_b32(v4[0], 31, v4[1])
    kernel.v_or_b32(v4[0], v4[1], v4[2])
    kernel.v_xor_b32(v4[0], 0x80000000, v4[1])
    kernel.v_lshlrev_b32(v4[0], 4, v4[1])
    kernel.v_lshrrev_b32(v4[0], 5, v4[1])
    kernel.v_cndmask_b32(v4[0], v4[1], v4[2])
    kernel.v_cmp_lt_f32(v4[0], v4[1])
    kernel.v_cmp_gt_f32(v4[0], v4[1])
    kernel.v_cmp_gt_u32(s4[0], v4[1])
    kernel.v_cmp_ge_u32(s4[0], v4[1])
    kernel.v_cmp_lt_i32(v4[0], v4[1])
    kernel.v_cmp_gt_i32(v4[0], v4[1])
    kernel.v_cmp_eq_u32(0, v4[1])
    kernel.v_cmp_lt_u32_e64(s4[0], v4[0], s4[1])
    kernel.v_fma_f32(v4[0], s4[0], v4[1], 1.0)
    kernel.v_perm_b32(v4[0], v4[1], v4[2], 0x07060302)
    kernel.v_bfe_u32(v4[0], v4[1], 16, 1)
    kernel.v_add3_u32(v4[0], v4[1], v4[2], 0x7FFF)
    kernel.v_lshl_or_b32(v4[0], v4[1], 5, v4[2])
    kernel.v_mad_u32_u24(v4[0], v4[1], 256, v4[2])
    kernel.v_mul_lo_u32(v4[0], v4[1], s4[0])
    kernel.v_med3_f32(v4[0], v4[1], s4[0], s4[1])
    kernel.v_med3_i32(v4[0], v4[1], s4[0], s4[1])
    kernel.v_cvt_pk_fp8_f32(v4[0], v4[1], v4[2], high_half=False)
    kernel.v_cvt_pk_fp8_f32(v4[0], v4[1], v4[2], high_half=True)
    kernel.v_permlane16_b32(v4[0], v4[1], s4[0], s4[1])
    kernel.v_permlanex16_b32(v4[0], v4[1], s4[0], s4[1])
    kernel.v_mov_b32_dpp(v4[0], v4[1], dpp_control=0xB1)
    kernel.v_mov_b32_dpp(v4[0], v4[1], dpp_control=0x4E)
    kernel.v_mov_b32_dpp(v4[0], v4[1], dpp_control=0x164)
    kernel.v_add_f32_dpp(v4[0], v4[1], v4[2], dpp_control=0x161)
    kernel.v_max_num_f32_dpp(v4[0], v4[1], v4[1], dpp_control=0x168)
    kernel.v_med3_f32(v4[0], s4[0], v4[1], v4[2])
    kernel.wmma_bf16(v8, v4, v16[0:4], v8)
    kernel.wmma_bf16(v8, v4, v16[0:4], 0)
    kernel.wmma_i8(v8, v4[0:2], v16[0:2], v8)
    kernel.wmma_fp8(v8, v4[0:2], v16[0:2], v8)
    kernel.dual(
        ("v_dual_add_f32", v8[0], v4[0], v16[0]),
        ("v_dual_sub_f32", v8[1], v4[1], v16[1]),
    )
    kernel.dual(
        ("v_dual_mul_f32", v8[0], s4[0], v16[0]),
        ("v_dual_max_num_f32", v8[1], v4[1], v16[1]),
    )
    kernel.dual(
        ("v_dual_fmaak_f32", v8[0], v4[0], v16[0], 1.0),
        ("v_dual_mov_b32", v8[1], v4[1], None),
    )

    # LDS + VBUFFER + VGLOBAL (including OFF base) + Barriers
    kernel.ds_load_b128(v4, kernel.v_tid, offset=512)
    kernel.ds_load_b64(v4[0:2], kernel.v_tid, offset=144)
    kernel.ds_load_b32(v4[0], kernel.v_tid, offset=16)
    kernel.ds_store_b128(kernel.v_tid, v4, offset=4096)
    kernel.ds_store_b64(kernel.v_tid, v4[0:2], offset=128)
    kernel.ds_store_b32(kernel.v_tid, v4[0], offset=32)
    kernel.lds_barrier()
    kernel.buffer_load_b128(v4, kernel.v_tid, s4, s8[0], offset=16)
    kernel.buffer_load_b128(v4, kernel.v_tid, s4, NULL, offset=0)
    kernel.buffer_store_b32(v4[0], kernel.v_tid, s4, s8[0], offset=0)
    kernel.global_load_b128(v4, kernel.v_tid, s12, offset=4096)
    kernel.global_load_b64(v4[0:2], kernel.v_tid, s12, offset=2048)
    kernel.global_load_b32(v4[0], kernel.v_tid, s12, offset=128)
    kernel.global_load_b32(v4[0], v4[0:2], OFF, offset=64)
    kernel.global_load_u16(v4[0], kernel.v_tid, s12, offset=16)
    kernel.global_load_tr_b128(v4, kernel.v_tid, s12, offset=4096)
    kernel.global_load_tr_b64(v4[0:2], kernel.v_tid, s12, offset=2048)
    kernel.global_store_b128(kernel.v_tid, v4, s12, offset=128)
    kernel.global_store_b64(kernel.v_tid, v4[0:2], s12, offset=64)
    kernel.global_store_b32(kernel.v_tid, v4[0], s12, offset=32)
    kernel.global_store_b16(kernel.v_tid, v4[0], s12, offset=16)
    kernel.global_store_b8(kernel.v_tid, v4[0], s12, offset=8)
    kernel.global_atomic_max_u32(kernel.v_tid, v4[0], s12, offset=0)
    kernel.wait_loadcnt(2)
    kernel.wait_storecnt(0)
    kernel.s_branch(top)
    kernel.place_label(skip)
    return kernel


# -----------------------------------------------------------------------------
# Pure-CPU ISA / DSL / Encoder / Builder Unit Tests
# -----------------------------------------------------------------------------

def test_kernel_argument_validation_and_layout():
    kernel = Kernel(
        name="argument_layout",
        arguments=[("first_int", "i32"), ("pointer", "ptr"), ("scale", "f32"), ("mask", "u32")],
    )
    assert [(a.name, a.offset, a.size) for a in kernel.arguments] == [
        ("first_int", 0, 4),
        ("pointer", 8, 8),
        ("scale", 16, 4),
        ("mask", 20, 4),
    ]
    assert kernel.kernel_argument_size == 24

    with pytest.raises(ValueError, match="Invalid kernel argument kind"):
        Kernel(name="bad_kind", arguments=[("x", "f64")])


def test_register_pool_grid_and_release_tid():
    pool = RegisterPool("v", limit=8, reserved=(0,))
    first = pool.allocate(2, align=2)
    assert first == Register("v", 2, 2)
    pool.free(first)
    reused = pool.allocate(2, align=2)
    assert reused == Register("v", 2, 2)
    with pytest.raises(RuntimeError):
        pool.allocate(8)

    grid = RegisterGrid((2, 2), 4, [Register("v", i * 4, 4) for i in range(4)])
    assert grid[1, 0] == Register("v", 8, 4)
    assert len(grid.all_blocks) == 4

    kernel = Kernel(name="tid_reuse", arguments=[("out", "ptr")])
    assert kernel.v_tid == Register("v", 0, 1)
    kernel.release_tid()
    reclaimed = kernel.allocate_vgpr(1)
    assert reclaimed == Register("v", 0, 1)
    with pytest.raises(RuntimeError, match="already released"):
        kernel.release_tid()


def test_vopd_and_encoder_validation_errors():
    kernel = Kernel(name="vopd_rules", arguments=[("out", "ptr")])
    v0 = kernel.allocate_vgpr(4, align=4)
    v4 = kernel.allocate_vgpr(4, align=4)
    # Same destination parity (both even) must raise ValueError
    with pytest.raises(ValueError):
        kernel.dual(
            ("v_dual_add_f32", v0[0], v4[0], v4[1]),
            ("v_dual_add_f32", v0[2], v4[2], v4[3]),
        )
    # VGPR source0 bank collision ((4 & 3) == (8 & 3) == 0) must raise ValueError
    v8 = kernel.allocate_vgpr(4, align=4)
    with pytest.raises(ValueError, match="bank collision"):
        kernel.dual(
            ("v_dual_add_f32", v0[0], v4[0], v4[1]),
            ("v_dual_add_f32", v0[1], v8[0], v4[2]),
        )
    # Two distinct literals in one VOPD instruction must raise ValueError during encoding
    kernel.dual(
        ("v_dual_mul_f32", v0[0], 0.123, v4[0]),
        ("v_dual_mul_f32", v0[1], 0.456, v4[1]),
    )
    with pytest.raises(ValueError):
        encode_program(kernel.items)
    # Unknown mnemonic and unknown label must raise KeyError / ValueError
    with pytest.raises((KeyError, ValueError)):
        encode_instruction_words(Instruction("v_nonexistent_op", (v0[0], v0[1])), 0, {})
    with pytest.raises((KeyError, ValueError)):
        encode_program([Instruction("s_branch", (kernel.new_label("missing"),))])
    # Unsupported reduction op in primitives
    with pytest.raises(ValueError, match="Unsupported reduction"):
        s0 = kernel.allocate_sgpr(2)
        wave_reduce_f32(kernel, v0[0], v0[1], "min", s0[0], s0[1])


def test_kernel_statistics_and_hsaco_build_smoke():
    builders = [
        lambda: build_tile128_pack_kernel(64, unpack=False),
        lambda: build_tile128_pack_kernel(128, unpack=True),
        lambda: build_gemm_kernel(GemmConfiguration(dtype="bf16", a_layout="flat", output_layout="flat")),
        lambda: build_gemm_kernel(
            GemmConfiguration(
                dtype="int8",
                a_layout="tile128",
                output_layout="tile128",
                output_dtype="fp8_hadamard64",
                scale_mode="row_col",
                bias=True,
                activation="gelu",
                bounds_check=True,
            )
        ),
        lambda: build_gemm_kernel(
            GemmConfiguration(
                dtype="fp8",
                a_layout="tile128",
                output_layout="flat",
                output_dtype="bf16",
                scale_mode="scalar_col",
                residual_gate=True,
                group_n=True,
                bounds_check=True,
            )
        ),
        lambda: build_attention_kernel(
            AttentionConfiguration(mode="bf16", head_dimension=128, in_bshd=True, out_bshd=True, tail_q=True, tail_kv=True)
        ),
        lambda: build_attention_kernel(
            AttentionConfiguration(mode="sage2", head_dimension=64, causal=True, gqa=True, out_tiled=True)
        ),
        lambda: build_quantize_int8_kernel(use_rmsnorm=True, has_norm_weight=True, use_adaln=True, use_adaln_shift=False, use_hadamard=True, chunk_count=2),
        lambda: build_quantize_int8_kernel(use_layernorm=True, has_norm_weight=False, use_adaln=True, use_adaln_shift=True, use_hadamard=True, chunk_count=0),
        lambda: build_gated_quantize_int8_kernel("silu", use_hadamard=True, chunk_count=2),
        lambda: build_gated_quantize_int8_kernel("gelu", use_hadamard=False, chunk_count=0),
        lambda: build_sage_quantize_qk_kernel(128, is_key=False, in_bshd=True, with_rmsnorm_rope=True, split_half=True),
        lambda: build_sage_quantize_qk_kernel(64, is_key=True, in_bshd=False, with_rmsnorm_rope=True, split_half=False),
        lambda: build_sage_k_mean_kernel(128, split_half=True, in_bshd=True),
        lambda: build_sage_quantize_v_maximum_kernel(128, in_bshd=True),
        lambda: build_sage_quantize_v_pack_kernel(64, in_bshd=False),
    ]
    for build in builders:
        kernel = build()
        statistics = kernel.statistics()
        assert statistics["vgprs"] <= 256
        assert statistics["sgprs"] > 0
        assert statistics["waves_per_simd"] >= 1
        hsaco = kernel.to_hsaco(Architecture.GFX1200)
        assert hsaco[:4] == b"\x7fELF"


# -----------------------------------------------------------------------------
# Bit-Exact Encoding Against ROCm clang (GFX1200 & GFX1201)
# -----------------------------------------------------------------------------

@pytest.mark.llvm
@pytest.mark.parametrize("architecture", [Architecture.GFX1200, Architecture.GFX1201])
def test_all_opcodes_bit_exact_against_clang(architecture: Architecture, llvm_tools: tuple[str, str]):
    _assert_bit_exact_instructions(_build_all_opcodes_kernel(), architecture, llvm_tools)


@pytest.mark.llvm
@pytest.mark.parametrize("architecture", [Architecture.GFX1200, Architecture.GFX1201])
def test_representative_production_kernels_bit_exact(architecture: Architecture, llvm_tools: tuple[str, str]):
    representative = [
        build_gemm_kernel(
            GemmConfiguration(
                dtype="int8",
                a_layout="tile128",
                output_layout="tile128",
                output_dtype="fp8_hadamard64",
                scale_mode="row_col",
                bias=True,
                activation="silu",
                bounds_check=True,
            )
        ),
        build_attention_kernel(
            AttentionConfiguration(mode="bf16", head_dimension=128, in_bshd=True, out_bshd=True, tail_q=True, tail_kv=True)
        ),
        build_attention_kernel(
            AttentionConfiguration(mode="sage2", head_dimension=128, causal=True, gqa=True, tail_q=True, tail_kv=True)
        ),
        build_quantize_int8_kernel(
            use_layernorm=True, has_norm_weight=False, use_adaln=True, use_adaln_shift=True, use_hadamard=True, chunk_count=2
        ),
        build_gated_quantize_int8_kernel("silu", use_hadamard=True, chunk_count=2),
        build_sage_quantize_qk_kernel(128, is_key=True, in_bshd=True, with_rmsnorm_rope=True, split_half=True),
    ]
    for kernel in representative:
        _assert_bit_exact_instructions(kernel, architecture, llvm_tools)


# -----------------------------------------------------------------------------
# Live Silicon HSACO Smoke Execution
# -----------------------------------------------------------------------------

@pytest.mark.gpu
def test_direct_hsaco_executes_on_silicon():
    architecture = detect_architecture()
    assert architecture is not None
    kernel = Kernel(
        name="vector_scale_add",
        arguments=[("input", "ptr"), ("output", "ptr"), ("scale", "f32")],
        workgroup_size=64,
    )
    s_in, s_out, s_scale = kernel.load_arguments("input", "output", "scale")
    v_offset = kernel.allocate_vgpr(1)
    v_value = kernel.allocate_vgpr(1)
    kernel.v_lshlrev_b32(v_offset, 2, kernel.v_tid)
    kernel.global_load_b32(v_value, v_offset, s_in)
    kernel.wait_loadcnt(0)
    kernel.v_fma_f32(v_value, v_value, s_scale, 1.0)
    kernel.global_store_b32(v_offset, v_value, s_out)
    kernel.wait_storecnt(0)

    hsaco = kernel.to_hsaco(architecture)
    x = torch.arange(64, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)

    hip = _load_hip_library()
    hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]

    module = ctypes.c_void_p()
    hsaco_buffer = ctypes.create_string_buffer(hsaco)
    assert hip.hipModuleLoadData(ctypes.byref(module), ctypes.cast(hsaco_buffer, ctypes.c_void_p)) == 0
    function = ctypes.c_void_p()
    assert hip.hipModuleGetFunction(ctypes.byref(function), module, b"vector_scale_add") == 0

    packed_arguments = struct.pack("<QQf", x.data_ptr(), y.data_ptr(), 2.5)
    argument_buffer = ctypes.create_string_buffer(packed_arguments)
    argument_size = ctypes.c_size_t(len(packed_arguments))
    extra = (ctypes.c_void_p * 5)(
        ctypes.c_void_p(1),
        ctypes.cast(argument_buffer, ctypes.c_void_p),
        ctypes.c_void_p(2),
        ctypes.cast(ctypes.byref(argument_size), ctypes.c_void_p),
        ctypes.c_void_p(3),
    )
    stream = torch.cuda.current_stream().cuda_stream
    assert hip.hipModuleLaunchKernel(function, 1, 1, 1, 64, 1, 1, 0, ctypes.c_void_p(stream), None, extra) == 0
    torch.cuda.synchronize()
    assert torch.allclose(y, x * 2.5 + 1.0)
