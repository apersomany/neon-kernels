from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import struct
from typing import Any, Sequence

# RDNA 4 ELF machine flags (EF_AMDGPU_MACH_AMDGCN_GFX1200 / GFX1201)
class Architecture(str, Enum):
    GFX1200 = "gfx1200"
    GFX1201 = "gfx1201"

    @property
    def elf_flags(self) -> int:
        return 0x48 if self is Architecture.GFX1200 else 0x4E

    @property
    def target_triple(self) -> str:
        return f"amdgcn-amd-amdhsa--{self.value}"


@dataclass(frozen=True)
class Register:
    kind: str
    index: int
    count: int = 1

    def __getitem__(self, key: int | slice) -> Register:
        if isinstance(key, int):
            slot = key + self.count if key < 0 else key
            if not (0 <= slot < self.count):
                raise IndexError(f"{self} index {key} out of range")
            return Register(self.kind, self.index + slot, 1)
        if isinstance(key, slice):
            start, stop, step = key.indices(self.count)
            if step != 1 or stop <= start:
                raise ValueError(f"Invalid slice {key} on {self}")
            return Register(self.kind, self.index + start, stop - start)
        raise TypeError(key)

    def __str__(self) -> str:
        if self.kind in ("vcc_lo", "exec_lo", "null", "off"):
            return self.kind
        if self.count == 1:
            return f"{self.kind}{self.index}"
        return f"{self.kind}[{self.index}:{self.index + self.count - 1}]"


VCC_LO = Register("vcc_lo", 0, 1)
EXEC_LO = Register("exec_lo", 0, 1)
NULL = Register("null", 0, 1)
OFF = Register("off", 0, 1)
TTMP7 = Register("ttmp", 7, 1)
TTMP9 = Register("ttmp", 9, 1)


@dataclass(frozen=True)
class Label:
    name: str


@dataclass(frozen=True)
class KernelArgument:
    name: str
    kind: str
    size: int
    offset: int


@dataclass(frozen=True)
class Instruction:
    mnemonic: str
    operands: tuple[Any, ...] = ()
    modifiers: tuple[tuple[str, Any], ...] = ()

    def modifier(self, key: str, default: Any = None) -> Any:
        for name, value in self.modifiers:
            if name == key:
                return value
        return default


INLINE_FLOAT_BITS = {
    0x3F000000: 240,  # 0.5
    0xBF000000: 241,  # -0.5
    0x3F800000: 242,  # 1.0
    0xBF800000: 243,  # -1.0
    0x40000000: 244,  # 2.0
    0xC0000000: 245,  # -2.0
    0x40800000: 246,  # 4.0
    0xC0800000: 247,  # -4.0
}

INLINE_FLOAT_TEXT = {
    240: "0.5",
    241: "-0.5",
    242: "1.0",
    243: "-1.0",
    244: "2.0",
    245: "-2.0",
    246: "4.0",
    247: "-4.0",
}


def float_to_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def encode_source_operand(operand: Any, allow_vgpr: bool = True) -> tuple[int, int | None]:
    if isinstance(operand, Register):
        if operand.kind == "s":
            return operand.index, None
        if operand.kind == "ttmp":
            return 0x6C + operand.index, None
        if operand.kind == "vcc_lo":
            return 0x6A, None
        if operand.kind == "exec_lo":
            return 0x7E, None
        if operand.kind == "null":
            return 0x7C, None
        if operand.kind == "v":
            if not allow_vgpr:
                raise ValueError(f"VGPR {operand} is not valid in scalar operand position")
            return 256 + operand.index, None
        raise ValueError(f"Unsupported register {operand}")
    if isinstance(operand, float):
        bits = float_to_bits(operand)
        if bits == 0:
            return 128, None
        if bits in INLINE_FLOAT_BITS:
            return INLINE_FLOAT_BITS[bits], None
        return 0xFF, bits
    if isinstance(operand, int):
        if 0 <= operand <= 64:
            return 128 + operand, None
        if -16 <= operand <= -1:
            return 192 - operand, None
        bits = operand & 0xFFFFFFFF
        if bits in INLINE_FLOAT_BITS:
            return INLINE_FLOAT_BITS[bits], None
        return 0xFF, bits
    raise TypeError(f"Unsupported operand {operand!r}")


def encode_scalar_destination(register: Register) -> int:
    if register.kind == "s":
        return register.index
    if register.kind == "ttmp":
        return 0x6C + register.index
    if register.kind == "vcc_lo":
        return 0x6A
    if register.kind == "exec_lo":
        return 0x7E
    if register.kind == "null":
        return 0x7C
    raise ValueError(f"Expected scalar destination register, got {register}")


def format_operand(operand: Any) -> str:
    if isinstance(operand, Register):
        return str(operand)
    if isinstance(operand, Label):
        return operand.name
    if isinstance(operand, float):
        bits = float_to_bits(operand)
        if bits == 0:
            return "0"
        if bits in INLINE_FLOAT_BITS:
            return INLINE_FLOAT_TEXT[INLINE_FLOAT_BITS[bits]]
        return f"0x{bits:08x}"
    if isinstance(operand, int):
        if -16 <= operand <= 64:
            return str(operand)
        return f"0x{operand & 0xFFFFFFFF:x}"
    raise TypeError(f"Unsupported operand {operand!r}")


# Unified RDNA 4 (gfx1200 / gfx1201) opcode table: mnemonic -> (format, opcode)
OPCODES: dict[str, tuple[str, int]] = {
    # SOP1
    "s_mov_b32": ("SOP1", 0x00),
    "s_and_saveexec_b32": ("SOP1", 0x20),
    "s_barrier_signal": ("SOP1_BARRIER", 0x4E),
    # SOP2
    "s_add_co_u32": ("SOP2", 0x00),
    "s_sub_co_u32": ("SOP2", 0x01),
    "s_add_co_ci_u32": ("SOP2", 0x04),
    "s_lshl_b32": ("SOP2", 0x08),
    "s_lshl_b64": ("SOP2", 0x09),
    "s_lshr_b32": ("SOP2", 0x0A),
    "s_min_i32": ("SOP2", 0x12),
    "s_min_u32": ("SOP2", 0x13),
    "s_max_u32": ("SOP2", 0x15),
    "s_and_b32": ("SOP2", 0x16),
    "s_or_b32": ("SOP2", 0x18),
    "s_xor_b32": ("SOP2", 0x1A),
    "s_mul_i32": ("SOP2", 0x2C),
    "s_mul_hi_u32": ("SOP2", 0x2D),
    "s_cselect_b32": ("SOP2", 0x30),
    # SOPC
    "s_cmp_lt_i32": ("SOPC", 0x04),
    "s_cmp_eq_u32": ("SOPC", 0x06),
    "s_cmp_ge_u32": ("SOPC", 0x09),
    "s_cmp_lt_u32": ("SOPC", 0x0A),
    "s_bitcmp1_b32": ("SOPC", 0x0D),
    # SOPP
    "s_barrier_wait": ("SOPP", 0x14),
    "s_branch": ("SOPP_BRANCH", 0x20),
    "s_cbranch_scc0": ("SOPP_BRANCH", 0x21),
    "s_cbranch_scc1": ("SOPP_BRANCH", 0x22),
    "s_cbranch_vccz": ("SOPP_BRANCH", 0x23),
    "s_cbranch_vccnz": ("SOPP_BRANCH", 0x24),
    "s_cbranch_execz": ("SOPP_BRANCH", 0x25),
    "s_endpgm": ("SOPP_EMPTY", 0x30),
    "s_wait_loadcnt": ("SOPP", 0x40),
    "s_wait_storecnt": ("SOPP", 0x41),
    "s_wait_dscnt": ("SOPP", 0x46),
    "s_wait_kmcnt": ("SOPP", 0x47),
    # SMEM
    "s_load_b32": ("SMEM", 0x00),
    "s_load_b64": ("SMEM", 0x01),
    "s_load_b128": ("SMEM", 0x02),
    # VOP1
    "v_mov_b32_e32": ("VOP1", 0x01),
    "v_readfirstlane_b32": ("VOP1_SCALAR_DESTINATION", 0x02),
    "v_cvt_f32_i32_e32": ("VOP1", 0x05),
    "v_cvt_i32_f32_e32": ("VOP1", 0x08),
    "v_rndne_f32_e32": ("VOP1", 0x23),
    "v_exp_f32_e32": ("VOP1", 0x25),
    "v_rcp_f32_e32": ("VOP1", 0x2A),
    "v_rsq_f32_e32": ("VOP1", 0x2E),
    "v_mov_b32_dpp": ("VOP1_DPP", 0x01),
    # VOP2
    "v_cndmask_b32_e32": ("VOP2_VCC", 0x01),
    "v_add_f32_e32": ("VOP2", 0x03),
    "v_add_f32_dpp": ("VOP2_DPP", 0x03),
    "v_sub_f32_e32": ("VOP2", 0x04),
    "v_subrev_f32_e32": ("VOP2", 0x05),
    "v_mul_f32_e32": ("VOP2", 0x08),
    "v_min_num_f32_e32": ("VOP2", 0x15),
    "v_max_num_f32_e32": ("VOP2", 0x16),
    "v_max_num_f32_dpp": ("VOP2_DPP", 0x16),
    "v_lshlrev_b32_e32": ("VOP2", 0x18),
    "v_lshrrev_b32_e32": ("VOP2", 0x19),
    "v_and_b32_e32": ("VOP2", 0x1B),
    "v_or_b32_e32": ("VOP2", 0x1C),
    "v_xor_b32_e32": ("VOP2", 0x1D),
    "v_add_nc_u32_e32": ("VOP2", 0x25),
    "v_sub_nc_u32_e32": ("VOP2", 0x26),
    # VOPC
    "v_cmp_lt_f32_e32": ("VOPC", 0x11),
    "v_cmp_gt_f32_e32": ("VOPC", 0x14),
    "v_cmp_lt_i32_e32": ("VOPC", 0x41),
    "v_cmp_gt_i32_e32": ("VOPC", 0x44),
    "v_cmp_eq_u32_e32": ("VOPC", 0x4A),
    "v_cmp_gt_u32_e32": ("VOPC", 0x4C),
    "v_cmp_ge_u32_e32": ("VOPC", 0x4E),
    # VOP3
    "v_cmp_lt_u32_e64": ("VOP3_COMPARE", 0x049),
    "v_max_num_f32_e64": ("VOP3", 0x116),
    "v_mad_u32_u24": ("VOP3", 0x20B),
    "v_bfe_u32": ("VOP3", 0x210),
    "v_fma_f32": ("VOP3", 0x213),
    "v_med3_i32": ("VOP3", 0x220),
    "v_med3_num_f32": ("VOP3", 0x231),
    "v_perm_b32": ("VOP3", 0x244),
    "v_add3_u32": ("VOP3", 0x255),
    "v_lshl_or_b32": ("VOP3", 0x256),
    "v_permlane16_b32": ("VOP3", 0x25B),
    "v_permlanex16_b32": ("VOP3", 0x25C),
    "v_mul_lo_u32": ("VOP3", 0x32C),
    "v_cvt_pk_fp8_f32": ("VOP3", 0x369),
    # VOP3P (WMMA)
    "v_wmma_f32_16x16x16_bf16": ("VOP3P_WMMA", 0x41),
    "v_wmma_i32_16x16x16_iu8": ("VOP3P_WMMA", 0x44),
    "v_wmma_f32_16x16x16_fp8_fp8": ("VOP3P_WMMA", 0x46),
    # VOPD
    "v_dual": ("VOPD", 0x00),
    # DS
    "ds_store_b32": ("DS_STORE", 0x0D),
    "ds_load_b32": ("DS_LOAD", 0x36),
    "ds_store_b64": ("DS_STORE", 0x4D),
    "ds_load_b64": ("DS_LOAD", 0x76),
    "ds_store_b128": ("DS_STORE", 0xDF),
    "ds_load_b128": ("DS_LOAD", 0xFF),
    # VBUFFER
    "buffer_load_b128": ("VBUFFER_LOAD", 0x17),
    "buffer_store_b32": ("VBUFFER_STORE", 0x1A),
    # VGLOBAL
    "global_load_u16": ("VGLOBAL_LOAD", 0x12),
    "global_load_b32": ("VGLOBAL_LOAD", 0x14),
    "global_load_b64": ("VGLOBAL_LOAD", 0x15),
    "global_load_b128": ("VGLOBAL_LOAD", 0x17),
    "global_store_b8": ("VGLOBAL_STORE", 0x18),
    "global_store_b16": ("VGLOBAL_STORE", 0x19),
    "global_store_b32": ("VGLOBAL_STORE", 0x1A),
    "global_store_b64": ("VGLOBAL_STORE", 0x1B),
    "global_store_b128": ("VGLOBAL_STORE", 0x1D),
    "global_atomic_max_u32": ("VGLOBAL_STORE", 0x3B),
    "global_load_tr_b128": ("VGLOBAL_LOAD", 0x57),
    "global_load_tr_b64": ("VGLOBAL_LOAD", 0x58),
}

VOPD_OPCODES: dict[str, int] = {
    "v_dual_fmaak_f32": 0x01,
    "v_dual_mul_f32": 0x03,
    "v_dual_add_f32": 0x04,
    "v_dual_sub_f32": 0x05,
    "v_dual_mov_b32": 0x08,
    "v_dual_max_num_f32": 0x0A,
}


def encode_instruction_words(
    instruction: Instruction,
    program_counter: int = 0,
    label_offsets: dict[str, int] | None = None,
) -> list[int]:
    kind, opcode = OPCODES[instruction.mnemonic]
    operands = instruction.operands

    if kind == "SOP1":
        destination, source = operands
        source_code, literal = encode_source_operand(source, allow_vgpr=False)
        word = 0xBE800000 | (encode_scalar_destination(destination) << 16) | (opcode << 8) | source_code
        return [word] if literal is None else [word, literal]

    if kind == "SOP1_BARRIER":
        source_code, _ = encode_source_operand(operands[0], allow_vgpr=False)
        return [0xBE800000 | (opcode << 8) | source_code]

    if kind == "SOP2":
        destination, source0, source1 = operands
        code0, literal0 = encode_source_operand(source0, allow_vgpr=False)
        code1, literal1 = encode_source_operand(source1, allow_vgpr=False)
        if literal0 is not None and literal1 is not None and literal0 != literal1:
            raise ValueError(f"SOP2 allows at most one unique literal: {instruction}")
        literal = literal0 if literal0 is not None else literal1
        word = 0x80000000 | (opcode << 23) | (encode_scalar_destination(destination) << 16) | (code1 << 8) | code0
        return [word] if literal is None else [word, literal]

    if kind == "SOPC":
        source0, source1 = operands
        code0, literal0 = encode_source_operand(source0, allow_vgpr=False)
        code1, literal1 = encode_source_operand(source1, allow_vgpr=False)
        if literal0 is not None and literal1 is not None and literal0 != literal1:
            raise ValueError(f"SOPC allows at most one unique literal: {instruction}")
        literal = literal0 if literal0 is not None else literal1
        word = 0xBF000000 | (opcode << 16) | (code1 << 8) | code0
        return [word] if literal is None else [word, literal]

    if kind == "SOPP":
        return [0xBF800000 | (opcode << 16) | (int(operands[0]) & 0xFFFF)]

    if kind == "SOPP_EMPTY":
        return [0xBF800000 | (opcode << 16)]

    if kind == "SOPP_BRANCH":
        target = operands[0]
        if label_offsets is None:
            delta = 0
        else:
            target_name = target.name if isinstance(target, Label) else str(target)
            byte_delta = label_offsets[target_name] - (program_counter + 4)
            delta = byte_delta // 4
            if not (-32768 <= delta <= 32767):
                raise ValueError(f"Branch target {target_name} out of 16-bit signed range: {delta}")
        return [0xBF800000 | (opcode << 16) | (delta & 0xFFFF)]

    if kind == "SMEM":
        data_register, base_register, offset = operands
        offset_value = int(offset)
        assert isinstance(data_register, Register) and data_register.kind == "s", f"SMEM data must be SGPR: {instruction}"
        assert isinstance(base_register, Register) and base_register.kind == "s" and (base_register.index % 2 == 0), (
            f"SMEM base must be 2-aligned SGPR pair: {instruction}"
        )
        assert 0 <= offset_value <= 0xFFFFFF, f"SMEM offset out of 24-bit range: {offset_value}"
        word0 = 0xF4000000 | (opcode << 13) | (data_register.index << 6) | (base_register.index >> 1)
        word1 = 0xF8000000 | (offset_value & 0x00FFFFFF)
        return [word0, word1]

    if kind == "VOP1":
        destination, source = operands
        assert isinstance(destination, Register) and destination.kind == "v", f"VOP1 destination must be VGPR: {instruction}"
        source_code, literal = encode_source_operand(source, allow_vgpr=True)
        word = 0x7E000000 | (destination.index << 17) | (opcode << 9) | source_code
        return [word] if literal is None else [word, literal]

    if kind == "VOP1_SCALAR_DESTINATION":
        destination, source = operands
        source_code, _ = encode_source_operand(source, allow_vgpr=True)
        return [0x7E000000 | (encode_scalar_destination(destination) << 17) | (opcode << 9) | source_code]

    if kind in ("VOP1_DPP", "VOP2_DPP"):
        if kind == "VOP1_DPP":
            destination, source0 = operands
            word0 = 0x7E000000 | (destination.index << 17) | (opcode << 9) | 0xFA
        else:
            destination, source0, source1 = operands
            assert isinstance(source1, Register) and source1.kind == "v", f"VOP2_DPP source1 must be VGPR: {instruction}"
            word0 = (opcode << 25) | (destination.index << 17) | (source1.index << 9) | 0xFA
        assert isinstance(destination, Register) and destination.kind == "v", f"{kind} destination must be VGPR: {instruction}"
        assert isinstance(source0, Register) and source0.kind == "v", f"{kind} source0 must be VGPR: {instruction}"
        dpp_control = int(instruction.modifier("dpp_control"))
        row_mask = int(instruction.modifier("row_mask", 0xF))
        bank_mask = int(instruction.modifier("bank_mask", 0xF))
        bound_control = int(instruction.modifier("bound_control", 1))
        word1 = (
            (row_mask << 28)
            | (bank_mask << 24)
            | (bound_control << 19)
            | (dpp_control << 8)
            | source0.index
        )
        return [word0, word1]

    if kind in ("VOP2", "VOP2_VCC"):
        destination, source0, source1 = operands[:3]
        assert isinstance(destination, Register) and destination.kind == "v", f"VOP2 destination must be VGPR: {instruction}"
        assert isinstance(source1, Register) and source1.kind == "v", f"VOP2 source1 must be VGPR: {instruction}"
        code0, literal = encode_source_operand(source0, allow_vgpr=True)
        word = (opcode << 25) | (destination.index << 17) | (source1.index << 9) | code0
        return [word] if literal is None else [word, literal]

    if kind == "VOPC":
        _, source0, source1 = operands
        assert isinstance(source1, Register) and source1.kind == "v", f"VOPC source1 must be VGPR: {instruction}"
        code0, literal = encode_source_operand(source0, allow_vgpr=True)
        word = 0x7C000000 | (opcode << 17) | (source1.index << 9) | code0
        return [word] if literal is None else [word, literal]

    if kind in ("VOP3", "VOP3_COMPARE"):
        destination = operands[0]
        sources = operands[1:]
        if kind == "VOP3_COMPARE":
            destination_code = encode_scalar_destination(destination)
        else:
            assert isinstance(destination, Register) and destination.kind == "v", f"VOP3 destination must be VGPR: {instruction}"
            destination_code = destination.index
        codes = [0, 0, 0x80]
        literal = None
        for position, source in enumerate(sources):
            code, value = encode_source_operand(source, allow_vgpr=True)
            codes[position] = code
            if value is not None:
                if literal is not None and literal != value:
                    raise ValueError(f"VOP3 allows at most one unique literal: {instruction}")
                literal = value
        operand_select = int(instruction.modifier("operand_select_mask", 0))
        absolute_mask = int(instruction.modifier("absolute_mask", 0))
        negate_mask = int(instruction.modifier("negate_mask", 0))
        word0 = 0xD4000000 | (opcode << 16) | (operand_select << 11) | (absolute_mask << 8) | destination_code
        word1 = (negate_mask << 29) | (codes[2] << 18) | (codes[1] << 9) | codes[0]
        return [word0, word1] if literal is None else [word0, word1, literal]

    if kind == "VOP3P_WMMA":
        destination, source0, source1, source2 = operands
        assert isinstance(destination, Register) and destination.kind == "v", f"WMMA destination must be VGPR: {instruction}"
        assert isinstance(source0, Register) and source0.kind == "v", f"WMMA source0 must be VGPR: {instruction}"
        assert isinstance(source1, Register) and source1.kind == "v", f"WMMA source1 must be VGPR: {instruction}"
        code0, _ = encode_source_operand(source0, allow_vgpr=True)
        code1, _ = encode_source_operand(source1, allow_vgpr=True)
        code2, _ = encode_source_operand(source2, allow_vgpr=True)
        negate_low = int(instruction.modifier("negate_low_mask", 0))
        # RDNA 4 WMMA fixes op_sel_hi = [1, 1, 1]: bit 14 in word0, bits [28:27] in word1
        word0 = 0xCC000000 | (opcode << 16) | (1 << 14) | destination.index
        word1 = (negate_low << 29) | (0x3 << 27) | (code2 << 18) | (code1 << 9) | code0
        return [word0, word1]

    if kind == "VOPD":
        operation_x, operation_y = operands
        mnemonic_x, destination_x, source_x0, source_x1, *extra_x = operation_x
        mnemonic_y, destination_y, source_y0, source_y1, *extra_y = operation_y
        assert isinstance(destination_x, Register) and destination_x.kind == "v", f"VOPD X destination must be VGPR: {instruction}"
        assert isinstance(destination_y, Register) and destination_y.kind == "v", f"VOPD Y destination must be VGPR: {instruction}"
        assert (destination_x.index & 1) != (destination_y.index & 1), f"VOPD destination parity collision: {instruction}"
        if isinstance(source_x1, Register):
            assert source_x1.kind == "v", f"VOPD X source1 must be VGPR: {instruction}"
        if isinstance(source_y1, Register):
            assert source_y1.kind == "v", f"VOPD Y source1 must be VGPR: {instruction}"
        code_x0, literal_x0 = encode_source_operand(source_x0, allow_vgpr=True)
        code_y0, literal_y0 = encode_source_operand(source_y0, allow_vgpr=True)
        vector_source_x1 = source_x1.index if isinstance(source_x1, Register) else 0
        vector_source_y1 = source_y1.index if isinstance(source_y1, Register) else 0
        literal = None
        for candidate in (
            literal_x0,
            literal_y0,
            *(float_to_bits(v) if isinstance(v, float) else int(v) for v in (*extra_x, *extra_y)),
        ):
            if candidate is not None:
                if literal is not None and literal != candidate:
                    raise ValueError(f"VOPD allows at most one unique literal: {instruction}")
                literal = candidate & 0xFFFFFFFF
        word0 = (
            0xC8000000
            | (VOPD_OPCODES[mnemonic_x] << 22)
            | (VOPD_OPCODES[mnemonic_y] << 17)
            | (vector_source_x1 << 9)
            | code_x0
        )
        word1 = (destination_x.index << 24) | ((destination_y.index >> 1) << 17) | (vector_source_y1 << 9) | code_y0
        return [word0, word1] if literal is None else [word0, word1, literal]

    if kind == "DS_LOAD":
        destination, address = operands
        offset = int(instruction.modifier("offset", 0))
        assert 0 <= offset <= 0xFFFF, f"DS load offset out of 16-bit unsigned range: {offset}"
        word0 = 0xD8000000 | (opcode << 18) | (offset & 0xFFFF)
        word1 = (destination.index << 24) | address.index
        return [word0, word1]

    if kind == "DS_STORE":
        address, data = operands
        offset = int(instruction.modifier("offset", 0))
        assert 0 <= offset <= 0xFFFF, f"DS store offset out of 16-bit unsigned range: {offset}"
        word0 = 0xD8000000 | (opcode << 18) | (offset & 0xFFFF)
        word1 = (data.index << 8) | address.index
        return [word0, word1]

    if kind in ("VBUFFER_LOAD", "VBUFFER_STORE"):
        data, vector_address, resource, scalar_offset = operands
        offset = int(instruction.modifier("offset", 0))
        assert isinstance(resource, Register) and resource.kind == "s" and (resource.index % 4 == 0), (
            f"VBUFFER resource must be 4-aligned SGPR quad: {instruction}"
        )
        assert -(1 << 23) <= offset < (1 << 24), f"VBUFFER offset out of 24-bit range: {offset}"
        scalar_offset_code, _ = encode_source_operand(scalar_offset, allow_vgpr=False)
        word0 = 0xC4000000 | (opcode << 14) | scalar_offset_code
        # Bit 30 = offen, bit 23 = RDNA 4 default VBUFFER cache policy flag
        word1 = 0x40800000 | ((resource.index >> 2) << 11) | data.index
        word2 = ((offset & 0xFFFFFF) << 8) | vector_address.index
        return [word0, word1, word2]

    if kind == "VGLOBAL_LOAD":
        destination, vector_address, scalar_address = operands
        offset = int(instruction.modifier("offset", 0))
        assert -(1 << 23) <= offset < (1 << 24), f"VGLOBAL load offset out of 24-bit range: {offset}"
        scalar_address_code = 0x7C if scalar_address.kind == "off" else scalar_address.index
        word0 = 0xEE000000 | (opcode << 14) | scalar_address_code
        word1 = destination.index
        word2 = ((offset & 0xFFFFFF) << 8) | vector_address.index
        return [word0, word1, word2]

    if kind == "VGLOBAL_STORE":
        vector_address, data, scalar_address = operands
        offset = int(instruction.modifier("offset", 0))
        assert -(1 << 23) <= offset < (1 << 24), f"VGLOBAL store offset out of 24-bit range: {offset}"
        scalar_address_code = 0x7C if scalar_address.kind == "off" else scalar_address.index
        word0 = 0xEE000000 | (opcode << 14) | scalar_address_code
        word1 = data.index << 23
        word2 = ((offset & 0xFFFFFF) << 8) | vector_address.index
        return [word0, word1, word2]

    raise ValueError(f"Unknown instruction format {kind} for {instruction.mnemonic}")


def format_instruction(instruction: Instruction) -> str:
    kind, _ = OPCODES[instruction.mnemonic]
    operands = instruction.operands

    if kind == "SOPP_EMPTY":
        return instruction.mnemonic
    if kind == "SOPP":
        value = int(operands[0])
        if instruction.mnemonic == "s_barrier_wait":
            return f"s_barrier_wait {value}"
        return f"{instruction.mnemonic} 0x{value & 0xFFFF:x}"
    if kind == "SOP1_BARRIER":
        return f"s_barrier_signal {operands[0]}"
    if kind == "SMEM":
        data, base, offset = operands
        return f"{instruction.mnemonic} {data}, {base}, 0x{int(offset):x}"
    if kind in ("VOP1_DPP", "VOP2_DPP"):
        dpp_control = int(instruction.modifier("dpp_control"))
        row_mask = int(instruction.modifier("row_mask", 0xF))
        bank_mask = int(instruction.modifier("bank_mask", 0xF))
        bound_control = int(instruction.modifier("bound_control", 1))
        if dpp_control < 0x100:
            quad = [(dpp_control >> (2 * bit)) & 3 for bit in range(4)]
            mode = f"quad_perm:[{quad[0]},{quad[1]},{quad[2]},{quad[3]}]"
        elif 0x160 <= dpp_control <= 0x16F:
            mode = f"row_xmask:{dpp_control & 0xF}"
        else:
            raise ValueError(f"Unsupported DPP control 0x{dpp_control:x}")
        rendered_operands = ", ".join(str(operand) for operand in operands)
        return f"{instruction.mnemonic} {rendered_operands} {mode} row_mask:0x{row_mask:x} bank_mask:0x{bank_mask:x} bound_ctrl:{bound_control}"
    if kind == "VOP3":
        absolute_mask = int(instruction.modifier("absolute_mask", 0))
        operand_select = int(instruction.modifier("operand_select_mask", 0))
        rendered = [format_operand(operands[0])]
        for position, source in enumerate(operands[1:]):
            text = format_operand(source)
            if (absolute_mask >> position) & 1:
                text = f"|{text}|"
            rendered.append(text)
        suffix = " op_sel:[0,0,1]" if (operand_select & 0x8) else ""
        return f"{instruction.mnemonic} {', '.join(rendered)}{suffix}"
    if kind == "VOP3P_WMMA":
        negate_low = int(instruction.modifier("negate_low_mask", 0))
        rendered = ", ".join(format_operand(operand) for operand in operands)
        if negate_low:
            bits = [(negate_low >> bit) & 1 for bit in range(3)]
            return f"{instruction.mnemonic} {rendered} neg_lo:[{bits[0]},{bits[1]},{bits[2]}]"
        return f"{instruction.mnemonic} {rendered}"
    if kind == "VOPD":
        def format_half(half: tuple[Any, ...]) -> str:
            mnemonic, destination, source0, source1, *extra = half
            if mnemonic == "v_dual_mov_b32":
                return f"{mnemonic} {destination}, {format_operand(source0)}"
            parts = [str(destination), format_operand(source0), str(source1)]
            for value in extra:
                parts.append(format_operand(value))
            return f"{mnemonic} {', '.join(parts)}"

        return f"{format_half(operands[0])} :: {format_half(operands[1])}"
    if kind in ("DS_LOAD", "DS_STORE"):
        offset = int(instruction.modifier("offset", 0))
        suffix = f" offset:{offset}" if offset else ""
        return f"{instruction.mnemonic} {operands[0]}, {operands[1]}{suffix}"
    if kind in ("VBUFFER_LOAD", "VBUFFER_STORE"):
        data, vector_address, resource, scalar_offset = operands
        offset = int(instruction.modifier("offset", 0))
        suffix = f" offset:{offset}" if offset else ""
        return f"{instruction.mnemonic} {data}, {vector_address}, {resource}, {format_operand(scalar_offset)} offen{suffix}"
    if kind in ("VGLOBAL_LOAD", "VGLOBAL_STORE"):
        offset = int(instruction.modifier("offset", 0))
        suffix = f" offset:{offset}" if offset else ""
        return f"{instruction.mnemonic} {operands[0]}, {operands[1]}, {operands[2]}{suffix}"
    return f"{instruction.mnemonic} {', '.join(format_operand(operand) for operand in operands)}"


def encode_program(items: Sequence[Instruction | Label]) -> bytes:
    label_offsets: dict[str, int] = {}
    program_counter = 0
    for item in items:
        if isinstance(item, Label):
            label_offsets[item.name] = program_counter
        else:
            program_counter += 4 * len(encode_instruction_words(item))

    words: list[int] = []
    program_counter = 0
    for item in items:
        if isinstance(item, Label):
            continue
        encoded = encode_instruction_words(item, program_counter, label_offsets)
        words.extend(encoded)
        program_counter += 4 * len(encoded)
    return struct.pack(f"<{len(words)}I", *words)


def _pack_msgpack(value: Any) -> bytes:
    if isinstance(value, bool):
        return b"\xc3" if value else b"\xc2"
    if isinstance(value, int):
        if 0 <= value < 128:
            return bytes([value])
        if value <= 0xFF:
            return struct.pack(">BB", 0xCC, value)
        if value <= 0xFFFF:
            return struct.pack(">BH", 0xCD, value)
        return struct.pack(">BI", 0xCE, value)
    if isinstance(value, str):
        raw = value.encode("utf-8")
        length = len(raw)
        if length < 32:
            return bytes([0xA0 | length]) + raw
        if length <= 0xFF:
            return struct.pack(">BB", 0xD9, length) + raw
        return struct.pack(">BH", 0xDA, length) + raw
    if isinstance(value, list):
        length = len(value)
        header = bytes([0x90 | length]) if length < 16 else struct.pack(">BH", 0xDC, length)
        return header + b"".join(_pack_msgpack(item) for item in value)
    if isinstance(value, dict):
        length = len(value)
        header = bytes([0x80 | length]) if length < 16 else struct.pack(">BH", 0xDE, length)
        return header + b"".join(_pack_msgpack(k) + _pack_msgpack(v) for k, v in value.items())
    raise TypeError(f"Unsupported MsgPack value {value!r}")


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _gnu_hash(name: bytes) -> int:
    value = 5381
    for byte in name:
        value = ((value * 33) + byte) & 0xFFFFFFFF
    return value


def build_amdhsa_metadata(
    name: str,
    arguments: Sequence[KernelArgument],
    kernel_argument_size: int,
    lds_bytes: int,
    vgpr_count: int,
    sgpr_count: int,
    workgroup_size: int,
    architecture: Architecture = Architecture.GFX1200,
) -> dict[str, Any]:
    metadata_arguments = []
    for argument in arguments:
        entry: dict[str, Any] = {
            ".offset": argument.offset,
            ".size": argument.size,
            ".value_kind": "global_buffer" if argument.kind == "ptr" else "by_value",
        }
        if argument.kind == "ptr":
            entry[".address_space"] = "global"
        metadata_arguments.append(entry)

    return {
        "amdhsa.kernels": [
            {
                ".args": metadata_arguments,
                ".group_segment_fixed_size": lds_bytes,
                ".kernarg_segment_align": 8,
                ".kernarg_segment_size": kernel_argument_size,
                ".max_flat_workgroup_size": workgroup_size,
                ".name": name,
                ".private_segment_fixed_size": 0,
                ".sgpr_count": sgpr_count,
                ".symbol": f"{name}.kd",
                ".vgpr_count": vgpr_count,
                ".wavefront_size": 32,
                ".workgroup_processor_mode": 1,
            }
        ],
        "amdhsa.target": architecture.target_triple,
        "amdhsa.version": [1, 2],
    }


def build_hsaco(
    name: str,
    code: bytes,
    arguments: Sequence[KernelArgument],
    kernel_argument_size: int,
    lds_bytes: int,
    vgpr_count: int,
    sgpr_count: int,
    workgroup_size: int,
    enable_tgid_y: bool,
    enable_tgid_z: bool,
    architecture: Architecture = Architecture.GFX1200,
) -> bytes:
    """Emit a standalone AMDHSA COV6 shared-object ELF (.hsaco) for gfx1200 / gfx1201."""
    vgpr_blocks = max(0, math.ceil(max(8, vgpr_count) / 8) - 1)
    # RDNA 4 compute_pgm_rsrc1: denorm_mode_32=3, denorm_mode_16_64=3, wgp_mode=1
    resource1 = 0xE00F0000 | (vgpr_blocks & 0x3F)
    # user_sgpr_count=2 (bits 5:1), enable_tgid_x=1 (bit 7), y (bit 8), z (bit 9)
    resource2 = 0x00000084 | (int(enable_tgid_y) << 8) | (int(enable_tgid_z) << 9)
    # enable_kernarg_segment_ptr (bit 3) | enable_wavefront_size32 (bit 10)
    properties = 0x0408

    metadata = build_amdhsa_metadata(
        name=name,
        arguments=arguments,
        kernel_argument_size=kernel_argument_size,
        lds_bytes=lds_bytes,
        vgpr_count=vgpr_count,
        sgpr_count=sgpr_count,
        workgroup_size=workgroup_size,
        architecture=architecture,
    )

    note_descriptor = _pack_msgpack(metadata)
    note_name = b"AMDGPU\x00"
    note_section = (
        struct.pack("<III", len(note_name), len(note_descriptor), 32)  # NT_AMDGPU_METADATA = 32
        + note_name.ljust(_align_up(len(note_name), 4), b"\x00")
        + note_descriptor.ljust(_align_up(len(note_descriptor), 4), b"\x00")
    )

    kernel_name_bytes = name.encode("utf-8")
    kd_name_bytes = f"{name}.kd".encode("utf-8")
    dynstr = b"\x00" + kernel_name_bytes + b"\x00" + kd_name_bytes + b"\x00"
    kernel_name_offset = 1
    kd_name_offset = 1 + len(kernel_name_bytes) + 1

    # Layout: EHDR(64) + 7 PHDRs(392) = 456 -> .note @ 0x200
    program_header_count = 7
    note_offset = 0x200
    dynsym_offset = _align_up(note_offset + len(note_section), 8)
    dynsym_size = 3 * 24

    # Single-bucket GNU hash and SysV hash covering symbols 1 and 2
    gnu_hash_offset = _align_up(dynsym_offset + dynsym_size, 8)
    h1 = _gnu_hash(kernel_name_bytes)
    h2 = _gnu_hash(kd_name_bytes)
    bloom = (1 << (h1 & 63)) | (1 << ((h1 >> 6) & 63)) | (1 << (h2 & 63)) | (1 << ((h2 >> 6) & 63))
    gnu_hash = struct.pack("<IIIIQIII", 1, 1, 1, 6, bloom, 1, h1 & ~1, h2 | 1)

    sysv_hash_offset = _align_up(gnu_hash_offset + len(gnu_hash), 4)
    # 1 bucket -> chain 2 -> 1 -> 0
    sysv_hash = struct.pack("<IIIIII", 1, 3, 2, 0, 0, 1)

    dynstr_offset = sysv_hash_offset + len(sysv_hash)
    rodata_offset = _align_up(dynstr_offset + len(dynstr), 64)
    rodata_size = 64
    ro_segment_end = rodata_offset + rodata_size

    text_file_offset = _align_up(ro_segment_end, 256)
    text_virtual_address = text_file_offset + 0x1000
    text_size = len(code)

    dynamic_file_offset = _align_up(text_file_offset + text_size, 8)
    dynamic_virtual_address = dynamic_file_offset + 0x2000

    # RDNA 4 compute_pgm_rsrc3 bits [11:4] = instruction prefetch size in 128-byte cache lines
    prefetch_lines = min(0x3F, max(1, (len(code) + 127) // 128))
    resource3 = prefetch_lines << 4
    entry_byte_offset = text_virtual_address - rodata_offset
    rodata = struct.pack(
        "<IIQQ20xIIIHH4x",
        lds_bytes,
        0,
        kernel_argument_size,
        entry_byte_offset,
        resource3,
        resource1,
        resource2,
        properties,
        0,
    )

    dynsym = b"".join(
        [
            struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0),
            struct.pack("<IBBHQQ", kernel_name_offset, (1 << 4) | 2, 3, 7, text_virtual_address, text_size),
            struct.pack("<IBBHQQ", kd_name_offset, (1 << 4) | 1, 0, 6, rodata_offset, rodata_size),
        ]
    )

    dynamic_entries = [
        (6, dynsym_offset),        # DT_SYMTAB
        (11, 24),                  # DT_SYMENT
        (5, dynstr_offset),        # DT_STRTAB
        (10, len(dynstr)),         # DT_STRSZ
        (0x6FFFFEF5, gnu_hash_offset),  # DT_GNU_HASH
        (4, sysv_hash_offset),     # DT_HASH
        (0, 0),                    # DT_NULL
    ]
    dynamic = b"".join(struct.pack("<QQ", tag, value) for tag, value in dynamic_entries)
    dynamic_size = len(dynamic)

    section_names = [
        b"",
        b".note",
        b".dynsym",
        b".gnu.hash",
        b".hash",
        b".dynstr",
        b".rodata",
        b".text",
        b".dynamic",
        b".symtab",
        b".strtab",
        b".shstrtab",
    ]
    shstrtab = bytearray()
    name_offsets: list[int] = []
    for section_name in section_names:
        name_offsets.append(len(shstrtab))
        shstrtab.extend(section_name + b"\x00")
    shstrtab_bytes = bytes(shstrtab)
    symtab_offset = _align_up(dynamic_file_offset + dynamic_size, 8)
    strtab_offset = symtab_offset + dynsym_size
    shstrtab_offset = strtab_offset + len(dynstr)
    section_header_offset = _align_up(shstrtab_offset + len(shstrtab_bytes), 8)

    # ELF64 Header (OSABI=64 AMDGPU_HSA, ABIVERSION=4 COV6, EM_AMDGPU=224)
    identification = b"\x7fELF\x02\x01\x01\x40\x04" + b"\x00" * 7
    elf_header = struct.pack(
        "<16sHHIQQQIHHHHHH",
        identification,
        3,                        # ET_DYN
        224,                      # EM_AMDGPU
        1,
        0,
        64,
        section_header_offset,
        architecture.elf_flags,
        64,
        56,
        program_header_count,
        64,
        len(section_names),
        len(section_names) - 1,
    )

    def program_header(
        segment_type: int,
        flags: int,
        offset: int,
        virtual_address: int,
        file_size: int,
        memory_size: int,
        alignment: int,
    ) -> bytes:
        return struct.pack("<IIQQQQQQ", segment_type, flags, offset, virtual_address, virtual_address, file_size, memory_size, alignment)

    program_headers = b"".join(
        [
            program_header(6, 4, 64, 64, program_header_count * 56, program_header_count * 56, 8),
            program_header(1, 4, 0, 0, ro_segment_end, ro_segment_end, 0x1000),
            program_header(1, 5, text_file_offset, text_virtual_address, text_size, text_size, 0x1000),
            program_header(1, 6, dynamic_file_offset, dynamic_virtual_address, dynamic_size, dynamic_size, 0x1000),
            program_header(2, 6, dynamic_file_offset, dynamic_virtual_address, dynamic_size, dynamic_size, 8),
            program_header(0x6474E551, 6, 0, 0, 0, 0, 0),
            program_header(4, 4, note_offset, note_offset, len(note_section), len(note_section), 4),
        ]
    )

    def section_header(
        name_offset: int,
        section_type: int,
        flags: int,
        address: int,
        offset: int,
        size: int,
        link: int,
        info: int,
        alignment: int,
        entry_size: int,
    ) -> bytes:
        return struct.pack("<IIQQQQIIQQ", name_offset, section_type, flags, address, offset, size, link, info, alignment, entry_size)

    section_headers = b"".join(
        [
            section_header(name_offsets[0], 0, 0, 0, 0, 0, 0, 0, 0, 0),
            section_header(name_offsets[1], 7, 2, note_offset, note_offset, len(note_section), 0, 0, 4, 0),
            section_header(name_offsets[2], 11, 2, dynsym_offset, dynsym_offset, dynsym_size, 5, 1, 8, 24),
            section_header(name_offsets[3], 0x6FFFFFF6, 2, gnu_hash_offset, gnu_hash_offset, len(gnu_hash), 2, 0, 8, 0),
            section_header(name_offsets[4], 5, 2, sysv_hash_offset, sysv_hash_offset, len(sysv_hash), 2, 0, 4, 4),
            section_header(name_offsets[5], 3, 2, dynstr_offset, dynstr_offset, len(dynstr), 0, 0, 1, 0),
            section_header(name_offsets[6], 1, 2, rodata_offset, rodata_offset, rodata_size, 0, 0, 64, 0),
            section_header(name_offsets[7], 1, 6, text_virtual_address, text_file_offset, text_size, 0, 0, 256, 0),
            section_header(name_offsets[8], 6, 3, dynamic_virtual_address, dynamic_file_offset, dynamic_size, 5, 0, 8, 16),
            section_header(name_offsets[9], 2, 0, 0, symtab_offset, dynsym_size, 10, 1, 8, 24),
            section_header(name_offsets[10], 3, 0, 0, strtab_offset, len(dynstr), 0, 0, 1, 0),
            section_header(name_offsets[11], 3, 0, 0, shstrtab_offset, len(shstrtab_bytes), 0, 0, 1, 0),
        ]
    )

    image = bytearray(section_header_offset + len(section_headers))
    segments = [
        (0, elf_header),
        (64, program_headers),
        (note_offset, note_section),
        (dynsym_offset, dynsym),
        (gnu_hash_offset, gnu_hash),
        (sysv_hash_offset, sysv_hash),
        (dynstr_offset, dynstr),
        (rodata_offset, rodata),
        (text_file_offset, code),
        (dynamic_file_offset, dynamic),
        (symtab_offset, dynsym),
        (strtab_offset, dynstr),
        (shstrtab_offset, shstrtab_bytes),
        (section_header_offset, section_headers),
    ]
    for offset, payload in segments:
        image[offset : offset + len(payload)] = payload
    return bytes(image)
