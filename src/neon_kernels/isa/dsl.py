from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from .encode import (
    EXEC_LO,
    NULL,
    OFF,
    TTMP7,
    TTMP9,
    VCC_LO,
    Architecture,
    Instruction,
    KernelArgument,
    Label,
    VOPD_OPCODES,
    build_amdhsa_metadata,
    build_hsaco,
    encode_program,
    format_instruction,
    Register,
)

_VALID_ARGUMENT_KINDS = frozenset({"ptr", "i32", "u32", "f32"})


class RegisterPool:
    def __init__(self, kind: str, limit: int, reserved: Sequence[int] = ()):
        self.kind = kind
        self.limit = limit
        self.used = [False] * limit
        for slot in reserved:
            self.used[slot] = True
        self.high_water_mark = (max(reserved) + 1) if reserved else 0

    def allocate(self, count: int = 1, align: int | None = None) -> Register:
        if align is None:
            align = 1 if count == 1 else (2 if count == 2 else 4)
        for start in range(0, self.limit - count + 1, align):
            if not any(self.used[start : start + count]):
                for slot in range(start, start + count):
                    self.used[slot] = True
                if start + count > self.high_water_mark:
                    self.high_water_mark = start + count
                return Register(self.kind, start, count)
        raise RuntimeError(
            f"Out of {self.kind.upper()}GPRs: requested {count} (align={align}), "
            f"used={sum(self.used)}/{self.limit}, high_water_mark={self.high_water_mark}"
        )

    def free(self, register: Register) -> None:
        for slot in range(register.index, register.index + register.count):
            if not self.used[slot]:
                raise RuntimeError(f"Double free of {self.kind}{slot}")
            self.used[slot] = False


class RegisterGrid:
    def __init__(self, shape: tuple[int, ...], width: int, blocks: list[Register]):
        self.shape = shape
        self.width = width
        self._blocks = blocks

    def __getitem__(self, coordinates: int | tuple[int, ...]) -> Register:
        if isinstance(coordinates, int):
            coordinates = (coordinates,)
        flat = 0
        for coordinate, extent in zip(coordinates, self.shape):
            if not (0 <= coordinate < extent):
                raise IndexError(f"Index {coordinates} out of range for shape {self.shape}")
            flat = flat * extent + coordinate
        return self._blocks[flat]

    @property
    def all_blocks(self) -> list[Register]:
        return self._blocks


class Kernel:
    def __init__(
        self,
        name: str,
        arguments: Sequence[tuple[str, str]],
        workgroup_size: int = 256,
        lds_bytes: int = 0,
        enable_tgid_y: bool = False,
        enable_tgid_z: bool = False,
        maximum_vgprs: int = 256,
    ):
        self.name = name
        self.workgroup_size = workgroup_size
        self.lds_bytes = lds_bytes
        self.enable_tgid_y = enable_tgid_y
        self.enable_tgid_z = enable_tgid_z

        # COV6 RDNA 4 ABI: s[0:1]=kernarg_ptr, v0=workitem_id_x, ttmp9=tgid_x, ttmp7=tgid_y|(tgid_z<<16)
        self.s_kernel_arguments = Register("s", 0, 2)
        self._v_tid = Register("v", 0, 1)
        self._tid_released = False
        self.s_tgid_x = TTMP9
        self.s_tgid_y: Register | None = None
        self.s_tgid_z: Register | None = None

        self.vgpr_pool = RegisterPool("v", maximum_vgprs, reserved=[0])
        self.sgpr_pool = RegisterPool("s", 104, reserved=[0, 1])

        self.arguments: list[KernelArgument] = []
        offset = 0
        for argument_name, argument_kind in arguments:
            if argument_kind not in _VALID_ARGUMENT_KINDS:
                raise ValueError(
                    f"Invalid kernel argument kind {argument_kind!r} for {argument_name!r}; "
                    f"expected one of {sorted(_VALID_ARGUMENT_KINDS)}"
                )
            size = 8 if argument_kind == "ptr" else 4
            offset = (offset + size - 1) & ~(size - 1)
            self.arguments.append(KernelArgument(argument_name, argument_kind, size, offset))
            offset += size
        self.kernel_argument_size = (offset + 7) & ~7
        self.argument_map = {argument.name: argument for argument in self.arguments}

        self.items: list[Instruction | Label] = []
        self._label_counter = 0

        if enable_tgid_y:
            self.s_tgid_y = self.allocate_sgpr(1)
            self.s_and_b32(self.s_tgid_y, TTMP7, 0xFFFF)
        if enable_tgid_z:
            self.s_tgid_z = self.allocate_sgpr(1)
            self.s_lshr_b32(self.s_tgid_z, TTMP7, 16)

    @property
    def v_tid(self) -> Register:
        if self._tid_released:
            raise RuntimeError("kernel.v_tid (v0) has already been released via release_tid()")
        return self._v_tid

    def release_tid(self) -> None:
        """Release v0 (workitem_id_x) back to the VGPR pool after thread-index setup."""
        if self._tid_released:
            raise RuntimeError("kernel.v_tid (v0) was already released")
        self._tid_released = True
        self.vgpr_pool.free(self._v_tid)

    def allocate_vgpr(self, count: int = 1, align: int | None = None) -> Register:
        return self.vgpr_pool.allocate(count, align)

    def free_vgpr(self, register: Register | RegisterGrid) -> None:
        if isinstance(register, RegisterGrid):
            for block in register.all_blocks:
                self.vgpr_pool.free(block)
        else:
            self.vgpr_pool.free(register)

    def allocate_vgpr_grid(self, shape: tuple[int, ...], width: int = 1, align: int | None = None) -> RegisterGrid:
        total = 1
        for extent in shape:
            total *= extent
        return RegisterGrid(shape, width, [self.allocate_vgpr(width, align) for _ in range(total)])

    def allocate_sgpr(self, count: int = 1, align: int | None = None) -> Register:
        return self.sgpr_pool.allocate(count, align)

    def free_sgpr(self, register: Register) -> None:
        self.sgpr_pool.free(register)

    @contextmanager
    def vgprs(self, count: int = 1, align: int | None = None) -> Iterator[Register]:
        register = self.allocate_vgpr(count, align)
        try:
            yield register
        finally:
            self.free_vgpr(register)

    @contextmanager
    def sgprs(self, count: int = 1, align: int | None = None) -> Iterator[Register]:
        register = self.allocate_sgpr(count, align)
        try:
            yield register
        finally:
            self.free_sgpr(register)

    def emit(self, mnemonic: str, *operands: Any, **modifiers: Any) -> None:
        self.items.append(Instruction(mnemonic, operands, tuple(modifiers.items())))

    def new_label(self, prefix: str = "L") -> Label:
        self._label_counter += 1
        return Label(f".{prefix}_{self._label_counter}")

    def place_label(self, label: Label | str) -> Label:
        placed = label if isinstance(label, Label) else Label(label)
        self.items.append(placed)
        return placed

    # --- Waitcnt and barriers ---
    def wait_loadcnt(self, count: int = 0) -> None:
        self.emit("s_wait_loadcnt", count)

    def wait_storecnt(self, count: int = 0) -> None:
        self.emit("s_wait_storecnt", count)

    def wait_dscnt(self, count: int = 0) -> None:
        self.emit("s_wait_dscnt", count)

    def wait_kmcnt(self, count: int = 0) -> None:
        self.emit("s_wait_kmcnt", count)

    def barrier_signal(self) -> None:
        self.emit("s_barrier_signal", -1)

    def barrier_wait(self) -> None:
        self.emit("s_barrier_wait", -1)

    def lds_barrier(self) -> None:
        self.wait_dscnt(0)
        self.barrier_signal()
        self.barrier_wait()

    # --- Kernel arguments & Scalar ALU ---
    def load_argument(self, name: str, destination: Register | None = None) -> Register:
        argument = self.argument_map[name]
        if argument.size == 8:
            target = destination or self.allocate_sgpr(2, align=2)
            self.s_load_b64(target, self.s_kernel_arguments, argument.offset)
        else:
            target = destination or self.allocate_sgpr(1)
            self.s_load_b32(target, self.s_kernel_arguments, argument.offset)
        return target

    def load_arguments(self, *names: str) -> tuple[Register, ...]:
        loaded = tuple(self.load_argument(name) for name in names)
        self.wait_kmcnt(0)
        return loaded

    def s_load_b32(self, destination: Register, base: Register, offset: int = 0) -> None:
        self.emit("s_load_b32", destination, base, offset)

    def s_load_b64(self, destination: Register, base: Register, offset: int = 0) -> None:
        self.emit("s_load_b64", destination, base, offset)

    def s_load_b128(self, destination: Register, base: Register, offset: int = 0) -> None:
        self.emit("s_load_b128", destination, base, offset)

    def s_mov_b32(self, destination: Register, source: Any) -> None:
        self.emit("s_mov_b32", destination, source)

    def s_and_saveexec_b32(self, destination: Register, source: Register) -> None:
        self.emit("s_and_saveexec_b32", destination, source)

    def s_add_u32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_add_co_u32", destination, a, b)

    def s_add_co_u32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_add_co_u32", destination, a, b)

    def s_add_co_ci_u32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_add_co_ci_u32", destination, a, b)

    def s_sub_u32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_sub_co_u32", destination, a, b)

    def s_mul_i32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_mul_i32", destination, a, b)

    def s_mul_hi_u32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_mul_hi_u32", destination, a, b)

    def s_min_u32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_min_u32", destination, a, b)

    def s_min_i32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_min_i32", destination, a, b)

    def s_max_u32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_max_u32", destination, a, b)

    def s_and_b32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_and_b32", destination, a, b)

    def s_or_b32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_or_b32", destination, a, b)

    def s_xor_b32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_xor_b32", destination, a, b)

    def s_lshl_b32(self, destination: Register, a: Any, shift: Any) -> None:
        self.emit("s_lshl_b32", destination, a, shift)

    def s_lshl_b64(self, destination: Register, a: Register, shift: Any) -> None:
        self.emit("s_lshl_b64", destination, a, shift)

    def s_lshr_b32(self, destination: Register, a: Any, shift: Any) -> None:
        self.emit("s_lshr_b32", destination, a, shift)

    def s_cselect_b32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("s_cselect_b32", destination, a, b)

    def s_cmp_lt_u32(self, a: Any, b: Any) -> None:
        self.emit("s_cmp_lt_u32", a, b)

    def s_cmp_lt_i32(self, a: Any, b: Any) -> None:
        self.emit("s_cmp_lt_i32", a, b)

    def s_cmp_eq_u32(self, a: Any, b: Any) -> None:
        self.emit("s_cmp_eq_u32", a, b)

    def s_cmp_ge_u32(self, a: Any, b: Any) -> None:
        self.emit("s_cmp_ge_u32", a, b)

    def s_bitcmp1_b32(self, a: Any, bit: Any) -> None:
        self.emit("s_bitcmp1_b32", a, bit)

    def s_branch(self, label: Label) -> None:
        self.emit("s_branch", label)

    def s_cbranch_scc0(self, label: Label) -> None:
        self.emit("s_cbranch_scc0", label)

    def s_cbranch_scc1(self, label: Label) -> None:
        self.emit("s_cbranch_scc1", label)

    def s_cbranch_vccz(self, label: Label) -> None:
        self.emit("s_cbranch_vccz", label)

    def s_cbranch_vccnz(self, label: Label) -> None:
        self.emit("s_cbranch_vccnz", label)

    def s_cbranch_execz(self, label: Label) -> None:
        self.emit("s_cbranch_execz", label)

    def s_add64(self, pointer: Register, offset: Register | int) -> None:
        if isinstance(offset, Register) and offset.count == 2:
            self.s_add_co_u32(pointer[0], pointer[0], offset[0])
            self.s_add_co_ci_u32(pointer[1], pointer[1], offset[1])
        else:
            self.s_add_co_u32(pointer[0], pointer[0], offset)
            self.s_add_co_ci_u32(pointer[1], pointer[1], 0)

    def s_mad_pointer(self, pointer: Register, a: Any, b: Any, shift: int = 0) -> None:
        with self.sgprs(2, align=2) as temporary:
            self.s_mul_i32(temporary[0], a, b)
            self.s_mul_hi_u32(temporary[1], a, b)
            if shift:
                self.s_lshl_b64(temporary, temporary, shift)
            self.s_add64(pointer, temporary)

    @contextmanager
    def if_lt_u32(self, a: Any, b: Any) -> Iterator[None]:
        skip = self.new_label("skip")
        self.s_cmp_lt_u32(a, b)
        self.s_cbranch_scc0(skip)
        yield
        self.place_label(skip)

    @contextmanager
    def exec_mask(self, mask: Register, save_register: Register | None = None) -> Iterator[None]:
        if save_register is not None:
            self.s_and_saveexec_b32(save_register, mask)
            yield
            self.s_mov_b32(EXEC_LO, save_register)
        else:
            with self.sgprs(1) as s_exec_save:
                self.s_and_saveexec_b32(s_exec_save, mask)
                yield
                self.s_mov_b32(EXEC_LO, s_exec_save)

    @contextmanager
    def if_lane_lt_u32(self, value: Any, limit: Any) -> Iterator[None]:
        with self.sgprs(2) as s_exec:
            self.v_cmp_lt_u32_e64(s_exec[0], value, limit)
            self.s_and_saveexec_b32(s_exec[1], s_exec[0])
            yield
            self.s_mov_b32(EXEC_LO, s_exec[1])

    @contextmanager
    def for_range_u32(self, counter: Register, limit: Any, step: Any, prefix: str = "loop") -> Iterator[None]:
        self.s_mov_b32(counter, 0)
        loop_label = self.place_label(self.new_label(prefix))
        yield
        self.s_add_u32(counter, counter, step)
        self.s_cmp_lt_u32(counter, limit)
        self.s_cbranch_scc1(loop_label)

    # --- VBUFFER / VGLOBAL / LDS ---
    def make_vbuffer_resource(self, destination4: Register, pointer2: Register, byte_count: Any) -> None:
        assert destination4.kind == "s" and destination4.count == 4
        self.s_mov_b32(destination4[0], pointer2[0])
        self.s_and_b32(destination4[1], pointer2[1], 0xFFFF)
        self.s_mov_b32(destination4[2], byte_count)
        # RDNA 4 V# word3: Dst_sel=XYZW (0xFAC), Format=61 (32_32_32_32_UINT), OOB_SELECT=3 (raw offset >= num_records)
        self.s_mov_b32(destination4[3], 0x3003DFAC)

    def buffer_load_b128(
        self, destination: Register, vector_address: Register, resource: Register, scalar_offset: Any = NULL, offset: int = 0
    ) -> None:
        assert destination.count == 4 and resource.count == 4
        self.emit("buffer_load_b128", destination, vector_address, resource, scalar_offset, offset=offset)

    def buffer_store_b32(
        self, data: Register, vector_address: Register, resource: Register, scalar_offset: Any = NULL, offset: int = 0
    ) -> None:
        assert resource.count == 4
        self.emit("buffer_store_b32", data, vector_address, resource, scalar_offset, offset=offset)

    def global_load_u16(self, destination: Register, vector_address: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        self.emit("global_load_u16", destination, vector_address, scalar_address, offset=offset)

    def global_load_b32(self, destination: Register, vector_address: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        self.emit("global_load_b32", destination, vector_address, scalar_address, offset=offset)

    def global_load_b64(self, destination: Register, vector_address: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        assert destination.count == 2
        self.emit("global_load_b64", destination, vector_address, scalar_address, offset=offset)

    def global_load_b128(self, destination: Register, vector_address: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        assert destination.count == 4
        self.emit("global_load_b128", destination, vector_address, scalar_address, offset=offset)

    def global_load_tr_b64(self, destination: Register, vector_address: Register, scalar_address: Register, offset: int = 0) -> None:
        assert destination.count == 2
        self.emit("global_load_tr_b64", destination, vector_address, scalar_address, offset=offset)

    def global_load_tr_b128(self, destination: Register, vector_address: Register, scalar_address: Register, offset: int = 0) -> None:
        assert destination.count == 4
        self.emit("global_load_tr_b128", destination, vector_address, scalar_address, offset=offset)

    def global_store_b8(self, vector_address: Register, data: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        self.emit("global_store_b8", vector_address, data, scalar_address, offset=offset)

    def global_store_b16(self, vector_address: Register, data: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        self.emit("global_store_b16", vector_address, data, scalar_address, offset=offset)

    def global_store_b32(self, vector_address: Register, data: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        self.emit("global_store_b32", vector_address, data, scalar_address, offset=offset)

    def global_store_b64(self, vector_address: Register, data: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        assert data.count == 2
        self.emit("global_store_b64", vector_address, data, scalar_address, offset=offset)

    def global_store_b128(self, vector_address: Register, data: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        assert data.count == 4
        self.emit("global_store_b128", vector_address, data, scalar_address, offset=offset)

    def global_atomic_max_u32(self, vector_address: Register, data: Register, scalar_address: Register = OFF, offset: int = 0) -> None:
        self.emit("global_atomic_max_u32", vector_address, data, scalar_address, offset=offset)

    def ds_load_b32(self, destination: Register, vector_address: Register, offset: int = 0) -> None:
        self.emit("ds_load_b32", destination, vector_address, offset=offset)

    def ds_load_b64(self, destination: Register, vector_address: Register, offset: int = 0) -> None:
        assert destination.count == 2
        self.emit("ds_load_b64", destination, vector_address, offset=offset)

    def ds_load_b128(self, destination: Register, vector_address: Register, offset: int = 0) -> None:
        assert destination.count == 4
        self.emit("ds_load_b128", destination, vector_address, offset=offset)

    def ds_store_b32(self, vector_address: Register, data: Register, offset: int = 0) -> None:
        self.emit("ds_store_b32", vector_address, data, offset=offset)

    def ds_store_b64(self, vector_address: Register, data: Register, offset: int = 0) -> None:
        assert data.count == 2
        self.emit("ds_store_b64", vector_address, data, offset=offset)

    def ds_store_b128(self, vector_address: Register, data: Register, offset: int = 0) -> None:
        assert data.count == 4
        self.emit("ds_store_b128", vector_address, data, offset=offset)

    # --- WMMA ---
    def wmma_bf16(self, destination: Register, a: Register, b: Register, c: Any = None) -> None:
        assert destination.count == 8 and a.count == 4 and b.count == 4
        self.emit("v_wmma_f32_16x16x16_bf16", destination, a, b, destination if c is None else c)

    def wmma_i8(self, destination: Register, a: Register, b: Register, c: Any = None) -> None:
        assert destination.count == 8 and a.count == 2 and b.count == 2
        # neg_lo=[1, 1, 0] selects signed int8 for both A and B on RDNA 4
        self.emit("v_wmma_i32_16x16x16_iu8", destination, a, b, destination if c is None else c, negate_low_mask=0b011)

    def wmma_fp8(self, destination: Register, a: Register, b: Register, c: Any = None) -> None:
        assert destination.count == 8 and a.count == 2 and b.count == 2
        self.emit("v_wmma_f32_16x16x16_fp8_fp8", destination, a, b, destination if c is None else c)

    # --- Vector ALU / SFU / Cross-lane ---
    def v_mov_b32(self, destination: Register, source: Any) -> None:
        self.emit("v_mov_b32_e32", destination, source)

    def v_readfirstlane_b32(self, destination: Register, source: Register) -> None:
        self.emit("v_readfirstlane_b32", destination, source)

    def v_cvt_f32_i32(self, destination: Register, source: Any) -> None:
        self.emit("v_cvt_f32_i32_e32", destination, source)

    def v_cvt_i32_f32(self, destination: Register, source: Any) -> None:
        self.emit("v_cvt_i32_f32_e32", destination, source)

    def v_rndne_f32(self, destination: Register, source: Any) -> None:
        self.emit("v_rndne_f32_e32", destination, source)

    def v_exp_f32(self, destination: Register, source: Any) -> None:
        self.emit("v_exp_f32_e32", destination, source)

    def v_rcp_f32(self, destination: Register, source: Any) -> None:
        self.emit("v_rcp_f32_e32", destination, source)

    def v_rsq_f32(self, destination: Register, source: Any) -> None:
        self.emit("v_rsq_f32_e32", destination, source)

    def v_add_f32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_add_f32_e32", destination, a, b)

    def v_sub_f32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_sub_f32_e32", destination, a, b)

    def v_subrev_f32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_subrev_f32_e32", destination, a, b)

    def v_mul_f32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_mul_f32_e32", destination, a, b)

    def v_max_num_f32(self, destination: Register, a: Any, b: Register, absolute_a: bool = False) -> None:
        if absolute_a:
            self.emit("v_max_num_f32_e64", destination, a, b, absolute_mask=1)
        else:
            self.emit("v_max_num_f32_e32", destination, a, b)

    def v_min_num_f32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_min_num_f32_e32", destination, a, b)

    def v_add_u32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_add_nc_u32_e32", destination, a, b)

    def v_sub_u32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_sub_nc_u32_e32", destination, a, b)

    def v_and_b32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_and_b32_e32", destination, a, b)

    def v_or_b32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_or_b32_e32", destination, a, b)

    def v_xor_b32(self, destination: Register, a: Any, b: Register) -> None:
        self.emit("v_xor_b32_e32", destination, a, b)

    def v_lshlrev_b32(self, destination: Register, shift: Any, value: Register) -> None:
        self.emit("v_lshlrev_b32_e32", destination, shift, value)

    def v_lshrrev_b32(self, destination: Register, shift: Any, value: Register) -> None:
        self.emit("v_lshrrev_b32_e32", destination, shift, value)

    def v_cndmask_b32(self, destination: Register, false_value: Any, true_value: Register) -> None:
        self.emit("v_cndmask_b32_e32", destination, false_value, true_value, VCC_LO)

    def v_cmp_lt_f32(self, a: Any, b: Register) -> None:
        self.emit("v_cmp_lt_f32_e32", VCC_LO, a, b)

    def v_cmp_gt_f32(self, a: Any, b: Register) -> None:
        self.emit("v_cmp_gt_f32_e32", VCC_LO, a, b)

    def v_cmp_gt_u32(self, a: Any, b: Register) -> None:
        self.emit("v_cmp_gt_u32_e32", VCC_LO, a, b)

    def v_cmp_ge_u32(self, a: Any, b: Register) -> None:
        self.emit("v_cmp_ge_u32_e32", VCC_LO, a, b)

    def v_cmp_lt_i32(self, a: Any, b: Register) -> None:
        self.emit("v_cmp_lt_i32_e32", VCC_LO, a, b)

    def v_cmp_gt_i32(self, a: Any, b: Register) -> None:
        self.emit("v_cmp_gt_i32_e32", VCC_LO, a, b)

    def v_cmp_eq_u32(self, a: Any, b: Register) -> None:
        self.emit("v_cmp_eq_u32_e32", VCC_LO, a, b)

    def v_cmp_lt_u32_e64(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("v_cmp_lt_u32_e64", destination, a, b)

    def v_fma_f32(self, destination: Register, a: Any, b: Any, c: Any) -> None:
        self.emit("v_fma_f32", destination, a, b, c)

    def v_perm_b32(self, destination: Register, high: Any, low: Any, selector: Any) -> None:
        self.emit("v_perm_b32", destination, high, low, selector)

    def v_bfe_u32(self, destination: Register, value: Any, bit_offset: Any, bit_width: Any) -> None:
        self.emit("v_bfe_u32", destination, value, bit_offset, bit_width)

    def v_add3_u32(self, destination: Register, a: Any, b: Any, c: Any) -> None:
        self.emit("v_add3_u32", destination, a, b, c)

    def v_lshl_or_b32(self, destination: Register, value: Any, shift: Any, mask: Any) -> None:
        self.emit("v_lshl_or_b32", destination, value, shift, mask)

    def v_mad_u32_u24(self, destination: Register, a: Any, b: Any, c: Any) -> None:
        self.emit("v_mad_u32_u24", destination, a, b, c)

    def v_mul_lo_u32(self, destination: Register, a: Any, b: Any) -> None:
        self.emit("v_mul_lo_u32", destination, a, b)

    def v_med3_f32(self, destination: Register, a: Any, b: Any, c: Any) -> None:
        self.emit("v_med3_num_f32", destination, a, b, c)

    def v_med3_i32(self, destination: Register, a: Any, b: Any, c: Any) -> None:
        self.emit("v_med3_i32", destination, a, b, c)

    def v_cvt_pk_fp8_f32(self, destination: Register, a: Any, b: Any, high_half: bool = False) -> None:
        self.emit("v_cvt_pk_fp8_f32", destination, a, b, operand_select_mask=0x8 if high_half else 0)

    def v_permlane16_b32(self, destination: Register, source: Register, low_mask: Register, high_mask: Register) -> None:
        self.emit("v_permlane16_b32", destination, source, low_mask, high_mask)

    def v_permlanex16_b32(self, destination: Register, source: Register, low_mask: Register, high_mask: Register) -> None:
        self.emit("v_permlanex16_b32", destination, source, low_mask, high_mask)

    def v_mov_b32_dpp(self, destination: Register, source: Register, dpp_control: int, bound_control: int = 1) -> None:
        self.emit("v_mov_b32_dpp", destination, source, dpp_control=dpp_control, bound_control=bound_control)

    def v_add_f32_dpp(
        self,
        destination: Register,
        source0: Register,
        source1: Register,
        dpp_control: int,
        bound_control: int = 1,
    ) -> None:
        self.emit("v_add_f32_dpp", destination, source0, source1, dpp_control=dpp_control, bound_control=bound_control)

    def v_max_num_f32_dpp(
        self,
        destination: Register,
        source0: Register,
        source1: Register,
        dpp_control: int,
        bound_control: int = 1,
    ) -> None:
        self.emit("v_max_num_f32_dpp", destination, source0, source1, dpp_control=dpp_control, bound_control=bound_control)

    # --- Checked VOPD dual-issue ---
    def dual(self, x_operation: tuple[Any, ...], y_operation: tuple[Any, ...]) -> None:
        mnemonic_x, destination_x, source_x0, source_x1, *_ = x_operation
        mnemonic_y, destination_y, source_y0, source_y1, *_ = y_operation
        if mnemonic_x not in VOPD_OPCODES or mnemonic_y not in VOPD_OPCODES:
            raise ValueError(f"Unsupported VOPD pair: {mnemonic_x}, {mnemonic_y}")
        if not (isinstance(destination_x, Register) and destination_x.kind == "v"):
            raise ValueError(f"VOPD X destination must be VGPR: {destination_x}")
        if not (isinstance(destination_y, Register) and destination_y.kind == "v"):
            raise ValueError(f"VOPD Y destination must be VGPR: {destination_y}")
        if source_x1 is not None and not (isinstance(source_x1, Register) and source_x1.kind == "v"):
            raise ValueError(f"VOPD X source1 must be VGPR: {source_x1}")
        if source_y1 is not None and not (isinstance(source_y1, Register) and source_y1.kind == "v"):
            raise ValueError(f"VOPD Y source1 must be VGPR: {source_y1}")
        # RDNA 4 VOPD bank rules: dst odd/even parity must differ, VGPR src0/src1 ports cannot share bank (reg & 3)
        if (destination_x.index & 1) == (destination_y.index & 1):
            raise ValueError(f"VOPD destination parity collision: {destination_x} and {destination_y}")
        if isinstance(source_x0, Register) and source_x0.kind == "v" and isinstance(source_y0, Register) and source_y0.kind == "v":
            if (source_x0.index & 3) == (source_y0.index & 3):
                raise ValueError(f"VOPD source0 bank collision: {source_x0} and {source_y0}")
        if isinstance(source_x1, Register) and isinstance(source_y1, Register):
            if (source_x1.index & 3) == (source_y1.index & 3):
                raise ValueError(f"VOPD source1 bank collision: {source_x1} and {source_y1}")
        scalar_sources = {source for source in (source_x0, source_y0) if isinstance(source, Register) and source.kind != "v"}
        if len(scalar_sources) > 1:
            raise ValueError(f"VOPD allows at most one unique SGPR source across X and Y: {source_x0}, {source_y0}")
        self.emit("v_dual", x_operation, y_operation)

    @property
    def vgpr_count(self) -> int:
        return max(8, (self.vgpr_pool.high_water_mark + 7) & ~7)

    @property
    def sgpr_count(self) -> int:
        return min(106, max(16, self.sgpr_pool.high_water_mark + 6))

    def statistics(self) -> dict[str, int]:
        waves_per_workgroup_per_simd = max(1, self.workgroup_size // 128)
        vgpr_workgroups = min(16, 1536 // self.vgpr_count) // waves_per_workgroup_per_simd
        lds_workgroups = (
            16 // waves_per_workgroup_per_simd
            if self.lds_bytes == 0
            else min(16 // waves_per_workgroup_per_simd, 131072 // self.lds_bytes)
        )
        return {
            "vgprs": self.vgpr_count,
            "sgprs": self.sgpr_count,
            "lds_bytes": self.lds_bytes,
            "waves_per_simd": min(vgpr_workgroups, lds_workgroups) * waves_per_workgroup_per_simd,
        }

    def to_hsaco(self, architecture: Architecture | str = Architecture.GFX1200) -> bytes:
        target = architecture if isinstance(architecture, Architecture) else Architecture(architecture)
        program = [*self.items, Instruction("s_endpgm")]
        return build_hsaco(
            name=self.name,
            code=encode_program(program),
            arguments=self.arguments,
            kernel_argument_size=self.kernel_argument_size,
            lds_bytes=self.lds_bytes,
            vgpr_count=self.vgpr_count,
            sgpr_count=self.sgpr_count,
            workgroup_size=self.workgroup_size,
            enable_tgid_y=self.enable_tgid_y,
            enable_tgid_z=self.enable_tgid_z,
            architecture=target,
        )

    def to_assembly(self, architecture: Architecture | str = Architecture.GFX1200) -> str:
        target = architecture if isinstance(architecture, Architecture) else Architecture(architecture)
        lines: list[str] = []
        for item in self.items:
            if isinstance(item, Label):
                lines.append(f"{item.name}:")
            else:
                lines.append(f"\t{format_instruction(item)}")

        metadata = build_amdhsa_metadata(
            name=self.name,
            arguments=self.arguments,
            kernel_argument_size=self.kernel_argument_size,
            lds_bytes=self.lds_bytes,
            vgpr_count=self.vgpr_count,
            sgpr_count=self.sgpr_count,
            workgroup_size=self.workgroup_size,
            architecture=target,
        )
        kernel_metadata = metadata["amdhsa.kernels"][0]
        arguments_yaml = []
        for entry in kernel_metadata[".args"]:
            if ".address_space" in entry:
                arguments_yaml.append(
                    f"      - .address_space:  {entry['.address_space']}\n"
                    f"        .offset:         {entry['.offset']}\n"
                    f"        .size:           {entry['.size']}\n"
                    f"        .value_kind:     {entry['.value_kind']}"
                )
            else:
                arguments_yaml.append(
                    f"      - .offset:         {entry['.offset']}\n"
                    f"        .size:           {entry['.size']}\n"
                    f"        .value_kind:     {entry['.value_kind']}"
                )
        return (
            f'\t.amdgcn_target "{metadata["amdhsa.target"]}"\n'
            f"\t.amdhsa_code_object_version 6\n"
            f"\t.text\n"
            f"\t.globl {self.name}\n"
            f"\t.p2align 8\n"
            f"\t.type {self.name},@function\n"
            f"{self.name}:\n"
            + "\n".join(lines)
            + f"\n\ts_endpgm\n"
            f".Lfunc_end0:\n"
            f"\t.size {self.name}, .Lfunc_end0-{self.name}\n\n"
            f"\t.rodata\n"
            f"\t.p2align 6\n"
            f"\t.amdhsa_kernel {self.name}\n"
            f"\t\t.amdhsa_group_segment_fixed_size {kernel_metadata['.group_segment_fixed_size']}\n"
            f"\t\t.amdhsa_private_segment_fixed_size {kernel_metadata['.private_segment_fixed_size']}\n"
            f"\t\t.amdhsa_kernarg_size {kernel_metadata['.kernarg_segment_size']}\n"
            f"\t\t.amdhsa_user_sgpr_count 2\n"
            f"\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1\n"
            f"\t\t.amdhsa_system_sgpr_workgroup_id_x 1\n"
            f"\t\t.amdhsa_system_sgpr_workgroup_id_y {int(self.enable_tgid_y)}\n"
            f"\t\t.amdhsa_system_sgpr_workgroup_id_z {int(self.enable_tgid_z)}\n"
            f"\t\t.amdhsa_system_vgpr_workitem_id 0\n"
            f"\t\t.amdhsa_next_free_vgpr {kernel_metadata['.vgpr_count']}\n"
            f"\t\t.amdhsa_next_free_sgpr {kernel_metadata['.sgpr_count']}\n"
            f"\t\t.amdhsa_wavefront_size32 1\n"
            f"\t\t.amdhsa_workgroup_processor_mode {kernel_metadata['.workgroup_processor_mode']}\n"
            f"\t\t.amdhsa_float_denorm_mode_32 3\n"
            f"\t\t.amdhsa_float_denorm_mode_16_64 3\n"
            f"\t.end_amdhsa_kernel\n\n"
            f"\t.amdgpu_metadata\n"
            f"---\n"
            f"amdhsa.kernels:\n"
            f"  - .args:\n"
            + "\n".join(arguments_yaml)
            + f"\n    .group_segment_fixed_size: {kernel_metadata['.group_segment_fixed_size']}\n"
            f"    .kernarg_segment_align: {kernel_metadata['.kernarg_segment_align']}\n"
            f"    .kernarg_segment_size: {kernel_metadata['.kernarg_segment_size']}\n"
            f"    .max_flat_workgroup_size: {kernel_metadata['.max_flat_workgroup_size']}\n"
            f"    .name:           {kernel_metadata['.name']}\n"
            f"    .private_segment_fixed_size: {kernel_metadata['.private_segment_fixed_size']}\n"
            f"    .sgpr_count:     {kernel_metadata['.sgpr_count']}\n"
            f"    .symbol:         {kernel_metadata['.symbol']}\n"
            f"    .vgpr_count:     {kernel_metadata['.vgpr_count']}\n"
            f"    .wavefront_size: {kernel_metadata['.wavefront_size']}\n"
            f"    .workgroup_processor_mode: {kernel_metadata['.workgroup_processor_mode']}\n"
            f"amdhsa.target:   {metadata['amdhsa.target']}\n"
            f"amdhsa.version:\n"
            f"  - 1\n"
            f"  - 2\n"
            f"...\n"
            f"\t.end_amdgpu_metadata\n"
        )
