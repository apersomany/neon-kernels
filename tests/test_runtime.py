from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import struct
import types

import pytest
import torch

from neon_kernels.isa import Architecture, Kernel
from neon_kernels.isa.encode import KernelArgument
from neon_kernels.runtime import (
    CompiledKernel,
    HipRuntime,
    _build_argument_packer,
    detect_architecture,
    get_runtime,
    persistent_allocation_context,
    register_allocation_guard,
)


def test_build_argument_packer_padding_and_types():
    arguments = [
        KernelArgument("count", "i32", 4, 0),
        KernelArgument("pointer", "ptr", 8, 8),
        KernelArgument("scale", "f32", 4, 16),
        KernelArgument("mask", "u32", 4, 20),
    ]
    packer = _build_argument_packer(arguments, 32)
    assert packer.size == 32
    packed = packer.pack(-7, 0x123456789ABCDEF0, 1.5, 0xDEADBEEF)
    assert struct.unpack("<i4xQfI8x", packed) == (-7, 0x123456789ABCDEF0, 1.5, 0xDEADBEEF)


def test_detect_architecture_cpu_and_mocked_gcn_names(monkeypatch):
    assert detect_architecture(torch.device("cpu")) is None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert detect_architecture() is None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for gcn_name, expected in [
        ("gfx1200:sramecc-:xnack-", Architecture.GFX1200),
        ("gfx1201", Architecture.GFX1201),
        ("gfx1100", None),
        ("", None),
    ]:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _device, name=gcn_name: types.SimpleNamespace(gcnArchName=name),
        )
        assert detect_architecture(0) is expected


def test_register_allocation_guard_deduplication_and_nesting():
    events: list[str] = []

    @contextmanager
    def guard_a():
        events.append("enter_a")
        try:
            yield
        finally:
            events.append("exit_a")

    @contextmanager
    def guard_b():
        events.append("enter_b")
        try:
            yield
        finally:
            events.append("exit_b")

    register_allocation_guard(guard_a)
    register_allocation_guard(guard_a)  # idempotent
    register_allocation_guard(guard_b)

    with persistent_allocation_context():
        events.append("body")

    assert events == ["enter_a", "enter_b", "body", "exit_b", "exit_a"]


def test_compiled_kernel_thread_launch_descriptor_is_thread_local():
    packer = struct.Struct("<QQ")
    compiled = CompiledKernel(ctypes.c_void_p(1), 64, packer, 0)
    main_buffer, main_extra = compiled.thread_launch_descriptor()
    assert compiled.thread_launch_descriptor() == (main_buffer, main_extra)

    def worker():
        return compiled.thread_launch_descriptor()

    with ThreadPoolExecutor(max_workers=2) as executor:
        worker_buffer, worker_extra = executor.submit(worker).result()

    assert worker_buffer is not main_buffer
    assert worker_extra is not main_extra


def test_hip_runtime_propagates_hip_errors(monkeypatch):
    class FakeHipLibrary:
        def __init__(self, load_error=0, get_function_error=0, launch_error=0):
            self.hipModuleLoadData = types.SimpleNamespace(argtypes=None, restype=None)
            self.hipModuleGetFunction = types.SimpleNamespace(argtypes=None, restype=None)
            self.hipModuleLaunchKernel = types.SimpleNamespace(argtypes=None, restype=None)
            self._load_error = load_error
            self._get_function_error = get_function_error
            self._launch_error = launch_error

        def __getattr__(self, name):
            raise AttributeError(name)

    def make_fake_runtime(load_error=0, get_function_error=0, launch_error=0):
        fake_hip = FakeHipLibrary(load_error, get_function_error, launch_error)
        fake_hip.hipModuleLoadData = lambda *_args: load_error
        fake_hip.hipModuleGetFunction = lambda *_args: get_function_error
        fake_hip.hipModuleLaunchKernel = lambda *_args: launch_error
        monkeypatch.setattr("neon_kernels.runtime._load_hip_library", lambda: fake_hip)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr("neon_kernels.runtime.detect_architecture", lambda _d=None: Architecture.GFX1200)
        monkeypatch.setattr(torch.cuda, "device", lambda _d: persistent_allocation_context())
        return HipRuntime()

    def build_noop() -> Kernel:
        kernel = Kernel(name="noop", arguments=[("x", "ptr")], workgroup_size=32)
        kernel.wait_kmcnt(0)
        return kernel

    runtime_load_fail = make_fake_runtime(load_error=42)
    with pytest.raises(RuntimeError, match="hipModuleLoadData.*42"):
        runtime_load_fail.get_or_compile("k_load", build_noop, device_index=0)

    runtime_func_fail = make_fake_runtime(get_function_error=7)
    with pytest.raises(RuntimeError, match="hipModuleGetFunction.*7"):
        runtime_func_fail.get_or_compile("k_func", build_noop, device_index=0)

    runtime_launch_fail = make_fake_runtime(launch_error=99)
    compiled = runtime_launch_fail.get_or_compile("k_launch", build_noop, device_index=0)
    with pytest.raises(RuntimeError, match="hipModuleLaunchKernel.*99"):
        runtime_launch_fail.launch(compiled, (1, 1, 1), 0, stream_pointer=1)


@pytest.mark.gpu
def test_multithreaded_get_or_compile_and_concurrent_launch():
    runtime = get_runtime()
    compile_calls = 0

    def build_add_constant() -> Kernel:
        nonlocal compile_calls
        compile_calls += 1
        kernel = Kernel(
            name="thread_safe_add_constant",
            arguments=[("input", "ptr"), ("output", "ptr"), ("bias", "f32")],
            workgroup_size=64,
        )
        s_in, s_out, s_bias = kernel.load_arguments("input", "output", "bias")
        v_offset = kernel.allocate_vgpr(1)
        v_value = kernel.allocate_vgpr(1)
        kernel.v_lshlrev_b32(v_offset, 2, kernel.v_tid)
        kernel.global_load_b32(v_value, v_offset, s_in)
        kernel.wait_loadcnt(0)
        kernel.v_add_f32(v_value, s_bias, v_value)
        kernel.global_store_b32(v_offset, v_value, s_out)
        kernel.wait_storecnt(0)
        return kernel

    unique_key = ("test_runtime_concurrent", id(build_add_constant))
    device_index = torch.cuda.current_device()

    def run_worker(worker_index: int) -> bool:
        compiled = runtime.get_or_compile(unique_key, build_add_constant, device_index=device_index)
        x = torch.arange(64, device="cuda", dtype=torch.float32) + float(worker_index)
        y = torch.empty_like(x)
        stream = torch.cuda.Stream(device=device_index)
        with torch.cuda.stream(stream):
            runtime.launch(compiled, (1, 1, 1), x.data_ptr(), y.data_ptr(), float(worker_index + 1))
        stream.synchronize()
        return bool(torch.allclose(y, x + float(worker_index + 1)))

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run_worker, range(8)))

    assert all(results)
    assert compile_calls == 1
