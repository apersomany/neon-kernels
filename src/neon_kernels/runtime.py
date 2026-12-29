from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack, contextmanager
import ctypes
import glob
import os
import struct
import threading
from typing import Any, Callable, Iterator, Sequence

import torch

from .isa import Architecture, Kernel
from .isa.encode import KernelArgument

_ARGUMENT_FORMAT = {"ptr": "Q", "i32": "i", "u32": "I", "f32": "f"}

_ALLOCATION_GUARDS: list[Callable[[], AbstractContextManager[Any]]] = []
_ALLOCATION_GUARD_LOCK = threading.Lock()


def register_allocation_guard(factory: Callable[[], AbstractContextManager[Any]]) -> None:
    """Register a context-manager factory entered around persistent HIP module and weight-cache allocations."""
    with _ALLOCATION_GUARD_LOCK:
        if factory not in _ALLOCATION_GUARDS:
            _ALLOCATION_GUARDS.append(factory)


@contextmanager
def persistent_allocation_context() -> Iterator[None]:
    with _ALLOCATION_GUARD_LOCK:
        guards = list(_ALLOCATION_GUARDS)
    if not guards:
        yield
        return
    with ExitStack() as stack:
        for factory in guards:
            stack.enter_context(factory())
        yield


def _build_argument_packer(arguments: Sequence[KernelArgument], total_size: int) -> struct.Struct:
    parts = ["<"]
    cursor = 0
    for argument in arguments:
        if argument.offset > cursor:
            parts.append(f"{argument.offset - cursor}x")
        parts.append(_ARGUMENT_FORMAT[argument.kind])
        cursor = argument.offset + argument.size
    if total_size > cursor:
        parts.append(f"{total_size - cursor}x")
    return struct.Struct("".join(parts))


class CompiledKernel:
    """Loaded HIP kernel handle with a precomputed kernel-argument packer and thread-local launch descriptors."""

    __slots__ = ("function", "workgroup_size", "packer", "device_index", "_thread_local")

    def __init__(
        self,
        function: ctypes.c_void_p,
        workgroup_size: int,
        packer: struct.Struct,
        device_index: int,
    ) -> None:
        self.function = function
        self.workgroup_size = workgroup_size
        self.packer = packer
        self.device_index = device_index
        self._thread_local = threading.local()

    def thread_launch_descriptor(self) -> tuple[ctypes.Array[ctypes.c_char], ctypes.Array[ctypes.c_void_p]]:
        descriptor = getattr(self._thread_local, "descriptor", None)
        if descriptor is None:
            buffer = ctypes.create_string_buffer(self.packer.size)
            buffer_size = ctypes.c_size_t(self.packer.size)
            extra = (ctypes.c_void_p * 5)(
                ctypes.c_void_p(1),  # HIP_LAUNCH_PARAM_BUFFER_POINTER
                ctypes.cast(buffer, ctypes.c_void_p),
                ctypes.c_void_p(2),  # HIP_LAUNCH_PARAM_BUFFER_SIZE
                ctypes.cast(ctypes.byref(buffer_size), ctypes.c_void_p),
                ctypes.c_void_p(3),  # HIP_LAUNCH_PARAM_END
            )
            self._thread_local.buffer_size = buffer_size
            descriptor = (buffer, extra)
            self._thread_local.descriptor = descriptor
        return descriptor


def detect_architecture(device: int | torch.device | None = None) -> Architecture | None:
    if not torch.cuda.is_available():
        return None
    if isinstance(device, torch.device) and device.type != "cuda":
        return None
    properties = torch.cuda.get_device_properties(device)
    name = getattr(properties, "gcnArchName", "") or ""
    base = name.split(":", 1)[0]
    if base == "gfx1200":
        return Architecture.GFX1200
    if base == "gfx1201":
        return Architecture.GFX1201
    return None


def _load_hip_library() -> ctypes.CDLL:
    try:
        process = ctypes.CDLL(None)
        if hasattr(process, "hipModuleLoadData") and hasattr(process, "hipModuleLaunchKernel"):
            return process
    except OSError:
        pass

    torch_library_directory = os.path.join(os.path.dirname(torch.__file__), "lib")
    candidates = [
        *glob.glob(os.path.join(torch_library_directory, "libamdhip64.so*")),
        "libamdhip64.so",
        "/opt/rocm/lib/libamdhip64.so",
    ]
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    raise RuntimeError("Could not locate libamdhip64.so")


class HipRuntime:
    def __init__(self) -> None:
        self._hip = _load_hip_library()
        self._hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self._hip.hipModuleLoadData.restype = ctypes.c_int
        self._hip.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._hip.hipModuleGetFunction.restype = ctypes.c_int
        self._hip.hipModuleLaunchKernel.argtypes = [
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
        self._hip.hipModuleLaunchKernel.restype = ctypes.c_int

        self._lock = threading.Lock()
        self._modules: dict[tuple[int, object], ctypes.c_void_p] = {}
        self._kernels: dict[tuple[int, object], CompiledKernel] = {}
        self._multi_gpu = torch.cuda.device_count() > 1

    def get_or_compile(
        self,
        key: object,
        builder: Callable[[], Kernel],
        device_index: int | None = None,
    ) -> CompiledKernel:
        if device_index is None:
            device_index = torch.cuda.current_device()
        cache_key = (device_index, key)
        cached = self._kernels.get(cache_key)
        if cached is not None:
            return cached

        with self._lock:
            cached = self._kernels.get(cache_key)
            if cached is not None:
                return cached

            architecture = detect_architecture(device_index)
            if architecture is None:
                raise RuntimeError("neon-kernels requires an AMD RDNA 4 GPU (gfx1200 or gfx1201)")

            kernel = builder()
            hsaco = kernel.to_hsaco(architecture)
            module = ctypes.c_void_p()
            buffer = ctypes.create_string_buffer(hsaco)
            with persistent_allocation_context(), torch.cuda.device(device_index):
                error = self._hip.hipModuleLoadData(ctypes.byref(module), ctypes.cast(buffer, ctypes.c_void_p))
                if error != 0:
                    raise RuntimeError(f"hipModuleLoadData({kernel.name}) failed with hipError={error}")

                function = ctypes.c_void_p()
                error = self._hip.hipModuleGetFunction(ctypes.byref(function), module, kernel.name.encode("utf-8"))
                if error != 0:
                    raise RuntimeError(f"hipModuleGetFunction({kernel.name}) failed with hipError={error}")

            self._modules[cache_key] = module
            compiled = CompiledKernel(
                function,
                kernel.workgroup_size,
                _build_argument_packer(kernel.arguments, kernel.kernel_argument_size),
                device_index,
            )
            self._kernels[cache_key] = compiled
            return compiled

    def launch(
        self,
        compiled: CompiledKernel,
        grid: tuple[int, int, int],
        *values: Any,
        stream_pointer: int = 0,
    ) -> None:
        if stream_pointer == 0:
            stream_pointer = torch.cuda.current_stream(compiled.device_index).cuda_stream
        buffer, extra = compiled.thread_launch_descriptor()
        compiled.packer.pack_into(buffer, 0, *values)
        # Static LDS is baked into the HSACO kernel descriptor; dynamic LDS must stay 0
        if self._multi_gpu and torch.cuda.current_device() != compiled.device_index:
            with torch.cuda.device(compiled.device_index):
                error = self._hip.hipModuleLaunchKernel(
                    compiled.function,
                    grid[0],
                    grid[1],
                    grid[2],
                    compiled.workgroup_size,
                    1,
                    1,
                    0,
                    ctypes.c_void_p(stream_pointer),
                    None,
                    extra,
                )
        else:
            error = self._hip.hipModuleLaunchKernel(
                compiled.function,
                grid[0],
                grid[1],
                grid[2],
                compiled.workgroup_size,
                1,
                1,
                0,
                ctypes.c_void_p(stream_pointer),
                None,
                extra,
            )
        if error != 0:
            raise RuntimeError(f"hipModuleLaunchKernel failed with hipError={error}")


_RUNTIME: HipRuntime | None = None
_RUNTIME_LOCK = threading.Lock()


def get_runtime() -> HipRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        with _RUNTIME_LOCK:
            if _RUNTIME is None:
                _RUNTIME = HipRuntime()
    return _RUNTIME
