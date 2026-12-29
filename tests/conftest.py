from __future__ import annotations

import importlib.util
import os
import shutil
import sys

import pytest
import torch.nn.functional as F

import neon_kernels as nk
from neon_kernels import modules as modules_module
from neon_kernels import runtime as runtime_module
from neon_kernels import torch_ops as torch_ops_module


def discover_llvm_tools() -> tuple[str, str] | None:
    """Locate ROCm clang and llvm-objcopy without hardcoded environment paths."""
    candidate_directories: list[str] = []
    environment_bin = os.environ.get("NEON_LLVM_BIN")
    if environment_bin:
        candidate_directories.append(environment_bin)

    rocm_sdk_spec = importlib.util.find_spec("_rocm_sdk_core")
    if rocm_sdk_spec is not None and rocm_sdk_spec.submodule_search_locations:
        for location in rocm_sdk_spec.submodule_search_locations:
            candidate_directories.append(os.path.join(location, "lib", "llvm", "bin"))

    rocm_path = os.environ.get("ROCM_PATH")
    if rocm_path:
        candidate_directories.append(os.path.join(rocm_path, "llvm", "bin"))
    candidate_directories.append("/opt/rocm/llvm/bin")

    for directory in candidate_directories:
        clang_path = os.path.join(directory, "clang")
        objcopy_path = os.path.join(directory, "llvm-objcopy")
        if os.path.isfile(clang_path) and os.path.isfile(objcopy_path):
            return clang_path, objcopy_path

    clang_on_path = shutil.which("clang")
    objcopy_on_path = shutil.which("llvm-objcopy")
    if clang_on_path and objcopy_on_path:
        return clang_on_path, objcopy_on_path
    return None


def ensure_comfyui_importable() -> bool:
    if importlib.util.find_spec("comfy") is not None:
        return True
    for candidate in (
        os.environ.get("COMFYUI_PATH"),
        os.path.expanduser("~/comfyui"),
        os.path.expanduser("~/ComfyUI"),
    ):
        if candidate and os.path.isdir(os.path.join(candidate, "comfy")):
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
            if importlib.util.find_spec("comfy") is not None:
                return True
    return False


_HAS_RDNA4 = nk.is_rdna4_available()
_LLVM_TOOLS = discover_llvm_tools()
_HAS_COMFYUI = ensure_comfyui_importable()

if _HAS_RDNA4 and _HAS_COMFYUI:
    try:
        import comfy_aimdo.control as _aimdo_control

        if _aimdo_control.init():
            _aimdo_control.init_device(0)
    except Exception:
        pass


def pytest_collection_modifyitems(config, items) -> None:
    skip_gpu = pytest.mark.skip(reason="requires an AMD RDNA 4 GPU (gfx1200 or gfx1201)")
    skip_llvm = pytest.mark.skip(reason="requires ROCm clang and llvm-objcopy")
    skip_comfyui = pytest.mark.skip(reason="requires ComfyUI on PYTHONPATH or COMFYUI_PATH")
    for item in items:
        if "gpu" in item.keywords and not _HAS_RDNA4:
            item.add_marker(skip_gpu)
        if "llvm" in item.keywords and _LLVM_TOOLS is None:
            item.add_marker(skip_llvm)
        if "comfyui" in item.keywords and not _HAS_COMFYUI:
            item.add_marker(skip_comfyui)


@pytest.fixture(scope="session")
def llvm_tools() -> tuple[str, str]:
    if _LLVM_TOOLS is None:
        pytest.skip("requires ROCm clang and llvm-objcopy")
    return _LLVM_TOOLS


@pytest.fixture(autouse=True)
def reset_global_state():
    saved_allocation_guards = list(runtime_module._ALLOCATION_GUARDS)
    saved_input_cache_guards = list(modules_module._INPUT_CACHE_GUARDS)
    saved_sdpa = F.scaled_dot_product_attention
    nk.clear_input_cache()
    try:
        yield
    finally:
        nk.clear_input_cache()
        F.scaled_dot_product_attention = torch_ops_module._ORIGINAL_SDPA if saved_sdpa is None else saved_sdpa
        with runtime_module._ALLOCATION_GUARD_LOCK:
            runtime_module._ALLOCATION_GUARDS[:] = saved_allocation_guards
        with modules_module._INPUT_CACHE_GUARD_LOCK:
            modules_module._INPUT_CACHE_GUARDS[:] = saved_input_cache_guards
