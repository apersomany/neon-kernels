from __future__ import annotations

import os
import sys

_SOURCE_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
if os.path.isdir(_SOURCE_DIRECTORY) and _SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, _SOURCE_DIRECTORY)

from neon_kernels.comfyui import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    NeonPatchModel,
    register_comfyui_attention,
)

register_comfyui_attention()

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "NeonPatchModel",
]
