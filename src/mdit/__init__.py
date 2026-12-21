"""mdit: High-performance static C++/CUDA DiT inference engine."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_DLL_HANDLES: list[object] = []

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _candidates: list[Path] = []
    for _env in ("CUDA_PATH", "CUDA_HOME"):
        _val = os.environ.get(_env)
        if _val:
            _candidates.append(Path(_val) / "bin")
            _candidates.append(Path(_val) / "bin" / "x64")
    _nvcc = shutil.which("nvcc")
    if _nvcc:
        _nvcc_bin = Path(_nvcc).resolve().parent
        _candidates.append(_nvcc_bin)
        _candidates.append(_nvcc_bin / "x64")
    _seen: set[str] = set()
    for _dir in _candidates:
        _norm = str(_dir).lower()
        if _norm not in _seen and _dir.is_dir():
            _seen.add(_norm)
            _DLL_HANDLES.append(os.add_dll_directory(str(_dir)))

from . import _native

__all__ = ["_native"]
