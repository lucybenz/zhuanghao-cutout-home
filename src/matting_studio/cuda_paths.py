from __future__ import annotations

import os
import site
import sys
from pathlib import Path

_ADDED_DLL_DIR_HANDLES: list[object] = []


def discover_nvidia_cuda_bin_dirs(site_package_dirs: list[Path] | None = None) -> list[Path]:
    roots = site_package_dirs if site_package_dirs is not None else _default_site_package_dirs()
    discovered: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        nvidia_root = Path(root) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for package_dir in sorted(nvidia_root.iterdir()):
            bin_dir = package_dir / "bin"
            if bin_dir.is_dir() and bin_dir not in seen:
                discovered.append(bin_dir)
                seen.add(bin_dir)
    return discovered


def prepare_nvidia_cuda_dll_search_path() -> list[Path]:
    dirs = discover_nvidia_cuda_bin_dirs()
    if not dirs:
        return []

    existing_path = os.environ.get("PATH", "")
    existing_parts = [Path(part) for part in existing_path.split(os.pathsep) if part]
    missing_dirs = [path for path in dirs if path not in existing_parts]
    if missing_dirs:
        os.environ["PATH"] = os.pathsep.join(str(path) for path in missing_dirs) + os.pathsep + existing_path

    add_dll_directory = getattr(os, "add_dll_directory", None)
    if callable(add_dll_directory):
        for path in missing_dirs:
            _ADDED_DLL_DIR_HANDLES.append(add_dll_directory(str(path)))
    return dirs


def _default_site_package_dirs() -> list[Path]:
    candidates: list[str] = []
    try:
        candidates.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        candidates.append(site.getusersitepackages())
    except Exception:
        pass
    candidates.extend(sys.path)
    result: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path in seen:
            continue
        result.append(path)
        seen.add(path)
    return result
