from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "birefnet_portrait_fp16.onnx"
DEFAULT_RMBG2_MODEL_PATH = PROJECT_ROOT / "models" / "rmbg2_fp32.onnx"
DEFAULT_VITMATTE_PATH = PROJECT_ROOT / "models" / "vitmatte_small_fp32.onnx"


@dataclass(frozen=True)
class Settings:
    data_dir: Path = DEFAULT_DATA_DIR
    model_path: Path = DEFAULT_MODEL_PATH
    rmbg2_model_path: Path = DEFAULT_RMBG2_MODEL_PATH
    primary_model: str = "birefnet"
    vitmatte_model_path: Path = DEFAULT_VITMATTE_PATH
    device: str = "cuda"
    input_size: int = 1024
    refine_mode: str = "vitmatte"
    gpu_memory_mode: str = "conservative"
    max_upload_bytes: int = 40 * 1024 * 1024

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=_resolve_path(os.getenv("MATTING_STUDIO_DATA_DIR"), DEFAULT_DATA_DIR),
            model_path=_resolve_path(os.getenv("MATTING_STUDIO_MODEL_PATH"), DEFAULT_MODEL_PATH),
            rmbg2_model_path=_resolve_path(os.getenv("MATTING_STUDIO_RMBG2_MODEL_PATH"), DEFAULT_RMBG2_MODEL_PATH),
            primary_model=os.getenv("MATTING_STUDIO_PRIMARY_MODEL", "birefnet").lower(),
            vitmatte_model_path=_resolve_path(os.getenv("MATTING_STUDIO_VITMATTE_MODEL_PATH"), DEFAULT_VITMATTE_PATH),
            device=os.getenv("MATTING_STUDIO_DEVICE", "cuda").lower(),
            input_size=int(os.getenv("MATTING_STUDIO_INPUT_SIZE", "1024")),
            refine_mode=os.getenv("MATTING_STUDIO_REFINE_MODE", "vitmatte").lower(),
            gpu_memory_mode=os.getenv("MATTING_STUDIO_GPU_MEMORY_MODE", "conservative").lower(),
            max_upload_bytes=int(os.getenv("MATTING_STUDIO_MAX_UPLOAD_BYTES", str(40 * 1024 * 1024))),
        )


def _resolve_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
