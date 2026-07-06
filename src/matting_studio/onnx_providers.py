from __future__ import annotations


def select_onnx_providers(available: set[str], device: str) -> list[str]:
    normalized_device = device.lower()
    if normalized_device == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                "MATTING_STUDIO_DEVICE=cuda was requested, but ONNX Runtime does not expose "
                "CUDAExecutionProvider. Install a CUDA-enabled onnxruntime-gpu environment or set "
                "MATTING_STUDIO_DEVICE=cpu intentionally."
            )
        return ["CUDAExecutionProvider"]
    if normalized_device == "cpu":
        if "CPUExecutionProvider" not in available:
            raise RuntimeError("CPUExecutionProvider is not available in ONNX Runtime.")
        return ["CPUExecutionProvider"]
    raise ValueError(f"Unsupported matting device: {device}.")
