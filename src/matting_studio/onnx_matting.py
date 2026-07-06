from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
from PIL import Image

from .cuda_paths import prepare_nvidia_cuda_dll_search_path
from .image_pipeline import MattingBackend, MattingResult
from .onnx_providers import select_onnx_providers

# 第二遍 bbox 放大重推：4K 源图整幅压到 1024 推理时，人物边界只剩少量有效像素，
# 浅色背景×白衣这类低反差边界最先糊掉。第一遍全图定位人物，第二遍只对人物
# bbox（含余量）裁剪重推，边界有效分辨率随裁剪比例提升；人物几乎占满画面时跳过。
ZOOM_PASS_MAX_COVERAGE = 0.85
ZOOM_PASS_MARGIN = 0.08
ZOOM_PASS_BBOX_THRESHOLD = 8


class OnnxRmbgMatting(MattingBackend):
    """ONNX RMBG matting backend used by production captures."""

    def __init__(
        self,
        model_path: Path,
        device: str = "cuda",
        input_size: int = 1024,
        session=None,
        release_after_inference: bool = False,
        lazy_session: bool = False,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        self.model_path = model_path
        self.device = device
        self.input_size = input_size
        self._release_after_inference = release_after_inference
        self._session = session
        self._input_name = None
        self.provider_name = "CUDAExecutionProvider" if device.lower() == "cuda" else None
        if session is not None:
            self._bind_session(session)
        elif not lazy_session:
            self._bind_session(self._create_session(model_path, device))

    @property
    def session_loaded(self) -> bool:
        return self._session is not None

    def matte(self, source: Image.Image) -> MattingResult:
        try:
            rgb = source.convert("RGB")
            alpha = self._infer_alpha(rgb)
            alpha = self._zoom_refine_alpha(rgb, alpha)
            alpha = self._keep_largest_alpha_component(alpha)
            subject = rgb.convert("RGBA")
            subject.putalpha(alpha)
            return MattingResult(mask=alpha, subject=subject, source=f"onnx-rmbg:{self.provider_name}")
        finally:
            if self._release_after_inference:
                self.release_session()

    def _infer_alpha(self, rgb: Image.Image) -> Image.Image:
        tensor = self.preprocess(rgb)
        session = self._ensure_session()
        outputs = session.run(None, {self._input_name: tensor})
        return self.output_to_alpha(outputs[0], rgb.size)

    def _ensure_session(self):
        if self._session is None:
            self._bind_session(self._create_session(self.model_path, self.device))
        return self._session

    def _bind_session(self, session) -> None:
        self._session = session
        self.validate_session_provider(self._resolve_session_providers(), self.device)
        self._input_name = self._session.get_inputs()[0].name
        self.provider_name = getattr(self._session, "provider_name", None) or self._resolve_provider_name()

    def release_session(self) -> None:
        session = self._session
        if session is None:
            return
        close = getattr(session, "close", None)
        if callable(close):
            close()
        self._session = None
        self._input_name = None
        gc.collect()

    def _zoom_refine_alpha(self, rgb: Image.Image, alpha: Image.Image) -> Image.Image:
        bbox = alpha.point(lambda value: 255 if value > ZOOM_PASS_BBOX_THRESHOLD else 0).getbbox()
        if bbox is None:
            return alpha
        width, height = rgb.size
        margin = round(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * ZOOM_PASS_MARGIN)
        left = max(0, bbox[0] - margin)
        top = max(0, bbox[1] - margin)
        right = min(width, bbox[2] + margin)
        bottom = min(height, bbox[3] + margin)
        if right - left >= width * ZOOM_PASS_MAX_COVERAGE and bottom - top >= height * ZOOM_PASS_MAX_COVERAGE:
            return alpha
        zoomed = self._infer_alpha(rgb.crop((left, top, right, bottom)))
        refined = Image.new("L", (width, height), 0)
        refined.paste(zoomed, (left, top))
        return refined

    def preprocess(self, source: Image.Image) -> np.ndarray:
        resized = source.convert("RGB").resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (array - mean) / std
        chw = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32)

    @staticmethod
    def output_to_alpha(output, original_size: tuple[int, int]) -> Image.Image:
        array = np.asarray(output, dtype=np.float32)
        array = np.squeeze(array)
        if array.ndim != 2:
            raise ValueError(f"Expected 2D alpha output after squeeze, got shape {array.shape}.")
        min_value = float(np.min(array))
        max_value = float(np.max(array))
        if min_value >= 0.0 and max_value <= 1.0:
            normalized = array
        else:
            # 输出超出 [0,1] 视为 logits（如 BiRefNet 社区导出），sigmoid 还原概率
            normalized = 1.0 / (1.0 + np.exp(-array))
        alpha = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(alpha, mode="L").resize(original_size, Image.Resampling.BICUBIC)

    @staticmethod
    def _create_session(model_path: Path, device: str):
        if device.lower() == "cuda":
            prepare_nvidia_cuda_dll_search_path()
        import onnxruntime as ort

        providers = select_onnx_providers(set(ort.get_available_providers()), device)
        # CUDA 显存池按需分配：与桌面应用/多模型共卡时避免 arena 贪占导致退统一内存
        providers = [
            (p, {"arena_extend_strategy": "kSameAsRequested"}) if p == "CUDAExecutionProvider" else p
            for p in providers
        ]
        session_options = ort.SessionOptions()
        session_options.log_severity_level = 3

        return ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=providers,
            enable_fallback=False,
        )

    @staticmethod
    def _keep_largest_alpha_component(alpha: Image.Image) -> Image.Image:
        import cv2

        alpha_array = np.asarray(alpha.convert("L"))
        binary = np.where(alpha_array > 16, 255, 0).astype(np.uint8)
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if component_count <= 1:
            return alpha
        component_areas = stats[1:, cv2.CC_STAT_AREA]
        largest_area = int(np.max(component_areas))
        image_area = int(binary.shape[0] * binary.shape[1])
        minimum_area = max(round(image_area * 0.01), round(largest_area * 0.14), 24)
        keep_labels = [
            index + 1
            for index, area in enumerate(component_areas)
            if int(area) >= minimum_area
        ]
        if not keep_labels:
            keep_labels = [1 + int(np.argmax(component_areas))]
        keep = np.where(np.isin(labels, keep_labels), 255, 0).astype(np.uint8)
        keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        filtered = np.where(keep > 0, alpha_array, 0).astype(np.uint8)
        return Image.fromarray(filtered, mode="L")

    @staticmethod
    def select_providers(available: set[str], device: str) -> list[str]:
        return select_onnx_providers(available, device)

    @staticmethod
    def validate_session_provider(session_providers: list[str], device: str) -> None:
        if device.lower() != "cuda":
            return
        if not session_providers or session_providers[0] != "CUDAExecutionProvider":
            actual = session_providers[0] if session_providers else "unknown"
            raise RuntimeError(
                "MATTING_STUDIO_DEVICE=cuda was requested, but the ONNX session is running on "
                f"{actual}. Check NVIDIA driver, CUDA/cuDNN compatibility, and ONNX Runtime GPU logs."
            )

    def _resolve_session_providers(self) -> list[str]:
        get_providers = getattr(self._session, "get_providers", None)
        if callable(get_providers):
            return [str(provider) for provider in get_providers()]
        provider_name = getattr(self._session, "provider_name", None)
        return [str(provider_name)] if provider_name else []

    def _resolve_provider_name(self) -> str:
        get_providers = getattr(self._session, "get_providers", None)
        if callable(get_providers):
            providers = get_providers()
            if providers:
                return str(providers[0])
        return "unknown"
