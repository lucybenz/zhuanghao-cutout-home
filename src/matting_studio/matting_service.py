from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .alpha_utils import ProEdgeCleaner, ProMaskRefiner
from .history import HistoryItem, HistoryStore
from .onnx_matting import OnnxRmbgMatting
from .settings import Settings
from .vitmatte_refine import VitMatteRefiner


class MattingError(ValueError):
    pass


class MattingService:
    def __init__(self, settings: Settings, history: HistoryStore) -> None:
        self.settings = settings
        self.history = history
        self._matting_cache: dict[str, OnnxRmbgMatting] = {}
        self._refiner = self._create_refiner(settings)
        self._edge_cleaner = ProEdgeCleaner()

    @property
    def provider_name(self) -> str | None:
        matting = self._matting_cache.get(self.settings.primary_model)
        return getattr(matting, "provider_name", None)

    @staticmethod
    def available_models(settings: Settings) -> list[dict[str, object]]:
        return [
            {"id": "birefnet", "name": "BiRefNet 标准模型", "available": settings.model_path.exists()},
            {"id": "rmbg2", "name": "RMBG-2.0 高精度模型", "available": settings.rmbg2_model_path.exists()},
        ]

    def process_upload(
        self,
        filename: str,
        upload_bytes: bytes,
        model_id: str | None = None,
        quality: str | None = None,
    ) -> HistoryItem:
        if not upload_bytes:
            raise MattingError("上传文件不能为空。")
        if len(upload_bytes) > self.settings.max_upload_bytes:
            raise MattingError("上传文件过大。")
        source = self._decode(upload_bytes)
        mask, result = self.process_image(source, model_id=model_id, quality=quality)
        return self.history.create(Path(filename).name or "image", source, mask, result)

    def process_image(
        self,
        source: Image.Image,
        model_id: str | None = None,
        quality: str | None = None,
    ) -> tuple[Image.Image, Image.Image]:
        rgb = source.convert("RGB")
        matting = self._get_matting(model_id).matte(rgb)
        mask = matting.mask.convert("L")
        if self._refiner is not None:
            mask = self._refiner.refine(mask, self._refine_preset(quality), guide=rgb)
        subject = rgb.convert("RGBA")
        subject.putalpha(mask)
        result = self._edge_cleaner.clean(subject, mask)
        return mask, result

    def update_mask(self, item_id: str, mask_bytes: bytes) -> HistoryItem:
        mask = self._decode_mask(mask_bytes)
        return self.history.update_mask(item_id, mask)

    @staticmethod
    def _refine_preset(quality: str | None) -> str:
        selected = (quality or "standard").lower()
        if selected in {"hair", "hair_priority", "hair-priority"}:
            return "hair_priority"
        return "hair_detail"

    def _get_matting(self, model_id: str | None = None) -> OnnxRmbgMatting:
        selected = (model_id or self.settings.primary_model or "birefnet").lower()
        if selected not in {"birefnet", "rmbg2"}:
            raise MattingError(f"未知抠像模型：{selected}")
        if selected in self._matting_cache:
            return self._matting_cache[selected]
        model_path = self.settings.rmbg2_model_path if selected == "rmbg2" else self.settings.model_path
        if not model_path.exists():
            if selected == "rmbg2":
                raise MattingError(
                    "RMBG-2.0 模型未安装。请将 rmbg2_fp32.onnx 放到 models/rmbg2_fp32.onnx，"
                    "或通过 MATTING_STUDIO_RMBG2_MODEL_PATH 指定模型路径。"
                )
            raise FileNotFoundError(model_path)
        matting = self._create_matting(model_path)
        self._matting_cache[selected] = matting
        return matting

    def _create_matting(self, model_path: Path) -> OnnxRmbgMatting:
        conservative = self.settings.gpu_memory_mode == "conservative"
        return OnnxRmbgMatting(
            model_path,
            self.settings.device,
            input_size=self.settings.input_size,
            release_after_inference=conservative,
            lazy_session=conservative,
        )

    def _create_refiner(self, settings: Settings):
        if settings.refine_mode == "none":
            return None
        if settings.refine_mode == "vitmatte":
            if settings.vitmatte_model_path.exists():
                conservative = settings.gpu_memory_mode == "conservative"
                return VitMatteRefiner(
                    settings.vitmatte_model_path,
                    settings.device,
                    release_after_inference=conservative,
                    lazy_session=conservative,
                )
        return ProMaskRefiner()

    @staticmethod
    def _decode(upload_bytes: bytes) -> Image.Image:
        try:
            with Image.open(BytesIO(upload_bytes)) as image:
                image.load()
                rgb = image.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise MattingError("请上传有效图片。") from exc
        if rgb.width > 8192 or rgb.height > 8192:
            raise MattingError("图片尺寸不能超过 8192 像素。")
        return rgb

    @staticmethod
    def _decode_mask(upload_bytes: bytes) -> Image.Image:
        try:
            with Image.open(BytesIO(upload_bytes)) as image:
                image.load()
                return image.convert("L")
        except (UnidentifiedImageError, OSError) as exc:
            raise MattingError("蒙版数据无效。") from exc
