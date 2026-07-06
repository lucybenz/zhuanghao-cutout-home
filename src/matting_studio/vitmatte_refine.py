"""ViTMatte trimap 精修级：由粗遮罩自动生成 trimap，只对未知带做真 alpha matting。

流程：抠像模型粗遮罩 -> 腐蚀出确定前景/膨胀出确定背景/中间为未知带 -> 人物 bbox
裁剪缩放（长边 MAX_MATTE_EDGE，边长补到 32 倍数）-> ViTMatte 推理 -> 未知带回填。
确定区直接沿用 trimap（内部天然实心、背景干净），发丝等半透明细节全部来自
ViTMatte。推理失败自动回退 ProMaskRefiner（guided filter 链路）。
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .alpha_utils import ProMaskRefiner
from .onnx_matting import OnnxRmbgMatting

logger = logging.getLogger(__name__)

# 裁剪长边上限：越大发丝越细但 ViT 注意力显存平方级增长；12GB 卡与抠像模型同卡
# 时 1600 会顶爆显存退到统一内存（实测 20s+），1024 为安全值
MAX_MATTE_EDGE = 1024
BBOX_MARGIN = 40


@dataclass(frozen=True)
class RefineConfig:
    band_ratio: float
    max_matte_edge: int


class VitMatteRefiner(ProMaskRefiner):
    """与 ProMaskRefiner 同接口；preset 控制未知带宽度（占画面短边比例）。"""

    name = "vitmatte-trimap-refine"

    # mattingRefine 预设 -> 未知带宽度比例；发丝优先给最宽的带
    BandRatio = {
        "sharp": 0.008,
        "standard": 0.015,
        "soft": 0.020,
        "hair_detail": 0.025,
        "hair_priority": 0.040,
    }
    MaxMatteEdge = {
        "sharp": 1024,
        "standard": 1024,
        "soft": 1024,
        "hair_detail": 1024,
        "hair_priority": 1536,
    }

    def __init__(
        self,
        model_path: Path,
        device: str = "cuda",
        session=None,
        release_after_inference: bool = False,
        lazy_session: bool = False,
    ) -> None:
        super().__init__()
        model_path = Path(model_path)
        if session is None and not model_path.exists():
            raise FileNotFoundError(f"ViTMatte model not found: {model_path}")
        self.model_path = model_path
        self.device = device
        self._release_after_inference = release_after_inference
        self._session = session
        self._input_name = None
        if session is not None:
            self._bind_session(session)
        elif not lazy_session:
            self._bind_session(OnnxRmbgMatting._create_session(model_path, device))

    @property
    def session_loaded(self) -> bool:
        return self._session is not None

    def refine(
        self,
        mask: Image.Image,
        preset: str = "standard",
        edge_feather: float | None = None,
        guide: Image.Image | None = None,
    ) -> Image.Image:
        if guide is None:
            return super().refine(mask, preset, edge_feather)
        if edge_feather is not None and edge_feather <= 0:
            return mask.convert("L")
        try:
            return self._vitmatte_refine(mask, guide, preset)
        except Exception as exc:
            logger.warning("ViTMatte refine failed, falling back to guided filter: %s", exc)
            return super().refine(mask, preset, edge_feather, guide)
        finally:
            if self._release_after_inference:
                self.release_session()

    def _vitmatte_refine(self, mask: Image.Image, guide: Image.Image, preset: str) -> Image.Image:
        alpha = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
        source = np.asarray(guide.convert("RGB"), dtype=np.float32) / 255.0
        height, width = alpha.shape

        config = self.preset_config(preset)
        band_ratio = config.band_ratio
        band = max(9, round(min(height, width) * band_ratio)) | 1
        binary = (alpha > 0.5).astype(np.uint8)
        kernel = np.ones((band, band), np.uint8)
        foreground = cv2.erode(binary, kernel)
        subject_zone = cv2.dilate(binary, kernel)
        trimap = np.full((height, width), 0.5, dtype=np.float32)
        trimap[foreground > 0] = 1.0
        trimap[subject_zone == 0] = 0.0
        unknown = trimap == 0.5
        if not unknown.any() or foreground.sum() == 0:
            return super().refine(mask, preset, None, guide)

        # 人物 bbox 裁剪 + 长边缩放 + 32 对齐 padding
        ys, xs = np.where(subject_zone > 0)
        left = max(0, int(xs.min()) - BBOX_MARGIN)
        right = min(width, int(xs.max()) + BBOX_MARGIN)
        top = max(0, int(ys.min()) - BBOX_MARGIN)
        bottom = min(height, int(ys.max()) + BBOX_MARGIN)
        crop_source = source[top:bottom, left:right]
        crop_trimap = trimap[top:bottom, left:right]
        crop_height, crop_width = crop_trimap.shape
        scale = min(1.0, config.max_matte_edge / max(crop_height, crop_width))
        new_height = max(1, round(crop_height * scale))
        new_width = max(1, round(crop_width * scale))
        pad_height = (new_height + 31) // 32 * 32
        pad_width = (new_width + 31) // 32 * 32
        source_resized = cv2.resize(crop_source, (new_width, new_height), interpolation=cv2.INTER_AREA)
        trimap_resized = cv2.resize(crop_trimap, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
        source_padded = np.zeros((pad_height, pad_width, 3), dtype=np.float32)
        source_padded[:new_height, :new_width] = source_resized
        trimap_padded = np.zeros((pad_height, pad_width), dtype=np.float32)
        trimap_padded[:new_height, :new_width] = trimap_resized

        # VitMatteImageProcessor 语义：RGB 归一化 (x-0.5)/0.5，trimap 0/0.5/1 作第 4 通道
        tensor = np.concatenate([(source_padded - 0.5) / 0.5, trimap_padded[..., None]], axis=-1)
        tensor = tensor.transpose(2, 0, 1)[None].astype(np.float32)
        session = self._ensure_session()
        output = session.run(None, {self._input_name: tensor})[0]
        matte = np.clip(np.squeeze(np.asarray(output, dtype=np.float32)), 0.0, 1.0)[:new_height, :new_width]
        matte = cv2.resize(matte, (crop_width, crop_height), interpolation=cv2.INTER_LINEAR)

        refined = trimap.copy()
        crop_unknown = crop_trimap == 0.5
        refined_crop = refined[top:bottom, left:right]
        refined_crop[crop_unknown] = matte[crop_unknown]
        return Image.fromarray((np.clip(refined, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")

    @classmethod
    def preset_config(cls, preset: str) -> RefineConfig:
        selected = preset if preset in cls.BandRatio else "standard"
        return RefineConfig(
            band_ratio=cls.BandRatio[selected],
            max_matte_edge=cls.MaxMatteEdge.get(selected, MAX_MATTE_EDGE),
        )

    def _ensure_session(self):
        if self._session is None:
            self._bind_session(OnnxRmbgMatting._create_session(self.model_path, self.device))
        return self._session

    def _bind_session(self, session) -> None:
        self._session = session
        OnnxRmbgMatting.validate_session_provider(
            [str(p) for p in self._session.get_providers()] if hasattr(self._session, "get_providers") else [],
            self.device,
        )
        self._input_name = self._session.get_inputs()[0].name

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
