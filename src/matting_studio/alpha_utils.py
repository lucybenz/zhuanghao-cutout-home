"""边缘感知 Alpha 精修与边缘去污（融合管线 pro 后端）。"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .image_pipeline import EdgeCleaner, MaskRefiner

# 4K 下先降到 3K 分辨率处理 alpha 以控制耗时，再上采样回原尺寸
MAX_GUIDED_FILTER_EDGE = 3072


class ProMaskRefiner(MaskRefiner):
    """guided filter 以原图为引导精修 alpha，替换 Gaussian+lighter 羽化（消除白边光晕、保发丝）。"""

    name = "guided-filter-refine"

    # mattingRefine 预设 -> (半径, eps)；eps 越小越贴边，半径越大过渡越宽
    PresetParams = {
        "sharp": (3, 1e-4),
        "standard": (5, 5e-4),
        "soft": (10, 2e-3),
        "hair_detail": (6, 1e-4),
    }

    def refine(
        self,
        mask: Image.Image,
        preset: str = "standard",
        edge_feather: float | None = None,
        guide: Image.Image | None = None,
    ) -> Image.Image:
        if guide is None:
            return super().refine(mask, preset, edge_feather)
        radius, eps = self.PresetParams.get(preset, self.PresetParams["standard"])
        if edge_feather is not None:
            if edge_feather <= 0:
                return mask.convert("L")
            radius = max(1, round(edge_feather * 8))

        alpha = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
        guide_rgb = np.asarray(guide.convert("RGB"), dtype=np.float32) / 255.0
        height, width = alpha.shape
        scale = min(1.0, MAX_GUIDED_FILTER_EDGE / max(height, width))
        if scale < 1.0:
            small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
            alpha_small = cv2.resize(alpha, small_size, interpolation=cv2.INTER_AREA)
            guide_small = cv2.resize(guide_rgb, small_size, interpolation=cv2.INTER_AREA)
            refined = cv2.ximgproc.guidedFilter(guide_small, alpha_small, max(1, round(radius * scale)), eps)
            refined = cv2.resize(refined, (width, height), interpolation=cv2.INTER_LINEAR)
        else:
            refined = cv2.ximgproc.guidedFilter(guide_rgb, alpha, radius, eps)
        refined = self._tighten_edge_band(refined, guide_rgb)
        refined = self._normalize_alpha_levels(refined)
        return Image.fromarray((np.clip(refined, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")

    @staticmethod
    def _tighten_edge_band(alpha: np.ndarray, guide_rgb: np.ndarray) -> np.ndarray:
        """低反差自适应 S 曲线收带：guided filter 的过渡带在 4K 上可宽达 30+ 像素，
        形成绕人一圈的雾状光晕；在引导图没有梯度的低反差边界（浅色背景×白衣），
        滤波输出更是双向抹开的糊 alpha，固定曲线会留下脏边。按局部梯度强度插值：
        强边缘（发丝/纹理）用斜率 2.5 的温和曲线保细节，平坦区用斜率 5 且中心
        上移到 0.61（更深的 choke），把判不准的过渡带果断压掉。"""
        height, width = alpha.shape
        gray = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY)
        # 1/4 分辨率上做 Sobel：控 4K 成本，顺带平掉传感器噪声
        small = cv2.resize(gray, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA)
        grad_x = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.clip((cv2.magnitude(grad_x, grad_y) - 0.08) / 0.32, 0.0, 1.0)
        edge = cv2.GaussianBlur(edge, (9, 9), 0)
        edge = cv2.resize(edge, (width, height), interpolation=cv2.INTER_LINEAR)
        center = 0.61 - 0.06 * edge
        slope = 5.0 - 2.5 * edge
        return np.clip((alpha - center) * slope + 0.5, 0.0, 1.0)

    @staticmethod
    def _normalize_alpha_levels(alpha: np.ndarray) -> np.ndarray:
        """内部实心化：模型在深色衣物等区域会输出局部偏软的 alpha 补丁（如 0.84），
        人物半透明、背景透出成雾。取腐蚀出的主体核心区做软化下限（与 alpha 取 max），
        内部补丁被抬到实心，边缘过渡带不受影响。"""
        binary = (alpha > 0.5).astype(np.uint8)
        interior = cv2.erode(binary, np.ones((13, 13), np.uint8)).astype(np.float32)
        if interior.sum() < 256:
            return alpha
        interior_soft = cv2.GaussianBlur(interior, (25, 25), 0)
        return np.maximum(alpha, interior_soft)


class ProEdgeCleaner(EdgeCleaner):
    """边缘去污：在半透明边缘带按 alpha 反解真实前景色，替换旧的内部大模糊色填边。"""

    name = "alpha-decontaminate"

    def clean(self, subject: Image.Image, mask: Image.Image) -> Image.Image:
        rgba = subject.convert("RGBA")
        alpha = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
        rgb = np.asarray(rgba.convert("RGB"), dtype=np.float32)

        # alpha 归一化色估计：F 约等于 blur(C*a) / blur(a)，只替换半透明边缘带
        kernel = (17, 17)
        blur_alpha = cv2.blur(alpha, kernel)
        blur_premultiplied = cv2.blur(rgb * alpha[..., None], kernel)
        estimated_foreground = blur_premultiplied / np.maximum(blur_alpha[..., None], 1e-4)
        edge_band = ((alpha > 0.02) & (alpha < 0.98))[..., None]
        cleaned = np.where(edge_band, estimated_foreground, rgb)

        result = Image.fromarray(np.clip(cleaned, 0.0, 255.0).astype(np.uint8), mode="RGB").convert("RGBA")
        result.putalpha(mask.convert("L"))
        return result
