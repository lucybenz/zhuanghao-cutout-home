from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageChops, ImageFilter


@dataclass(frozen=True)
class MattingResult:
    mask: Image.Image
    subject: Image.Image
    source: str


class MattingBackend:
    def matte(self, source: Image.Image) -> MattingResult:
        raise NotImplementedError


class MaskRefiner:
    name = "pillow-feather"

    def __init__(self, feather_radius: float = 1.25) -> None:
        self.feather_radius = feather_radius

    def refine(
        self,
        mask: Image.Image,
        preset: str = "standard",
        edge_feather: float | None = None,
        guide: Image.Image | None = None,
    ) -> Image.Image:
        alpha = mask.convert("L")
        radius = edge_feather if edge_feather is not None else {
            "sharp": 0.35,
            "standard": self.feather_radius,
            "soft": 2.2,
            "hair_detail": 0.85,
        }.get(preset, self.feather_radius)
        if radius <= 0:
            return alpha
        feathered = alpha.filter(ImageFilter.GaussianBlur(radius))
        return ImageChops.lighter(alpha, feathered)


class EdgeCleaner:
    name = "pillow-edge-decontaminate"

    def clean(self, subject: Image.Image, mask: Image.Image) -> Image.Image:
        rgba = subject.convert("RGBA")
        alpha = mask.convert("L")
        rgb = rgba.convert("RGB")
        inner_mask = alpha.point(lambda value: 255 if value >= 250 else 0)
        inner_color = rgb.filter(ImageFilter.GaussianBlur(3))
        edge_mask = alpha.point(lambda value: 255 if 0 < value < 250 else 0)
        cleaned_rgb = Image.composite(inner_color, rgb, edge_mask)
        result = cleaned_rgb.convert("RGBA")
        result.putalpha(alpha)
        return result
