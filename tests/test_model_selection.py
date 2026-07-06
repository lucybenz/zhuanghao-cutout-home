from pathlib import Path

import pytest
from PIL import Image

from matting_studio.history import HistoryStore
from matting_studio.matting_service import MattingError, MattingService
from matting_studio.settings import Settings


def test_available_models_marks_missing_rmbg2(tmp_path):
    birefnet = tmp_path / "birefnet.onnx"
    vitmatte = tmp_path / "vitmatte.onnx"
    rmbg2 = tmp_path / "rmbg2.onnx"
    birefnet.write_bytes(b"fake")
    vitmatte.write_bytes(b"fake")

    settings = Settings(
        data_dir=tmp_path / "data",
        model_path=birefnet,
        vitmatte_model_path=vitmatte,
        rmbg2_model_path=rmbg2,
        refine_mode="none",
    )

    models = MattingService.available_models(settings)

    assert models == [
        {"id": "birefnet", "name": "BiRefNet 标准模型", "available": True},
        {"id": "rmbg2", "name": "RMBG-2.0 高精度模型", "available": False},
    ]


def test_missing_rmbg2_request_fails_with_clear_error(tmp_path, monkeypatch):
    birefnet = tmp_path / "birefnet.onnx"
    rmbg2 = tmp_path / "rmbg2.onnx"
    birefnet.write_bytes(b"fake")
    settings = Settings(
        data_dir=tmp_path / "data",
        model_path=birefnet,
        rmbg2_model_path=rmbg2,
        refine_mode="none",
    )

    monkeypatch.setattr("matting_studio.matting_service.OnnxRmbgMatting", FakeMattingBackend)
    service = MattingService(settings, HistoryStore(tmp_path / "data"))

    with pytest.raises(MattingError, match="RMBG-2.0"):
        service.process_image(Image.new("RGB", (8, 8), "white"), model_id="rmbg2")


def test_hair_quality_uses_hair_priority_refine_preset(tmp_path, monkeypatch):
    birefnet = tmp_path / "birefnet.onnx"
    birefnet.write_bytes(b"fake")
    settings = Settings(data_dir=tmp_path / "data", model_path=birefnet, refine_mode="none")

    monkeypatch.setattr("matting_studio.matting_service.OnnxRmbgMatting", FakeMattingBackend)
    service = MattingService(settings, HistoryStore(tmp_path / "data"))
    refiner = FakeRefiner()
    service._refiner = refiner

    service.process_image(Image.new("RGB", (8, 8), "white"), model_id="birefnet", quality="hair")

    assert refiner.preset == "hair_priority"


class FakeMattingBackend:
    provider_name = "FakeCUDA"

    def __init__(self, model_path: Path, device: str, **kwargs):
        self.model_path = model_path
        self.device = device

    def matte(self, source):
        alpha = Image.new("L", source.size, 255)
        subject = source.convert("RGBA")
        subject.putalpha(alpha)
        return type("MattingResult", (), {"mask": alpha, "subject": subject, "source": "fake"})()


class FakeRefiner:
    def __init__(self):
        self.preset = None

    def refine(self, mask, preset, guide=None):
        self.preset = preset
        return mask
