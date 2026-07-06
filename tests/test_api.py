from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from matting_studio.history import HistoryStore
from matting_studio.main import create_app
from matting_studio.settings import Settings


class FakeService:
    provider_name = "FakeCUDA"

    def __init__(self, history):
        self.history = history

    @staticmethod
    def available_models(settings):
        return [
            {"id": "birefnet", "name": "BiRefNet 标准模型", "available": True},
            {"id": "rmbg2", "name": "RMBG-2.0 高精度模型", "available": False},
        ]

    def process_upload(self, filename, payload, model_id=None, quality=None):
        self.model_id = model_id
        self.quality = quality
        source = Image.new("RGB", (10, 8), (20, 40, 60))
        mask = Image.new("L", source.size, 255)
        result = source.convert("RGBA")
        result.putalpha(mask)
        return self.history.create(filename, source, mask, result)

    def update_mask(self, item_id, payload):
        mask = Image.open(BytesIO(payload)).convert("L")
        return self.history.update_mask(item_id, mask)


def test_api_upload_history_and_asset(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path / "data", model_path=tmp_path / "fake.onnx")
    settings.model_path.write_bytes(b"fake")
    monkeypatch.setattr("matting_studio.main.MattingService", lambda settings, history: FakeService(history))
    app = create_app(settings)
    client = TestClient(app)
    state = client.get("/api/state").json()
    assert state["models"][1]["id"] == "rmbg2"
    assert state["models"][1]["available"] is False
    image = Image.new("RGB", (4, 4), (1, 2, 3))
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    created = client.post(
        "/api/matting",
        data={"model": "rmbg2", "quality": "hair"},
        files={"file": ("a.png", buffer.getvalue(), "image/png")},
    )

    assert created.status_code == 200
    assert app.state.service.model_id == "rmbg2"
    assert app.state.service.quality == "hair"
    body = created.json()
    assert body["resultUrl"].endswith("/result")
    assert client.get(body["resultUrl"]).status_code == 200
    assert client.get("/api/history").json()["items"][0]["id"] == body["id"]


def test_release_check_and_clear_history(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path / "data", model_path=tmp_path / "fake.onnx")
    settings.model_path.write_bytes(b"fake")
    monkeypatch.setattr("matting_studio.main.MattingService", lambda settings, history: FakeService(history))
    app = create_app(settings)
    client = TestClient(app)

    image = Image.new("RGB", (4, 4), (1, 2, 3))
    image_buffer = BytesIO()
    image.save(image_buffer, format="PNG")
    created = client.post(
        "/api/matting",
        files={"file": ("a.png", image_buffer.getvalue(), "image/png")},
    )
    assert created.status_code == 200
    check = client.get("/api/release-check").json()
    assert check["runtime"]["offline"] is True
    assert check["paths"]["dataDir"].endswith("data")
    assert check["history"]["count"] == 1
    assert check["history"]["bytes"] > 0
    assert check["models"][0]["id"] == "birefnet"

    cleared = client.delete("/api/history").json()
    assert cleared == {"ok": True}
    assert client.get("/api/history").json()["items"] == []


def test_inpaint_endpoint_is_not_exposed(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path / "data", model_path=tmp_path / "fake.onnx")
    settings.model_path.write_bytes(b"fake")
    monkeypatch.setattr("matting_studio.main.MattingService", lambda settings, history: FakeService(history))
    client = TestClient(create_app(settings))

    assert client.post("/api/inpaint").status_code == 404
