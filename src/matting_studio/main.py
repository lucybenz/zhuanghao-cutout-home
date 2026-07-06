from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .history import HistoryStore
from .matting_service import MattingError, MattingService
from .settings import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or Settings.from_env()
    history = HistoryStore(resolved.data_dir)
    service = MattingService(resolved, history)
    app = FastAPI(title="装好抠图 家用版", version="0.1.0")
    app.state.settings = resolved
    app.state.history = history
    app.state.service = service

    web_dir = Path(__file__).resolve().parents[2] / "web"
    if web_dir.exists():
        app.mount("/web", StaticFiles(directory=web_dir), name="web")

    @app.get("/")
    def index():
        return FileResponse(web_dir / "index.html", media_type="text/html")

    @app.get("/api/state")
    def state():
        return {
            "status": "ok",
            "service": "matting-studio",
            "device": resolved.device,
            "provider": service.provider_name,
            "refineMode": resolved.refine_mode,
            "gpuMemoryMode": resolved.gpu_memory_mode,
            "network": "offline",
            "models": service.available_models(resolved),
            "primaryModel": resolved.primary_model,
        }

    @app.get("/api/release-check")
    def release_check():
        return {
            "runtime": {
                "offline": True,
                "python": sys.version.split()[0],
                "device": resolved.device,
                "provider": service.provider_name,
                "gpuMemoryMode": resolved.gpu_memory_mode,
                "refineMode": resolved.refine_mode,
            },
            "models": service.available_models(resolved),
            "history": history.stats(),
            "paths": {
                "dataDir": str(resolved.data_dir),
                "historyDir": str(history.root),
                "birefnet": str(resolved.model_path),
                "rmbg2": str(resolved.rmbg2_model_path),
                "vitmatte": str(resolved.vitmatte_model_path),
            },
        }

    @app.get("/api/history")
    def list_history():
        return {"items": [item.__dict__ for item in history.list()]}

    @app.delete("/api/history")
    def clear_history():
        history.clear()
        return {"ok": True}

    @app.post("/api/matting")
    async def create_matting(
        file: UploadFile = File(...),
        model: str | None = Form(default=None),
        quality: str | None = Form(default=None),
    ):
        payload = await file.read()
        try:
            item = service.process_upload(file.filename or "image", payload, model_id=model, quality=quality)
        except MattingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return item.__dict__

    @app.post("/api/history/{item_id}/mask")
    async def update_mask(item_id: str, file: UploadFile = File(...)):
        payload = await file.read()
        try:
            item = service.update_mask(item_id, payload)
        except (MattingError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return item.__dict__

    @app.delete("/api/history/{item_id}")
    def delete_history(item_id: str):
        history.delete(item_id)
        return {"ok": True}

    @app.get("/api/history/{item_id}/{kind}")
    def get_asset(item_id: str, kind: str):
        try:
            path = history.asset_path(item_id, kind)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="资源不存在。") from exc
        return FileResponse(path, media_type="image/png")

    return app
