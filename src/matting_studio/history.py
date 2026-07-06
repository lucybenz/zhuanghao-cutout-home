from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PIL import Image


@dataclass(frozen=True)
class HistoryItem:
    id: str
    createdAt: str
    name: str
    width: int
    height: int
    sourceUrl: str
    resultUrl: str
    maskUrl: str


class HistoryStore:
    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir / "history"
        self.index_path = self.root / "history.json"
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[HistoryItem]:
        state = self._load()
        items = sorted(state["items"], key=lambda item: item["createdAt"], reverse=True)
        return [HistoryItem(**item) for item in items]

    def create(self, name: str, source: Image.Image, mask: Image.Image, result: Image.Image) -> HistoryItem:
        item_id = f"mat_{uuid4().hex}"
        item_dir = self.root / item_id
        item_dir.mkdir(parents=True, exist_ok=False)
        source.convert("RGB").save(item_dir / "source.png", format="PNG", compress_level=1)
        mask.convert("L").save(item_dir / "mask.png", format="PNG", compress_level=1)
        result.convert("RGBA").save(item_dir / "result.png", format="PNG", compress_level=1)
        item = {
            "id": item_id,
            "createdAt": datetime.now().isoformat(timespec="seconds"),
            "name": name[:120] or "image",
            "width": source.width,
            "height": source.height,
            "sourceUrl": f"/api/history/{item_id}/source",
            "resultUrl": f"/api/history/{item_id}/result",
            "maskUrl": f"/api/history/{item_id}/mask",
        }
        state = self._load()
        state["items"].append(item)
        self._save(state)
        return HistoryItem(**item)

    def update_mask(self, item_id: str, mask: Image.Image) -> HistoryItem:
        item = self.get(item_id)
        item_dir = self._item_dir(item_id)
        source = Image.open(item_dir / "source.png").convert("RGB")
        alpha = mask.convert("L").resize(source.size, Image.Resampling.BICUBIC)
        result = source.convert("RGBA")
        result.putalpha(alpha)
        alpha.save(item_dir / "mask.png", format="PNG", compress_level=1)
        result.save(item_dir / "result.png", format="PNG", compress_level=1)
        return item

    def get(self, item_id: str) -> HistoryItem:
        for item in self.list():
            if item.id == item_id:
                return item
        raise KeyError(item_id)

    def delete(self, item_id: str) -> None:
        state = self._load()
        state["items"] = [item for item in state["items"] if item["id"] != item_id]
        self._save(state)
        item_dir = self._item_dir(item_id)
        if item_dir.exists():
            shutil.rmtree(item_dir, ignore_errors=True)

    def clear(self) -> None:
        if self.root.exists():
            for child in self.root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                elif child.name != self.index_path.name:
                    child.unlink(missing_ok=True)
        self._save({"items": []})

    def stats(self) -> dict[str, int]:
        total = 0
        if self.root.exists():
            for path in self.root.rglob("*"):
                if path.is_file():
                    total += path.stat().st_size
        return {"count": len(self.list()), "bytes": total}

    def asset_path(self, item_id: str, kind: str) -> Path:
        if kind not in {"source", "result", "mask"}:
            raise KeyError(kind)
        path = (self._item_dir(item_id) / f"{kind}.png").resolve()
        root = self.root.resolve()
        if not str(path).startswith(str(root)) or not path.exists():
            raise KeyError(item_id)
        return path

    def _item_dir(self, item_id: str) -> Path:
        if not item_id.startswith("mat_") or not item_id[4:].isalnum():
            raise KeyError(item_id)
        return self.root / item_id

    def _load(self) -> dict:
        if not self.index_path.exists():
            return {"items": []}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save(self, state: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
