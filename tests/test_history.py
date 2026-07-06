from PIL import Image

from matting_studio.history import HistoryStore


def test_history_create_update_delete_roundtrip(tmp_path):
    store = HistoryStore(tmp_path / "data")
    source = Image.new("RGB", (8, 6), (20, 40, 60))
    mask = Image.new("L", (8, 6), 255)
    result = source.convert("RGBA")
    result.putalpha(mask)

    item = store.create("demo.png", source, mask, result)

    assert item.id.startswith("mat_")
    assert len(store.list()) == 1
    assert store.asset_path(item.id, "result").exists()

    new_mask = Image.new("L", (8, 6), 0)
    store.update_mask(item.id, new_mask)
    assert Image.open(store.asset_path(item.id, "mask")).getextrema() == (0, 0)

    store.delete(item.id)
    assert store.list() == []
