from pathlib import Path

from signs.convert import convert_dataset
from signs.starter import build_starter


def test_starter_set_converts_to_yolo(tmp_path: Path):
    source = tmp_path / "starter"
    counts = build_starter(source, train_images=2, val_images=1, seed=3)
    assert counts["train"] == 2
    assert counts["val"] == 1
    assert counts["boxes"] >= 3
    assert (source / "train" / "images" / "train_0000.jpg").is_file()

    out = tmp_path / "yolo"
    stats = convert_dataset(source, out, seed=3)
    assert stats.images["train"] == 2
    assert stats.images["val"] == 1
    assert sum(stats.per_class.values()) == counts["boxes"]
    assert any(name.startswith("speed_") or name in {"stop", "yield", "other_sign"} for name in stats.per_class)
