"""Read a converted YOLO dataset back into boxes for evaluation."""

from __future__ import annotations

from pathlib import Path

import yaml

from signs.geometry import yolo_to_xyxy
from signs.metrics import Det


def load_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text())
    names = data.get("names")
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
    if isinstance(names, list):
        return [str(name) for name in names]
    raise SystemExit(f"No class names in {data_yaml}")


def split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    data = yaml.safe_load(data_yaml.read_text())
    if split not in data:
        raise SystemExit(f"{data_yaml} has no {split} split.")
    root = Path(data.get("path") or data_yaml.parent)
    image_rel = Path(str(data[split]))
    image_dir = image_rel if image_rel.is_absolute() else root / image_rel
    parts = image_rel.parts
    if "images" not in parts:
        raise SystemExit(f"Expected the {split} path to contain an images folder, got {image_rel}.")
    index = parts.index("images")
    label_rel = Path(*parts[:index], "labels", *parts[index + 1 :])
    label_dir = label_rel if image_rel.is_absolute() else root / label_rel
    return image_dir, label_dir


def load_regions(data_yaml: Path) -> dict[str, str]:
    path = data_yaml.parent / "regions.csv"
    if not path.is_file():
        return {}
    regions: dict[str, str] = {}
    # The converter writes a header. Keep the reader local so this module stays small.
    import csv

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_id = (row.get("image_id") or "").strip()
            if image_id:
                regions[image_id] = (row.get("region") or "").strip()
    return regions


def load_ground_truth(data_yaml: Path, split: str) -> list[tuple[Path, str, list[Det]]]:
    """Return (image path, region, ground truth boxes) for one split.

    Boxes are normalized xyxy, so they can be matched without opening the image.
    """
    image_dir, label_dir = split_dirs(data_yaml, split)
    if not image_dir.is_dir():
        raise SystemExit(f"Image folder does not exist: {image_dir}")
    regions = load_regions(data_yaml)
    rows: list[tuple[Path, str, list[Det]]] = []
    images = [
        path
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ]
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        rows.append((image_path, regions.get(image_path.stem, ""), read_label(label_path)))
    return rows


def read_label(path: Path) -> list[Det]:
    if not path.is_file():
        return []
    dets: list[Det] = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(parts[i]) for i in range(1, 5))
        dets.append(Det(class_id=class_id, box=yolo_to_xyxy(cx, cy, bw, bh, 1.0, 1.0)))
    return dets
