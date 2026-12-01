"""Turn Mapillary Traffic Sign Dataset annotations into a YOLO detection set.

Expected layouts, tried in this order:

1. train/ and val/ folders, each with images/ and annotations/.
2. images/, annotations/, and splits/train.txt plus splits/val.txt.
3. images/ and annotations/ with an automatic train/val split.

Annotation files are one JSON per image, or one JSON list/dict of images.
Boxes are pixels in the usual MTSD files. A box whose corners all lie in
[0, 1] is treated as already normalized.

Objects marked dummy, ambiguous, or out-of-frame are dropped. Occluded signs
are kept, since occlusion is one of the conditions the model has to handle.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from signs.geometry import mtsd_boxes, yolo_line
from signs.labels import CLASS_TO_ID, map_label, ordered_names

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SKIP_PROPERTIES = (
    ("dummy",),
    ("ambiguous",),
    ("out-of-frame", "out_of_frame"),
)


@dataclass
class KeptBox:
    class_name: str
    xyxy: tuple[float, float, float, float]


@dataclass
class Sample:
    image_id: str
    image_path: Path
    split: str
    region: str
    width: float
    height: float
    boxes: list[KeptBox] = field(default_factory=list)


@dataclass
class ConvertStats:
    images: Counter = field(default_factory=Counter)
    per_class: Counter = field(default_factory=Counter)
    dropped: Counter = field(default_factory=Counter)
    missing_images: int = 0
    bad_annotations: int = 0

    def to_dict(self) -> dict:
        return {
            "images": dict(self.images),
            "boxes_kept": int(sum(self.per_class.values())),
            "per_class": dict(self.per_class),
            "dropped": dict(self.dropped),
            "missing_images": self.missing_images,
            "bad_annotations": self.bad_annotations,
        }


def prop_true(props: dict, keys: tuple[str, ...]) -> bool:
    for key in keys:
        value = props.get(key)
        if value is True:
            return True
        if isinstance(value, str) and value.strip().lower() in {"true", "1", "yes"}:
            return True
    return False


def find_image(directories: list[Path], image_id: str) -> Path | None:
    suffixes = IMAGE_SUFFIXES + tuple(suffix.upper() for suffix in IMAGE_SUFFIXES)
    seen: set[Path] = set()
    for directory in directories:
        directory = directory.resolve() if directory.exists() else directory
        if directory in seen or not directory.is_dir():
            continue
        seen.add(directory)
        for suffix in suffixes:
            candidate = directory / f"{image_id}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def load_region_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise SystemExit(f"Region file must be an object of image id to region: {path}")
        return {str(key): str(value) for key, value in payload.items()}

    regions: dict[str, str] = {}
    with path.open(newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        has_header = "image" in sample.lower() and "region" in sample.lower()
        if has_header:
            reader = csv.DictReader(handle)
            for row in reader:
                image_id = row.get("image_id") or row.get("id") or row.get("image") or ""
                region = row.get("region") or row.get("country") or ""
                if image_id:
                    regions[image_id.strip()] = region.strip()
        else:
            reader = csv.reader(handle)
            for row in reader:
                if len(row) >= 2 and row[0].strip():
                    regions[row[0].strip()] = row[1].strip()
    return regions


def _read_id_list(path: Path) -> list[str]:
    ids: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(Path(line).stem)
    return ids


def iter_annotation_records(ann_dir: Path) -> list[tuple[str, dict]]:
    records: list[tuple[str, dict]] = []
    if ann_dir.is_file():
        records.extend(_records_from_payload(ann_dir.stem, json.loads(ann_dir.read_text())))
        return records
    if not ann_dir.is_dir():
        return records
    for path in sorted(ann_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            records.append((path.stem, {"__invalid__": True}))
            continue
        if isinstance(payload, dict) and "objects" in payload:
            records.append((path.stem, payload))
        else:
            records.extend(_records_from_payload(path.stem, payload))
    return records


def _records_from_payload(fallback_id: str, payload: object) -> list[tuple[str, dict]]:
    if isinstance(payload, dict) and "objects" in payload:
        return [(fallback_id, payload)]
    if isinstance(payload, dict):
        rows: list[tuple[str, dict]] = []
        for key, value in payload.items():
            if isinstance(value, dict) and "objects" in value:
                rows.append((str(key), value))
        return rows
    if isinstance(payload, list):
        rows = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            image_id = item.get("image_id") or item.get("id") or item.get("key") or fallback_id
            if "objects" in item:
                rows.append((str(image_id), item))
        return rows
    return []


def discover(root: Path, val_ratio: float, seed: int) -> list[tuple[str, str, Path, Path]]:
    """Return (image_id, split, image_dir hint, annotation source) tuples.

    The image directory hint is the folder we search. The annotation source is
    either a json file or a directory of json files, handled by the caller.
    This function only decides ids and splits. Image resolution happens later.
    """
    root = root.resolve()
    split_dirs = [name for name in ("train", "val", "test") if (root / name / "annotations").exists()]
    if split_dirs:
        found: list[tuple[str, str, Path, Path]] = []
        for split in split_dirs:
            ann = root / split / "annotations"
            image_dir = root / split / "images"
            if ann.is_dir():
                for path in sorted(ann.glob("*.json")):
                    found.append((path.stem, split, image_dir, path))
            elif ann.is_file():
                for image_id, _payload in iter_annotation_records(ann):
                    found.append((image_id, split, image_dir, ann))
        return found

    ann_dir = root / "annotations"
    if not ann_dir.exists():
        raise SystemExit(
            f"No annotations under {root}. Expected train/val folders, or annotations/ next to images/."
        )
    image_dir = root / "images" if (root / "images").is_dir() else root
    records = iter_annotation_records(ann_dir)
    if not records:
        raise SystemExit(f"No annotation JSON found in {ann_dir}.")

    split_of: dict[str, str] = {}
    splits_dir = root / "splits"
    named = False
    for split in ("train", "val", "test"):
        list_path = splits_dir / f"{split}.txt"
        if list_path.is_file():
            named = True
            for image_id in _read_id_list(list_path):
                split_of[image_id] = split
    if not named:
        ids = [image_id for image_id, _ in records]
        rng = random.Random(seed)
        rng.shuffle(ids)
        if len(ids) == 1:
            val_count = 0
        else:
            val_count = max(1, int(round(len(ids) * val_ratio)))
            val_count = min(val_count, len(ids) - 1)
        val_ids = set(ids[:val_count])
        split_of = {image_id: ("val" if image_id in val_ids else "train") for image_id in ids}

    ann_lookup = {image_id: ann_dir for image_id, _ in records}
    # Prefer the per-image file when it exists so a bad file can be skipped alone.
    if ann_dir.is_dir():
        for image_id, _ in records:
            per_image = ann_dir / f"{image_id}.json"
            ann_lookup[image_id] = per_image if per_image.is_file() else ann_dir

    found = []
    for image_id, _ in records:
        split = split_of.get(image_id)
        if split is None:
            continue
        found.append((image_id, split, image_dir, ann_lookup[image_id]))
    return found


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("Reading an image size needs pillow. Install requirements.txt.") from exc
    try:
        with Image.open(path) as image:
            return int(image.size[0]), int(image.size[1])
    except OSError:
        return None


def parse_sample(
    annotation: dict,
    image_id: str,
    image_path: Path,
    split: str,
    region: str,
    stats: ConvertStats,
    min_side: float,
    skip_occluded: bool,
    speed_only: bool,
) -> Sample | None:
    if annotation.get("__invalid__"):
        stats.bad_annotations += 1
        return None
    width = annotation.get("width")
    height = annotation.get("height")
    try:
        width_f = float(width) if width is not None else 0.0
        height_f = float(height) if height is not None else 0.0
    except (TypeError, ValueError):
        width_f = 0.0
        height_f = 0.0
    if width_f <= 1 or height_f <= 1:
        size = image_size(image_path)
        if size is None:
            stats.bad_annotations += 1
            return None
        width_f, height_f = float(size[0]), float(size[1])

    if not region:
        for key in ("region", "country"):
            value = annotation.get(key)
            if isinstance(value, str) and value.strip():
                region = value.strip()
                break

    sample = Sample(
        image_id=image_id,
        image_path=image_path,
        split=split,
        region=region,
        width=width_f,
        height=height_f,
    )
    for obj in annotation.get("objects") or []:
        if not isinstance(obj, dict):
            stats.dropped["malformed"] += 1
            continue
        props = obj.get("properties") or {}
        if not isinstance(props, dict):
            props = {}
        if skip_occluded and prop_true(props, ("occluded",)):
            stats.dropped["occluded"] += 1
            continue
        skipped = False
        for keys in SKIP_PROPERTIES:
            if prop_true(props, keys):
                stats.dropped[keys[0]] += 1
                skipped = True
                break
        if skipped:
            continue
        class_name = map_label(str(obj.get("label") or ""))
        if class_name is None:
            stats.dropped["empty_label"] += 1
            continue
        if speed_only and class_name == "other_sign":
            stats.dropped["other_sign"] += 1
            continue
        bbox = obj.get("bbox")
        if not isinstance(bbox, dict):
            stats.dropped["no_bbox"] += 1
            continue
        boxes = mtsd_boxes(bbox, width_f, height_f)
        if not boxes:
            stats.dropped["bad_bbox"] += 1
            continue
        kept_any = False
        for box in boxes:
            side = min(box[2] - box[0], box[3] - box[1])
            if side < min_side:
                stats.dropped["small"] += 1
                continue
            sample.boxes.append(KeptBox(class_name=class_name, xyxy=box))
            kept_any = True
        if not kept_any:
            continue
    return sample


def cap_other(samples: list[Sample], max_other: int | None, seed: int, stats: ConvertStats) -> None:
    if max_other is None:
        return
    chosen: list[tuple[int, int]] = []
    for sample_index, sample in enumerate(samples):
        for box_index, box in enumerate(sample.boxes):
            if box.class_name == "other_sign":
                chosen.append((sample_index, box_index))
    if len(chosen) <= max_other:
        return
    rng = random.Random(seed)
    rng.shuffle(chosen)
    drop = set(chosen[max_other:])
    stats.dropped["other_sign_cap"] += len(drop)
    for sample_index, sample in enumerate(samples):
        sample.boxes = [
            box
            for box_index, box in enumerate(sample.boxes)
            if (sample_index, box_index) not in drop
        ]


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        return
    relative = os.path.relpath(src.resolve(), dst.parent.resolve())
    try:
        dst.symlink_to(relative)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def write_dataset(samples: list[Sample], out: Path, stats: ConvertStats) -> list[str]:
    extras = sorted({box.class_name for sample in samples for box in sample.boxes if box.class_name not in CLASS_TO_ID})
    names = ordered_names(extras)
    index = {name: i for i, name in enumerate(names)}
    splits_present: set[str] = set()

    for sample in samples:
        suffix = sample.image_path.suffix.lower() or ".jpg"
        image_dst = out / "images" / sample.split / f"{sample.image_id}{suffix}"
        label_dst = out / "labels" / sample.split / f"{sample.image_id}.txt"
        link_or_copy(sample.image_path, image_dst)
        lines = []
        for box in sample.boxes:
            class_id = index[box.class_name]
            lines.append(yolo_line(class_id, box.xyxy, sample.width, sample.height))
            stats.per_class[box.class_name] += 1
        label_dst.parent.mkdir(parents=True, exist_ok=True)
        label_dst.write_text(("\n".join(lines) + "\n") if lines else "")
        stats.images[sample.split] += 1
        splits_present.add(sample.split)

    write_data_yaml(out / "data.yaml", out, names, splits_present)
    (out / "classes.txt").write_text("\n".join(names) + "\n")
    with (out / "regions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "split", "region"])
        for sample in samples:
            writer.writerow([sample.image_id, sample.split, sample.region])
    (out / "convert_stats.json").write_text(json.dumps(stats.to_dict(), indent=2) + "\n")
    return names


def write_data_yaml(path: Path, root: Path, names: list[str], splits: set[str]) -> None:
    lines = [f"path: {root.resolve().as_posix()}"]
    for split in ("train", "val", "test"):
        if split in splits:
            lines.append(f"{split}: images/{split}")
    lines.append("names:")
    for i, name in enumerate(names):
        lines.append(f"  {i}: {name}")
    path.write_text("\n".join(lines) + "\n")


def convert_dataset(
    mtsd: Path,
    out: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
    limit: int | None = None,
    val_limit: int | None = None,
    min_side: float = 0.0,
    skip_occluded: bool = False,
    speed_only: bool = False,
    max_other: int | None = None,
    regions_path: Path | None = None,
) -> ConvertStats:
    if not mtsd.exists():
        raise SystemExit(f"Dataset path does not exist: {mtsd}")
    regions = load_region_map(regions_path)
    if not regions:
        for candidate in (mtsd / "regions.csv", mtsd / "regions.json"):
            if candidate.is_file():
                regions = load_region_map(candidate)
                break

    discovered = discover(mtsd, val_ratio=val_ratio, seed=seed)
    if not discovered:
        raise SystemExit(f"No images matched a split under {mtsd}.")

    rng = random.Random(seed)
    by_split: dict[str, list[tuple[str, str, Path, Path]]] = {}
    for item in discovered:
        by_split.setdefault(item[1], []).append(item)
    selected: list[tuple[str, str, Path, Path]] = []
    for split, items in by_split.items():
        items = list(items)
        rng.shuffle(items)
        cap = None
        if split == "train":
            cap = limit
        elif split == "val":
            cap = val_limit
        if cap is not None:
            items = items[:cap]
        selected.extend(items)

    stats = ConvertStats()
    samples: list[Sample] = []
    # Cache parsed combined JSON files.
    cache: dict[Path, dict[str, dict]] = {}

    for image_id, split, image_dir, ann_source in selected:
        image_path = find_image([image_dir, image_dir.parent, mtsd / "images", mtsd], image_id)
        if image_path is None:
            stats.missing_images += 1
            continue
        annotation = _cached_annotation(cache, ann_source, image_id)
        if annotation is None:
            stats.bad_annotations += 1
            continue
        sample = parse_sample(
            annotation,
            image_id=image_id,
            image_path=image_path,
            split=split,
            region=regions.get(image_id, ""),
            stats=stats,
            min_side=min_side,
            skip_occluded=skip_occluded,
            speed_only=speed_only,
        )
        if sample is not None:
            samples.append(sample)

    if not samples:
        raise SystemExit("No images could be converted. Check that image files sit next to the annotations.")

    cap_other(samples, max_other=max_other, seed=seed, stats=stats)
    out.mkdir(parents=True, exist_ok=True)
    write_dataset(samples, out, stats)
    return stats


def _cached_annotation(cache: dict[Path, dict[str, dict]], source: Path, image_id: str) -> dict | None:
    if source.is_file() and source.stem == image_id:
        try:
            payload = json.loads(source.read_text())
        except json.JSONDecodeError:
            return {"__invalid__": True}
        if isinstance(payload, dict) and "objects" in payload:
            return payload
    if source not in cache:
        cache[source] = {key: value for key, value in iter_annotation_records(source)}
    return cache[source].get(image_id)


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("convert", help="Convert MTSD annotations to YOLO labels")
    parser.add_argument("--mtsd", type=Path, required=True, help="Path to the extracted MTSD root")
    parser.add_argument("--out", type=Path, required=True, help="Where to write the YOLO dataset")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation share when no split file is present")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Max training images, after shuffling")
    parser.add_argument("--val-limit", type=int, default=None, help="Max validation images, after shuffling")
    parser.add_argument("--min-side", type=float, default=0.0, help="Drop boxes whose shorter side is below this many pixels")
    parser.add_argument("--skip-occluded", action="store_true", help="Drop signs marked occluded")
    parser.add_argument("--speed-only", action="store_true", help="Drop the other_sign class and keep speed, stop, and yield")
    parser.add_argument("--max-other", type=int, default=None, help="Keep at most this many other_sign boxes")
    parser.add_argument("--regions", type=Path, default=None, help="CSV or JSON map of image id to country or region")
    parser.set_defaults(func=run_convert)


def run_convert(args: argparse.Namespace) -> int:
    stats = convert_dataset(
        mtsd=args.mtsd,
        out=args.out,
        val_ratio=args.val_ratio,
        seed=args.seed,
        limit=args.limit,
        val_limit=args.val_limit,
        min_side=args.min_side,
        skip_occluded=args.skip_occluded,
        speed_only=args.speed_only,
        max_other=args.max_other,
        regions_path=args.regions,
    )
    print(f"Wrote {args.out / 'data.yaml'}")
    print("Images: " + ", ".join(f"{split}={count}" for split, count in sorted(stats.images.items())))
    print(f"Boxes kept: {sum(stats.per_class.values())}")
    if stats.per_class:
        top = stats.per_class.most_common(12)
        print("Most common classes: " + ", ".join(f"{name}={count}" for name, count in top))
    if stats.dropped:
        print("Dropped: " + ", ".join(f"{name}={count}" for name, count in sorted(stats.dropped.items())))
    if stats.missing_images:
        print(f"Missing image files: {stats.missing_images}", file=sys.stderr)
    return 0
