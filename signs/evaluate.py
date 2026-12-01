"""Score a checkpoint on the validation images.

Two numbers are reported on purpose.

The operating point (default confidence 0.25, IoU 0.5) is computed here, per
class and per region. The COCO baseline can be scored the same way, because
we only keep predictions that map onto our classes.

mAP50 and mAP50-95 come from Ultralytics validation. Those use the model's
own class head, so they are reported for a fine-tuned checkpoint and skipped
for the COCO baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from signs.dataset import load_ground_truth, load_names
from signs.metrics import score_dataset
from signs.report import score_text, write_score
from signs.yolo import official_metrics, predict_dets


def evaluate_weights(
    data: Path,
    weights: Path | str,
    split: str,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    batch: int,
    out: Path | None,
    skip_map: bool,
) -> dict:
    names = load_names(data)
    class_to_id = {name: index for index, name in enumerate(names)}
    rows = load_ground_truth(data, split)
    if not rows:
        raise SystemExit(f"No images in the {split} split of {data}.")

    predicted = predict_dets(
        weights=weights,
        images=[path for path, _, _ in rows],
        class_to_id=class_to_id,
        imgsz=imgsz,
        conf=conf,
        device=device,
    )
    scored_images = []
    for path, region, ground_truth in rows:
        scored_images.append((region, ground_truth, predicted.get(str(path.resolve()), [])))
    report = score_dataset(scored_images, names, iou_thresh=iou)

    official = None
    if not skip_map:
        official = official_metrics(
            weights=weights,
            data=data,
            imgsz=imgsz,
            batch=batch,
            split=split,
            device=device,
        )

    if out is not None:
        extra = {
            "weights": str(weights),
            "split": split,
            "conf": conf,
            "iou": iou,
            "official": official,
        }
        write_score(out, report, extra=extra)
    return {"report": report, "official": official, "names": names}


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("evaluate", help="Score a checkpoint on a split")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", required=True, help="Fine-tuned best.pt, or a COCO checkpoint such as yolov8n.pt")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence for the operating-point scores")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="")
    parser.add_argument("--out", type=Path, default=Path("reports/eval"))
    parser.add_argument("--skip-map", action="store_true", help="Skip Ultralytics mAP and only run the operating-point match")
    parser.set_defaults(func=run_evaluate)


def run_evaluate(args: argparse.Namespace) -> int:
    if not args.data.is_file():
        raise SystemExit(f"Dataset file not found: {args.data}")
    result = evaluate_weights(
        data=args.data,
        weights=args.weights,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        batch=args.batch,
        out=args.out,
        skip_map=args.skip_map,
    )
    title = f"{args.weights} on {args.split} at conf {args.conf:.2f}, IoU {args.iou:.2f}"
    print(score_text(title, result["report"]))
    official = result["official"]
    if official:
        print(
            "Ultralytics val: "
            f"mAP50 { _fmt(official.get('map50')) }  "
            f"mAP50-95 { _fmt(official.get('map50_95')) }"
        )
    else:
        print("Ultralytics mAP was not run.")
    if not result["report"].per_region:
        print("No region metadata. Pass a regions file to convert to break results out by country.")
    print(f"Wrote {args.out}")
    return 0


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def comparison_row(name: str, result: dict) -> dict:
    report = result["report"]
    official = result["official"] or {}
    return {
        "model": name,
        "precision": report.precision,
        "recall": report.recall,
        "f1": report.f1,
        "speed_recall": report.speed_recall(),
        "stop_recall": report.stop_recall(),
        "map50": official.get("map50"),
        "map50_95": official.get("map50_95"),
        "tp": report.tp,
        "fp": report.fp,
        "fn": report.fn,
    }


def write_comparison(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "precision",
        "recall",
        "f1",
        "speed_recall",
        "stop_recall",
        "map50",
        "map50_95",
        "tp",
        "fp",
        "fn",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            encoded = {}
            for key, value in row.items():
                if isinstance(value, float):
                    encoded[key] = f"{value:.6f}"
                elif value is None:
                    encoded[key] = ""
                else:
                    encoded[key] = value
            writer.writerow(encoded)
    (path.parent / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
