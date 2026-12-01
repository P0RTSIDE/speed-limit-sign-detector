"""Compare the COCO baseline with fine-tuned YOLOv8n and YOLOv8s.

The baseline is the same yolov8n.pt checkpoint training starts from, with no
fine-tuning. COCO includes a stop sign class and does not include speed
limits, so its speed-limit recall is zero by construction. The fine-tuned
runs use our class head, and we also record mAP50 and mAP50-95 for them.

Pass each fine-tuned run as name=weights. Example:

  python -m signs compare --data data/yolo/data.yaml --baseline yolov8n.pt \\
      --model nano=runs/detect/yolov8n/weights/best.pt \\
      --model small=runs/detect/yolov8s/weights/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from signs.evaluate import comparison_row, evaluate_weights, write_comparison
from signs.report import format_table


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("compare", help="Compare the COCO baseline with fine-tuned models")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", default="yolov8n.pt", help="COCO checkpoint with no fine-tuning")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=WEIGHTS",
        help="Fine-tuned checkpoint. Repeat for nano and small.",
    )
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="")
    parser.add_argument("--out", type=Path, default=Path("reports/compare"))
    parser.set_defaults(func=run_compare)


def run_compare(args: argparse.Namespace) -> int:
    if not args.data.is_file():
        raise SystemExit(f"Dataset file not found: {args.data}")
    jobs: list[tuple[str, str, bool]] = [("coco_yolov8n", args.baseline, True)]
    for spec in args.model:
        if "=" not in spec:
            raise SystemExit(f"--model must look like name=weights, got {spec}")
        name, weights = spec.split("=", 1)
        name = name.strip()
        weights = weights.strip()
        if not name or not weights:
            raise SystemExit(f"--model must look like name=weights, got {spec}")
        jobs.append((name, weights, False))

    rows = []
    for name, weights, skip_map in jobs:
        print(f"Scoring {name}: {weights}")
        result = evaluate_weights(
            data=args.data,
            weights=weights,
            split=args.split,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            batch=args.batch,
            out=args.out / name,
            skip_map=skip_map,
        )
        rows.append(comparison_row(name, result))

    write_comparison(args.out / "comparison.csv", rows)
    print()
    print(
        format_table(
            ["model", "precision", "recall", "f1", "speed_recall", "stop_recall", "map50", "map50_95"],
            [
                [
                    row["model"],
                    row["precision"],
                    row["recall"],
                    row["f1"],
                    row["speed_recall"],
                    row["stop_recall"],
                    row["map50"],
                    row["map50_95"],
                ]
                for row in rows
            ],
        )
    )
    print(f"\nWrote {args.out / 'comparison.csv'}")
    print("map50 is blank for the COCO baseline because that model does not use our class list.")
    return 0
