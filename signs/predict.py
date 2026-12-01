"""Draw detections on one image or a folder of images."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("predict", help="Run a checkpoint on images")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", type=Path, required=True, help="An image file or a folder of images")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--out", type=Path, default=Path("runs/predict"))
    parser.set_defaults(func=run_predict)


def run_predict(args: argparse.Namespace) -> int:
    if not args.source.exists():
        raise SystemExit(f"Source not found: {args.source}")
    from ultralytics import YOLO

    model = YOLO(args.weights)
    kwargs = dict(
        source=str(args.source),
        conf=args.conf,
        imgsz=args.imgsz,
        project=str(args.out),
        name="pred",
        exist_ok=True,
        save=True,
        verbose=False,
    )
    if args.device:
        kwargs["device"] = args.device
    results = model.predict(**kwargs)
    names = {int(index): str(label) for index, label in dict(model.names).items()}
    for result in results:
        print(result.path)
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            print("  no signs")
            continue
        for box, class_id, score in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
            label = names.get(int(class_id), str(int(class_id)))
            x1, y1, x2, y2 = box
            print(f"  {label}  {float(score):.2f}  {x1:.0f} {y1:.0f} {x2:.0f} {y2:.0f}")
    print(f"Annotated images: {args.out / 'pred'}")
    return 0
