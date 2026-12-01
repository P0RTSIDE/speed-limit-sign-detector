"""Fine-tune a COCO-pretrained YOLOv8 model on the converted dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from signs.yolo import train_model


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("train", help="Fine-tune YOLOv8")
    parser.add_argument("--data", type=Path, required=True, help="data.yaml from convert")
    parser.add_argument("--model", default="yolov8n.pt", help="Checkpoint to start from, usually yolov8n.pt or yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="", help="Blank for auto, 0 for the first GPU, or cpu")
    parser.add_argument("--name", default="", help="Run name. Defaults to the checkpoint name.")
    parser.add_argument("--project", default="", help="Folder under runs/detect. Blank saves to runs/detect/<name>.")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(func=run_train)


def run_train(args: argparse.Namespace) -> int:
    if not args.data.is_file():
        raise SystemExit(f"Dataset file not found: {args.data}")
    name = args.name or Path(args.model).stem
    weights_dir = Path("runs/detect")
    if args.project:
        weights_dir = weights_dir / args.project
    weights_dir = weights_dir / name
    print(f"Training {args.model} for {args.epochs} epochs on {args.data}")
    print(f"Image size {args.imgsz}, batch {args.batch}. Weights go to {weights_dir}")
    train_model(
        model=args.model,
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=name,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
    )
    print(f"Best weights: {weights_dir / 'weights' / 'best.pt'}")
    return 0
