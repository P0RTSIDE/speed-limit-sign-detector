"""Thin wrappers around Ultralytics so the rest of the code can stay testable without it."""

from __future__ import annotations

from pathlib import Path

from signs.labels import resolve_predicted_name
from signs.metrics import Det


def train_model(
    model: str,
    data: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    project: str,
    name: str,
    patience: int,
    workers: int,
    seed: int,
    device: str,
) -> None:
    from ultralytics import YOLO

    yolo = YOLO(model)
    kwargs = dict(
        data=str(data),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=name,
        patience=patience,
        workers=workers,
        seed=seed,
        exist_ok=True,
        pretrained=True,
        plots=True,
    )
    # Ultralytics already saves under runs/<task>. Passing runs/detect nests that folder twice.
    if project:
        kwargs["project"] = project
    if device:
        kwargs["device"] = device
    yolo.train(**kwargs)


def official_metrics(
    weights: Path | str,
    data: Path,
    imgsz: int,
    batch: int,
    split: str,
    device: str,
) -> dict[str, float | None]:
    """mAP from Ultralytics validation. Only meaningful when the head matches our classes."""
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    kwargs = dict(
        data=str(data),
        imgsz=imgsz,
        batch=batch,
        split=split,
        plots=False,
        verbose=False,
    )
    if device:
        kwargs["device"] = device
    metrics = yolo.val(**kwargs)
    scores = dict(getattr(metrics, "results_dict", {}) or {})
    return {
        "precision": _maybe_float(scores.get("metrics/precision(B)")),
        "recall": _maybe_float(scores.get("metrics/recall(B)")),
        "map50": _maybe_float(scores.get("metrics/mAP50(B)")),
        "map50_95": _maybe_float(scores.get("metrics/mAP50-95(B)")),
    }


def predict_dets(
    weights: Path | str,
    images: list[Path],
    class_to_id: dict[str, int],
    imgsz: int,
    conf: float,
    device: str,
) -> dict[str, list[Det]]:
    """Run a model and return normalized xyxy boxes keyed by image path.

    Predictions whose class is not in our list are dropped. COCO's stop sign
    is renamed to stop. That is the whole baseline: it can hit stop signs and
    cannot read a speed limit.
    """
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    names = {int(index): str(label) for index, label in dict(yolo.names).items()}
    found: dict[str, list[Det]] = {str(path.resolve()): [] for path in images}
    # Street photos are large. Predicting the whole list at once decodes every
    # image up front and can exhaust memory, so run a short batch at a time.
    step = 16
    for start in range(0, len(images), step):
        chunk = images[start : start + step]
        kwargs = dict(
            source=[str(path) for path in chunk],
            stream=True,
            imgsz=imgsz,
            conf=conf,
            verbose=False,
        )
        if device:
            kwargs["device"] = device
        for result in yolo.predict(**kwargs):
            height, width = result.orig_shape
            dets: list[Det] = []
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.tolist()
                classes = boxes.cls.tolist()
                confs = boxes.conf.tolist()
                for box, class_id, score in zip(xyxy, classes, confs):
                    raw = names.get(int(class_id), str(int(class_id)))
                    mapped = resolve_predicted_name(raw, class_to_id)
                    if mapped is None:
                        continue
                    x1, y1, x2, y2 = box
                    dets.append(
                        Det(
                            class_id=mapped,
                            conf=float(score),
                            box=(x1 / width, y1 / height, x2 / width, y2 / height),
                        )
                    )
            found[str(Path(result.path).resolve())] = dets
    return found


def _maybe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
