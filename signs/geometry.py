"""Bounding box conversions between MTSD JSON and YOLO labels."""

from __future__ import annotations

Box = tuple[float, float, float, float]


def _as_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _looks_normalized(xmin: float, ymin: float, xmax: float, ymax: float, width: float, height: float) -> bool:
    """MTSD boxes are pixels. Treat a box as normalized only when every corner is in [0, 1] on a real image."""
    if width <= 1.5 or height <= 1.5:
        return False
    corners = (xmin, ymin, xmax, ymax)
    return all(0.0 <= value <= 1.0 for value in corners)


def _pixel_box(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    width: float,
    height: float,
) -> Box | None:
    if _looks_normalized(xmin, ymin, xmax, ymax, width, height):
        xmin *= width
        xmax *= width
        ymin *= height
        ymax *= height
    xmin = min(max(xmin, 0.0), width)
    xmax = min(max(xmax, 0.0), width)
    ymin = min(max(ymin, 0.0), height)
    ymax = min(max(ymax, 0.0), height)
    if xmax - xmin < 1.0 or ymax - ymin < 1.0:
        return None
    return (xmin, ymin, xmax, ymax)


def mtsd_boxes(bbox: dict, width: float, height: float) -> list[Box]:
    """Return pixel xyxy boxes for one annotation object.

    Panorama signs that wrap the image edge are stored with xmin > xmax and a
    cross_boundary split. Each half becomes its own box. A wrap without that
    split is dropped, because one YOLO box cannot cross the seam.
    """
    if width <= 0 or height <= 0:
        return []

    cross = bbox.get("cross_boundary")
    if isinstance(cross, dict) and cross:
        boxes: list[Box] = []
        for side in cross.values():
            if not isinstance(side, dict):
                continue
            parsed = _corners(side)
            if parsed is None:
                continue
            box = _pixel_box(*parsed, width, height)
            if box is not None:
                boxes.append(box)
        if boxes:
            return boxes

    parsed = _corners(bbox)
    if parsed is None:
        return []
    xmin, ymin, xmax, ymax = parsed
    if xmin > xmax:
        return []
    box = _pixel_box(xmin, ymin, xmax, ymax, width, height)
    return [] if box is None else [box]


def _corners(bbox: dict) -> tuple[float, float, float, float] | None:
    xmin = _as_float(bbox.get("xmin"))
    ymin = _as_float(bbox.get("ymin"))
    xmax = _as_float(bbox.get("xmax"))
    ymax = _as_float(bbox.get("ymax"))
    if None in (xmin, ymin, xmax, ymax):
        return None
    return (xmin, ymin, xmax, ymax)  # type: ignore[return-value]


def yolo_line(class_id: int, box: Box, width: float, height: float) -> str:
    xmin, ymin, xmax, ymax = box
    cx = ((xmin + xmax) / 2.0) / width
    cy = ((ymin + ymax) / 2.0) / height
    bw = (xmax - xmin) / width
    bh = (ymax - ymin) / height
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    bw = min(max(bw, 0.0), 1.0)
    bh = min(max(bh, 0.0), 1.0)
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def yolo_to_xyxy(cx: float, cy: float, bw: float, bh: float, width: float, height: float) -> Box:
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return (x1, y1, x2, y2)


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union
