"""Precision and recall by matching boxes at one IoU threshold.

Official mAP comes from Ultralytics validation. These counts are the shared
operating point we can also compute for the COCO baseline, which does not
share our class head, and for a per-region breakdown.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from signs.geometry import Box, iou


@dataclass
class Det:
    class_id: int
    box: Box
    conf: float = 1.0


@dataclass
class ClassScore:
    class_id: int
    name: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if p + r == 0.0:
            return 0.0
        return 2.0 * p * r / (p + r)

    @property
    def support(self) -> int:
        return self.tp + self.fn


@dataclass
class RegionScore:
    region: str
    images: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    speed_tp: int = 0
    speed_fn: int = 0
    stop_tp: int = 0
    stop_fn: int = 0

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def speed_recall(self) -> float:
        return _ratio(self.speed_tp, self.speed_tp + self.speed_fn)

    @property
    def stop_recall(self) -> float:
        return _ratio(self.stop_tp, self.stop_tp + self.stop_fn)


@dataclass
class ScoreReport:
    per_class: list[ClassScore] = field(default_factory=list)
    per_region: list[RegionScore] = field(default_factory=list)
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if p + r == 0.0:
            return 0.0
        return 2.0 * p * r / (p + r)

    def class_named(self, name: str) -> ClassScore | None:
        for row in self.per_class:
            if row.name == name:
                return row
        return None

    def speed_recall(self) -> float:
        tp = fn = 0
        for row in self.per_class:
            if row.name.startswith("speed_"):
                tp += row.tp
                fn += row.fn
        return _ratio(tp, tp + fn)

    def stop_recall(self) -> float:
        row = self.class_named("stop")
        if row is None:
            return 0.0
        return row.recall


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def match_image(ground_truth: list[Det], predictions: list[Det], iou_thresh: float) -> tuple[int, int, int, dict[int, tuple[int, int, int]]]:
    """Greedy one-to-one match. Predictions are taken from highest confidence down.

    A match counts only when the class agrees. A speed_50 box predicted as
    speed_40 is a false positive for 40 and a false negative for 50.
    """
    order = sorted(range(len(predictions)), key=lambda i: predictions[i].conf, reverse=True)
    used = [False] * len(ground_truth)
    per_class: dict[int, list[int]] = {}

    def bucket(class_id: int) -> list[int]:
        return per_class.setdefault(class_id, [0, 0, 0])

    tp = fp = 0
    for index in order:
        pred = predictions[index]
        best_iou = 0.0
        best_gt = -1
        for gt_index, gt in enumerate(ground_truth):
            if used[gt_index] or gt.class_id != pred.class_id:
                continue
            overlap = iou(pred.box, gt.box)
            if overlap > best_iou:
                best_iou = overlap
                best_gt = gt_index
        if best_gt >= 0 and best_iou >= iou_thresh:
            used[best_gt] = True
            tp += 1
            bucket(pred.class_id)[0] += 1
        else:
            fp += 1
            bucket(pred.class_id)[1] += 1

    fn = 0
    for gt_index, gt in enumerate(ground_truth):
        if not used[gt_index]:
            fn += 1
            bucket(gt.class_id)[2] += 1

    return tp, fp, fn, {class_id: (counts[0], counts[1], counts[2]) for class_id, counts in per_class.items()}


def score_dataset(
    images: list[tuple[str, list[Det], list[Det]]],
    class_names: list[str],
    iou_thresh: float = 0.5,
    speed_ids: set[int] | None = None,
    stop_id: int | None = None,
) -> ScoreReport:
    """Score a list of (region, ground truth, predictions).

    Region may be an empty string. Those images stay in the overall score and
    are left out of the per-region table.
    """
    if speed_ids is None:
        speed_ids = {i for i, name in enumerate(class_names) if name.startswith("speed_")}
    if stop_id is None and "stop" in class_names:
        stop_id = class_names.index("stop")

    totals: dict[int, list[int]] = {}
    regions: dict[str, RegionScore] = {}
    report = ScoreReport()

    for region, ground_truth, predictions in images:
        tp, fp, fn, per_class = match_image(ground_truth, predictions, iou_thresh)
        report.tp += tp
        report.fp += fp
        report.fn += fn
        for class_id, counts in per_class.items():
            slot = totals.setdefault(class_id, [0, 0, 0])
            slot[0] += counts[0]
            slot[1] += counts[1]
            slot[2] += counts[2]

        name = region.strip()
        if not name:
            continue
        row = regions.setdefault(name, RegionScore(region=name))
        row.images += 1
        row.tp += tp
        row.fp += fp
        row.fn += fn
        for class_id, counts in per_class.items():
            if class_id in speed_ids:
                row.speed_tp += counts[0]
                row.speed_fn += counts[2]
            if stop_id is not None and class_id == stop_id:
                row.stop_tp += counts[0]
                row.stop_fn += counts[2]

    for class_id in sorted(totals):
        tp, fp, fn = totals[class_id]
        if tp + fp + fn == 0:
            continue
        name = class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id)
        report.per_class.append(ClassScore(class_id=class_id, name=name, tp=tp, fp=fp, fn=fn))

    report.per_region = [regions[key] for key in sorted(regions)]
    return report
