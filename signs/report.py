"""Write evaluation tables as CSV and plain text."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from signs.metrics import ScoreReport


def format_table(headers: list[str], rows: list[list[object]]) -> str:
    text_rows = [[_cell(value) for value in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in text_rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    lines = [
        "  ".join(header.ljust(widths[i]) for i, header in enumerate(headers)),
        "  ".join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in text_rows:
        lines.append("  ".join(value.ljust(widths[i]) for i, value in enumerate(row)))
    return "\n".join(lines)


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_score(path: Path, report: ScoreReport, extra: dict | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "precision": report.precision,
        "recall": report.recall,
        "f1": report.f1,
        "tp": report.tp,
        "fp": report.fp,
        "fn": report.fn,
        "speed_recall": report.speed_recall(),
        "stop_recall": report.stop_recall(),
    }
    if extra:
        payload.update(extra)
    (path / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    with (path / "per_class.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_id", "name", "tp", "fp", "fn", "precision", "recall", "f1", "support"])
        for row in report.per_class:
            writer.writerow(
                [
                    row.class_id,
                    row.name,
                    row.tp,
                    row.fp,
                    row.fn,
                    f"{row.precision:.6f}",
                    f"{row.recall:.6f}",
                    f"{row.f1:.6f}",
                    row.support,
                ]
            )

    if report.per_region:
        with (path / "per_region.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "region",
                    "images",
                    "tp",
                    "fp",
                    "fn",
                    "precision",
                    "recall",
                    "speed_recall",
                    "stop_recall",
                ]
            )
            for row in report.per_region:
                writer.writerow(
                    [
                        row.region,
                        row.images,
                        row.tp,
                        row.fp,
                        row.fn,
                        f"{row.precision:.6f}",
                        f"{row.recall:.6f}",
                        f"{row.speed_recall:.6f}",
                        f"{row.stop_recall:.6f}",
                    ]
                )


def score_text(title: str, report: ScoreReport) -> str:
    lines = [
        title,
        (
            f"micro precision {report.precision:.4f}  "
            f"recall {report.recall:.4f}  "
            f"f1 {report.f1:.4f}  "
            f"tp {report.tp}  fp {report.fp}  fn {report.fn}"
        ),
        f"speed limit recall {report.speed_recall():.4f}  stop recall {report.stop_recall():.4f}",
    ]
    if report.per_class:
        lines.append("")
        lines.append(
            format_table(
                ["class", "precision", "recall", "f1", "support"],
                [
                    [row.name, row.precision, row.recall, row.f1, row.support]
                    for row in report.per_class
                ],
            )
        )
    if report.per_region:
        lines.append("")
        lines.append(
            format_table(
                ["region", "images", "recall", "speed_recall", "stop_recall"],
                [
                    [row.region, row.images, row.recall, row.speed_recall, row.stop_recall]
                    for row in report.per_region
                ],
            )
        )
    return "\n".join(lines)
