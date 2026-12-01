"""Map Mapillary traffic sign labels onto a stable YOLO class list.

Speed limit values stay separate classes so the detector has to read the
number, not only find a sign. Stop and yield stay separate because those are
the signs a COCO pretrained model can be compared against. Every remaining
sign collapses to other_sign. That class is large on purpose: MTSD is
imbalanced, and the converter can cap it when we train on a subset.
"""

from __future__ import annotations

import re

# 5, 10, ... 130. These cover the US and metric limits that show up often.
# A limit outside this list is appended after these ids, so the ids here
# do not move when a rare value appears.
SPEED_VALUES: tuple[int, ...] = tuple(range(5, 135, 5))

CLASSES: tuple[str, ...] = tuple(f"speed_{value}" for value in SPEED_VALUES) + (
    "end_of_speed_limit",
    "minimum_speed",
    "stop",
    "yield",
    "other_sign",
)

CLASS_TO_ID: dict[str, int] = {name: index for index, name in enumerate(CLASSES)}

# COCO's detector has a stop-sign class and no speed-limit classes.
COCO_ALIASES = {
    "stop sign": "stop",
    "yield sign": "yield",
}

_SPEED_PART = re.compile(
    r"^(?:[a-z0-9]+-)*(?:maximum-speed-limit|speed-limit)-(\d+)$"
)


def map_label(label: str) -> str | None:
    """Return our class name for one MTSD label.

    Empty labels are dropped. Anything that is a real sign but not a speed
    limit, stop, or yield becomes other_sign.
    """
    parts = [part.strip().lower() for part in label.split("--") if part.strip()]
    if not parts:
        return None

    for part in parts:
        if part.startswith("end-of-") and "speed-limit" in part:
            return "end_of_speed_limit"
        if part.startswith("minimum-speed"):
            return "minimum_speed"

    for part in parts:
        if "end-of" in part or "minimum" in part:
            continue
        match = _SPEED_PART.match(part)
        if match:
            return f"speed_{int(match.group(1))}"

    for part in parts:
        if part == "stop":
            return "stop"
        if part == "yield" or part.startswith("give-way"):
            return "yield"

    return "other_sign"


def resolve_predicted_name(name: str, class_to_id: dict[str, int]) -> int | None:
    """Map a model class name onto our ids. Unknown COCO classes are ignored."""
    key = name.strip().lower()
    if key in class_to_id:
        return class_to_id[key]
    alias = COCO_ALIASES.get(key)
    if alias is not None and alias in class_to_id:
        return class_to_id[alias]
    return None


def ordered_names(extra: list[str]) -> list[str]:
    """Canonical classes first, then rare speed values, then anything else."""
    speeds: list[tuple[int, str]] = []
    rest: list[str] = []
    seen = set(CLASSES)
    for name in extra:
        if name in seen:
            continue
        seen.add(name)
        match = re.fullmatch(r"speed_(\d+)", name)
        if match:
            speeds.append((int(match.group(1)), name))
        else:
            rest.append(name)
    speeds.sort()
    rest.sort()
    return list(CLASSES) + [name for _, name in speeds] + rest
