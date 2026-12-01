"""Draw a small MTSD-shaped set so training can start before the Mapillary download.

The photos are synthetic. Labels use the same Mapillary strings the converter
already understands, and the folders match the train/val layout. Scores from
this set are not the project result on the 52,000 image MTSD release.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH = 480
HEIGHT = 320
SPEEDS = (25, 35, 45, 50, 65)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=max(8, size))
    except TypeError:
        return ImageFont.load_default()


def _text_center(draw: ImageDraw.ImageDraw, center: tuple[float, float], text: str, font, fill) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    draw.text((center[0] - width / 2 - box[0], center[1] - height / 2 - box[1]), text, font=font, fill=fill)


def _speed_us(value: int, size: int) -> Image.Image:
    height = int(size * 1.28)
    image = Image.new("RGBA", (size, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    border = max(2, size // 16)
    draw.rounded_rectangle([0, 0, size - 1, height - 1], radius=max(3, size // 14), fill=(255, 255, 255, 255), outline=(20, 20, 20, 255), width=border)
    _text_center(draw, (size / 2, height * 0.28), "SPEED", _font(max(8, size // 7)), (10, 10, 10, 255))
    _text_center(draw, (size / 2, height * 0.46), "LIMIT", _font(max(8, size // 7)), (10, 10, 10, 255))
    _text_center(draw, (size / 2, height * 0.74), str(value), _font(max(14, int(size * 0.42))), (10, 10, 10, 255))
    return image


def _speed_eu(value: int, size: int) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse([0, 0, size - 1, size - 1], fill=(190, 18, 24, 255))
    inset = max(3, size // 7)
    draw.ellipse([inset, inset, size - 1 - inset, size - 1 - inset], fill=(255, 255, 255, 255))
    _text_center(draw, (size / 2, size / 2), str(value), _font(max(12, int(size * 0.42))), (10, 10, 10, 255))
    return image


def _stop(size: int) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cut = size * 0.29
    points = [
        (cut, 1),
        (size - cut, 1),
        (size - 1, cut),
        (size - 1, size - cut),
        (size - cut, size - 1),
        (cut, size - 1),
        (1, size - cut),
        (1, cut),
    ]
    draw = ImageDraw.Draw(image)
    draw.polygon(points, fill=(196, 16, 24, 255), outline=(255, 255, 255, 255))
    _text_center(draw, (size / 2, size / 2), "STOP", _font(max(10, size // 5)), (255, 255, 255, 255))
    return image


def _yield(size: int) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    outer = [(size / 2, size - 2), (2, 2), (size - 2, 2)]
    inset = max(4, size // 8)
    inner = [(size / 2, size - 2 - inset), (2 + inset, 2 + inset * 0.6), (size - 2 - inset, 2 + inset * 0.6)]
    draw.polygon(outer, fill=(190, 18, 24, 255))
    draw.polygon(inner, fill=(255, 255, 255, 255))
    _text_center(draw, (size / 2, size * 0.42), "YIELD", _font(max(8, size // 8)), (20, 20, 20, 255))
    return image


def _warning(size: int) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    diamond = [(size / 2, 1), (size - 2, size / 2), (size / 2, size - 2), (2, size / 2)]
    draw.polygon(diamond, fill=(240, 190, 20, 255), outline=(20, 20, 20, 255))
    return image


def _background(rng: random.Random) -> Image.Image:
    sky = (rng.randint(150, 220), rng.randint(160, 220), rng.randint(170, 230))
    road = (rng.randint(45, 90), rng.randint(48, 92), rng.randint(50, 95))
    image = Image.new("RGB", (WIDTH, HEIGHT), sky)
    draw = ImageDraw.Draw(image)
    horizon = rng.randint(HEIGHT // 3, HEIGHT // 2)
    draw.polygon([(0, HEIGHT), (WIDTH, HEIGHT), (WIDTH * 0.72, horizon), (WIDTH * 0.28, horizon)], fill=road)
    dash = (230, 200, 70)
    x = WIDTH * 0.38
    y = horizon + 8
    while y < HEIGHT - 4:
        draw.rectangle([x, y, x + 6, min(HEIGHT - 2, y + 14)], fill=dash)
        y += 28
        x += (WIDTH * 0.5 - x) * 0.08
    noise = Image.effect_noise((WIDTH, HEIGHT), rng.randint(6, 18)).convert("RGB")
    return Image.blend(image, noise, 0.18)


def _overlaps(box, others, gap: int = 4) -> bool:
    x1, y1, x2, y2 = box
    for ox1, oy1, ox2, oy2 in others:
        if x1 < ox2 + gap and x2 + gap > ox1 and y1 < oy2 + gap and y2 + gap > oy1:
            return True
    return False


def _one_image(rng: random.Random) -> tuple[Image.Image, list[dict], str]:
    canvas = _background(rng)
    placed: list[tuple[float, float, float, float]] = []
    objects: list[dict] = []
    countries: list[str] = []
    count = rng.randint(1, 3)
    for index in range(count):
        kind = rng.choice(["us", "eu", "stop", "yield", "warning", "us", "eu"])
        size = rng.randint(36, 92)
        if kind == "us":
            value = rng.choice(SPEEDS)
            sign = _speed_us(value, size)
            label = f"regulatory--maximum-speed-limit-{value}--g2"
            countries.append("united states")
        elif kind == "eu":
            value = rng.choice(SPEEDS)
            sign = _speed_eu(value, size)
            label = f"regulatory--maximum-speed-limit-{value}--g1"
            countries.append("germany")
        elif kind == "stop":
            sign = _stop(size)
            label = "regulatory--stop--g1"
            countries.append("united states")
        elif kind == "yield":
            sign = _yield(size)
            label = "regulatory--yield--g1"
            countries.append("united states")
        else:
            sign = _warning(size)
            label = "warning--curve-left--g1"
            countries.append("united states")

        box = None
        for _ in range(30):
            x = rng.randint(4, max(4, WIDTH - sign.width - 4))
            y = rng.randint(4, max(4, HEIGHT - sign.height - 4))
            candidate = (x, y, x + sign.width, y + sign.height)
            if not _overlaps(candidate, placed):
                box = candidate
                break
        if box is None:
            continue
        canvas.paste(sign, (int(box[0]), int(box[1])), sign)
        placed.append(box)
        objects.append(
            {
                "label": label,
                "key": f"{label}-{index}",
                "bbox": {"xmin": box[0], "ymin": box[1], "xmax": box[2], "ymax": box[3]},
                "properties": {"occluded": False, "ambiguous": False, "dummy": False, "out-of-frame": False},
            }
        )
    country = countries[0] if countries else ""
    if len(set(countries)) > 1:
        country = "mixed"
    return canvas, objects, country


def build_starter(out: Path, train_images: int = 80, val_images: int = 20, seed: int = 42) -> dict[str, int]:
    if train_images < 1 or val_images < 1:
        raise SystemExit("The starter set needs at least one training image and one validation image.")
    rng = random.Random(seed)
    counts = {"train": 0, "val": 0, "boxes": 0}
    for split, total in (("train", train_images), ("val", val_images)):
        image_dir = out / split / "images"
        ann_dir = out / split / "annotations"
        image_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        for index in range(total):
            image_id = f"{split}_{index:04d}"
            image, objects, country = _one_image(rng)
            image.save(image_dir / f"{image_id}.jpg", quality=90)
            payload = {
                "width": WIDTH,
                "height": HEIGHT,
                "ispano": False,
                "country": country,
                "objects": objects,
            }
            (ann_dir / f"{image_id}.json").write_text(json.dumps(payload))
            counts[split] += 1
            counts["boxes"] += len(objects)
    return counts


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("starter", help="Draw a small sign set in MTSD format so training can start")
    parser.add_argument("--out", type=Path, default=Path("data/starter"))
    parser.add_argument("--train-images", type=int, default=80)
    parser.add_argument("--val-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(func=run_starter)


def run_starter(args: argparse.Namespace) -> int:
    counts = build_starter(args.out, train_images=args.train_images, val_images=args.val_images, seed=args.seed)
    print(f"Wrote {args.out}")
    print(f"Images: train={counts['train']} val={counts['val']} boxes={counts['boxes']}")
    print("These photos are drawn. They are not the Mapillary Traffic Sign Dataset.")
    return 0
