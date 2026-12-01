import json
from pathlib import Path

import pytest

from signs.dataset import load_ground_truth, load_names
from signs.labels import CLASS_TO_ID, CLASSES
from signs.convert import convert_dataset
from signs.metrics import Det, score_dataset


def _obj(label, xmin, ymin, xmax, ymax, **props):
    box = {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax}
    return {"label": label, "key": label, "bbox": box, "properties": props}


def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _ann(path: Path, objects, width=100, height=100, **extra):
    payload = {"width": width, "height": height, "ispano": False, "objects": objects}
    payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def test_folder_layout_filters_and_writes_stable_class_ids(tmp_path: Path):
    root = tmp_path / "mtsd"
    _touch(root / "train" / "images" / "street.jpg")
    _ann(
        root / "train" / "annotations" / "street.json",
        [
            _obj("regulatory--maximum-speed-limit-50--g1", 10, 10, 30, 50),
            _obj("warning--railroad-crossing--g1", 40, 40, 60, 70, dummy=True),
            _obj("regulatory--stop--g1", 0, 0, 8, 8, ambiguous=True),
            _obj("regulatory--yield--g1", 70, 70, 90, 95, **{"out-of-frame": True}),
            _obj("regulatory--stop--g2", 60, 10, 80, 40, occluded=True),
        ],
        country="germany",
    )
    _touch(root / "val" / "images" / "other.jpg")
    _ann(
        root / "val" / "annotations" / "other.json",
        [_obj("regulatory--maximum-speed-limit-30--g1", 0.1, 0.1, 0.3, 0.5)],
    )

    out = tmp_path / "yolo"
    stats = convert_dataset(root, out, seed=42)
    assert stats.images["train"] == 1
    assert stats.images["val"] == 1
    assert stats.dropped["dummy"] == 1
    assert stats.dropped["ambiguous"] == 1
    assert stats.dropped["out-of-frame"] == 1
    assert stats.per_class["speed_50"] == 1
    assert stats.per_class["stop"] == 1
    assert "occluded" not in stats.dropped

    label = (out / "labels" / "train" / "street.txt").read_text().splitlines()
    assert label[0].startswith(f"{CLASS_TO_ID['speed_50']} ")
    assert label[0] == "9 0.200000 0.300000 0.200000 0.400000"
    assert label[1].startswith(f"{CLASS_TO_ID['stop']} ")
    assert len(label) == 2

    # The validation box was stored normalized and lands on the same pixels.
    val_line = (out / "labels" / "val" / "other.txt").read_text().strip()
    assert val_line == f"{CLASS_TO_ID['speed_30']} 0.200000 0.300000 0.200000 0.400000"

    names = (out / "classes.txt").read_text().splitlines()
    assert names[0] == "speed_5"
    assert names[9] == "speed_50"
    assert names == list(CLASSES)
    yaml_text = (out / "data.yaml").read_text()
    assert "images/train" in yaml_text
    assert "images/val" in yaml_text
    assert (out / "images" / "train" / "street.jpg").is_symlink()

    regions = (out / "regions.csv").read_text()
    assert "street,train,germany" in regions

    loaded = load_names(out / "data.yaml")
    assert loaded[9] == "speed_50"
    rows = load_ground_truth(out / "data.yaml", "train")
    assert rows[0][1] == "germany"
    assert rows[0][2][0].class_id == 9


def test_split_files_panorama_and_caps(tmp_path: Path):
    root = tmp_path / "mtsd"
    (root / "splits").mkdir(parents=True)
    (root / "splits" / "train.txt").write_text("pano\nplain\nextra\n")
    (root / "splits" / "val.txt").write_text("held\n")
    for image_id in ("pano", "plain", "extra", "held", "ignored"):
        _touch(root / "images" / f"{image_id}.jpg")

    _ann(
        root / "annotations" / "pano.json",
        [
            {
                "label": "regulatory--maximum-speed-limit-40--g1",
                "bbox": {
                    "xmin": 90,
                    "ymin": 10,
                    "xmax": 5,
                    "ymax": 30,
                    "cross_boundary": {
                        "left": {"xmin": 0, "ymin": 10, "xmax": 10, "ymax": 30},
                        "right": {"xmin": 90, "ymin": 10, "xmax": 100, "ymax": 30},
                    },
                },
                "properties": {},
            }
        ],
    )
    _ann(
        root / "annotations" / "plain.json",
        [
            {
                "label": "regulatory--maximum-speed-limit-40--g1",
                "bbox": {"xmin": 90, "ymin": 10, "xmax": 5, "ymax": 30},
                "properties": {},
            },
            _obj("regulatory--maximum-speed-limit-8--g1", 10, 10, 30, 40),
        ],
    )
    _ann(
        root / "annotations" / "extra.json",
        [
            _obj("warning--curve-left--g1", 10, 10, 20, 30),
            _obj("warning--curve-right--g1", 30, 10, 40, 30),
            _obj("information--parking--g1", 50, 10, 70, 30),
            _obj("regulatory--maximum-speed-limit-40--g1", 10, 50, 25, 80),
        ],
    )
    _ann(root / "annotations" / "held.json", [_obj("regulatory--stop--g1", 10, 10, 40, 40)])
    _ann(root / "annotations" / "ignored.json", [_obj("regulatory--stop--g1", 10, 10, 40, 40)])
    (root / "regions.csv").write_text("image_id,region\npano,sweden\nheld,sweden\n")

    out = tmp_path / "yolo"
    stats = convert_dataset(root, out, max_other=1, seed=1)
    assert "ignored" not in stats.images
    assert stats.images["train"] == 3
    assert stats.images["val"] == 1
    assert stats.dropped["bad_bbox"] == 1
    assert stats.per_class["other_sign"] == 1
    assert stats.dropped["other_sign_cap"] == 2

    pano_lines = (out / "labels" / "train" / "pano.txt").read_text().splitlines()
    assert len(pano_lines) == 2
    assert all(line.startswith(f"{CLASS_TO_ID['speed_40']} ") for line in pano_lines)

    names = (out / "classes.txt").read_text().splitlines()
    assert names[len(CLASSES)] == "speed_8"
    plain = (out / "labels" / "train" / "plain.txt").read_text().strip()
    assert plain.startswith(f"{len(CLASSES)} ")
    assert "pano,train,sweden" in (out / "regions.csv").read_text()


def test_speed_only_auto_split_and_limit_are_deterministic(tmp_path: Path):
    root = tmp_path / "mtsd"
    for index in range(10):
        image_id = f"img{index}"
        _touch(root / "images" / f"{image_id}.jpg")
        _ann(
            root / "annotations" / f"{image_id}.json",
            [
                _obj("regulatory--maximum-speed-limit-25--g1", 10, 10, 30, 30),
                _obj("information--highway-exit--g1", 40, 40, 55, 70),
            ],
        )

    first = tmp_path / "a"
    second = tmp_path / "b"
    stats_a = convert_dataset(root, first, seed=42, speed_only=True, limit=3)
    stats_b = convert_dataset(root, second, seed=42, speed_only=True, limit=3)
    assert stats_a.images["train"] == 3
    assert stats_a.images["val"] == 2
    assert "other_sign" not in stats_a.per_class
    assert stats_a.dropped["other_sign"] == 5
    train_a = sorted(path.stem for path in (first / "images" / "train").iterdir())
    train_b = sorted(path.stem for path in (second / "images" / "train").iterdir())
    val_a = sorted(path.stem for path in (first / "images" / "val").iterdir())
    val_b = sorted(path.stem for path in (second / "images" / "val").iterdir())
    assert train_a == train_b
    assert val_a == val_b
    assert set(train_a).isdisjoint(val_a)
    assert len(val_a) == 2


def test_image_size_is_read_when_the_annotation_omits_it(tmp_path: Path):
    pytest.importorskip("PIL")
    from PIL import Image

    root = tmp_path / "mtsd"
    image_path = root / "train" / "images" / "cam.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (20, 10), "white").save(image_path)
    _ann(
        root / "train" / "annotations" / "cam.json",
        [_obj("regulatory--stop--g1", 0, 0, 10, 5)],
        width=None,
        height=None,
    )
    # width=None still writes the keys. Remove them so the converter opens the file.
    payload = json.loads((root / "train" / "annotations" / "cam.json").read_text())
    del payload["width"]
    del payload["height"]
    (root / "train" / "annotations" / "cam.json").write_text(json.dumps(payload))
    _touch(root / "val" / "images" / "empty.png")
    _ann(root / "val" / "annotations" / "empty.json", [])

    out = tmp_path / "yolo"
    convert_dataset(root, out)
    line = (out / "labels" / "train" / "cam.txt").read_text().strip()
    assert line == f"{CLASS_TO_ID['stop']} 0.250000 0.250000 0.500000 0.500000"


def test_loaded_labels_score_against_a_hand_made_prediction(tmp_path: Path):
    root = tmp_path / "mtsd"
    _touch(root / "val" / "images" / "scene.jpg")
    _ann(root / "val" / "annotations" / "scene.json", [_obj("regulatory--maximum-speed-limit-50--g1", 10, 10, 30, 50)])
    _touch(root / "train" / "images" / "fit.jpg")
    _ann(root / "train" / "annotations" / "fit.json", [_obj("regulatory--stop--g1", 10, 10, 40, 40)])
    out = tmp_path / "yolo"
    convert_dataset(root, out)
    rows = load_ground_truth(out / "data.yaml", "val")
    assert len(rows) == 1
    _path, region, ground_truth = rows[0]
    assert region == ""
    perfect = [Det(class_id=ground_truth[0].class_id, box=ground_truth[0].box, conf=0.95)]
    report = score_dataset([("", ground_truth, perfect)], load_names(out / "data.yaml"))
    assert report.tp == 1
    assert report.fp == 0
    assert report.fn == 0
    assert report.per_region == []


def test_missing_dataset_is_an_error(tmp_path: Path):
    with pytest.raises(SystemExit):
        convert_dataset(tmp_path / "missing", tmp_path / "out")
