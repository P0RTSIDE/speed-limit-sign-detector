import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_help_lists_the_commands():
    completed = subprocess.run(
        [sys.executable, "-m", "signs", "--help"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in ("convert", "starter", "train", "evaluate", "compare", "predict"):
        assert name in completed.stdout


def test_convert_command_writes_a_dataset(tmp_path: Path):
    root = tmp_path / "mtsd"
    image = root / "images" / "a.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"")
    annotation = {
        "width": 100,
        "height": 80,
        "objects": [
            {
                "label": "regulatory--maximum-speed-limit-35--g1",
                "bbox": {"xmin": 10, "ymin": 10, "xmax": 30, "ymax": 30},
                "properties": {},
            }
        ],
    }
    (root / "annotations").mkdir()
    (root / "annotations" / "a.json").write_text(json.dumps(annotation))
    out = tmp_path / "yolo"
    completed = subprocess.run(
        [sys.executable, "-m", "signs", "convert", "--mtsd", str(root), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Boxes kept: 1" in completed.stdout
    assert (out / "data.yaml").is_file()
    assert (out / "labels" / "train" / "a.txt").is_file()


def test_convert_requires_a_dataset_path():
    completed = subprocess.run(
        [sys.executable, "-m", "signs", "convert"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
