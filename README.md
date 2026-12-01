# Speed Limit and Traffic Sign Detection

Aiden Xie, Maitreya Das, Sol Abrian

YOLOv8 detector that finds traffic signs in street photos and reads the speed limit on them. Training data is the fully annotated Mapillary Traffic Sign Dataset (MTSD).

## Motivation

Driver assistance and self driving cars need the current speed limit. Most cars take that from GPS map data. Maps go out of date when a limit changes or a road closes. A camera can read the same sign a driver sees.

Signs can be small, far away, blocked by a tree or a truck, or hard to read in bad weather, and the designs change from country to country. Speeding is a major cause of road crashes. A model that reads the sign can warn the driver or slow the car, can feed corrections back into the map, and can flag signs that are missing or damaged.

## Dataset

MTSD is a public set of street level photos with traffic signs from many countries. The fully annotated portion has about 52,000 images and about 257,000 boxes. Labels are bounding boxes and class names such as `regulatory--maximum-speed-limit-50--g1`, stop, and yield. We do not collect new labels.

The full release is large, classes are imbalanced, many signs are tiny, and sign designs differ by country. Conversion can keep a subset (`--limit`) so a training run fits on Colab.

Download the fully annotated images and annotations from the Mapillary Traffic Sign Dataset page and arrange them in either layout:

```
data/mtsd/
  train/images/  train/annotations/
  val/images/    val/annotations/
```

```
data/mtsd/
  images/
  annotations/
  splits/train.txt
  splits/val.txt
  regions.csv
```

`splits/*.txt` is one image id per line. `regions.csv` has the columns `image_id,region` when results should be broken out by country. The annotation JSON does not always include a country, so this file is optional. If neither a `train`/`val` folder nor a split file is present, 20 percent of the images are held out for validation. The seed is fixed, so the same images stay in validation.

The partially annotated MTSD release is a different download. This project uses the fully annotated set, where the signs in each image were checked.

## Classes

Each maximum speed limit is its own class (`speed_25`, `speed_50`, and the other values from 5 to 130 in steps of 5). The model has to read the number, not only find a round sign. End of speed limit and minimum speed are their own classes. Stop and yield stay separate. Every other sign is `other_sign`.

Those class indexes do not change between a subset and the full set. A limit that is not one of those values, such as 8, is appended after the fixed list.

Boxes marked dummy, ambiguous, or out of frame are dropped. Occluded signs are kept, because occlusion is one of the cases the camera will see. A panorama sign that wraps the image edge is stored by MTSD as two halves in `cross_boundary`, and both halves are written out. Images are linked, not copied, so the YOLO folder does not duplicate the photos.

## Method

The detector is YOLOv8. It looks at the whole image once and returns a box and a class for every sign. Training starts from the COCO pretrained checkpoint (`yolov8n.pt` or `yolov8s.pt`), which already knows edges and simple object shapes, and fine tunes that checkpoint on MTSD.

The loss is the default YOLOv8 loss. Box regression measures how far the predicted box is from the labeled box, including distribution focal loss on the box edges. Classification measures how wrong the class is. We do not add a custom loss. YOLOv8 does not use a separate objectness head the way earlier YOLO versions did. The classification head is what decides whether a location is a sign, and which sign it is.

The training defaults are 50 epochs, image size 640, and batch 16 for yolov8n. On a Colab T4, batch 8 is a safer start for yolov8s. If a run is too slow, lower `--limit` or `--imgsz`.

## How we tell that it worked

Evaluation uses the validation images, which are held out of training.

Two views are reported:

- An operating point at confidence 0.25 and IoU 0.5: precision, recall, and F1, overall and per class. Speed limit recall groups the `speed_*` classes. A box counts as correct only when the class matches, so a prediction of 40 on a sign that says 50 is a miss.
- Ultralytics validation on a fine tuned checkpoint: mAP50 and mAP50-95.

When region metadata was provided, recall is also reported per region, to see whether countries with different sign designs are harder.

## Comparisons

The two comparisons from the project plan:

1. COCO YOLOv8n with no fine tuning, using the same `yolov8n.pt` file training starts from. COCO includes a stop sign class and a traffic light class. It does not include speed limits, so it cannot read a limit. We score it at the same operating point. Speed limit recall for this baseline is zero because those classes are not in its vocabulary. mAP is left blank for the baseline, because its class head is not our class list, and the two mAP numbers would not mean the same thing.
2. Fine tuned yolov8n against fine tuned yolov8s, to see whether the larger model is worth the extra training time.

## Setup

Python 3.10 or newer.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Commands

Convert a subset of 4,000 training images and 800 validation images:

```
python -m signs convert --mtsd data/mtsd --out data/yolo --limit 4000 --val-limit 800
```

Other convert flags: `--speed-only` drops `other_sign`, `--max-other 5000` caps that class, `--min-side 12` drops tiny boxes, `--skip-occluded` drops occluded signs, and `--regions` points at a country file.

Train:

```
python -m signs train --data data/yolo/data.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16 --name yolov8n
python -m signs train --data data/yolo/data.yaml --model yolov8s.pt --epochs 50 --imgsz 640 --batch 8 --name yolov8s
```

`--device` defaults to whatever Ultralytics finds. Pass `--device cpu` to force CPU, or `--device 0` for the first GPU.

Evaluate one checkpoint, then compare the baseline with both fine tuned models:

```
python -m signs evaluate --data data/yolo/data.yaml --weights runs/detect/yolov8n/weights/best.pt
python -m signs compare --data data/yolo/data.yaml --baseline yolov8n.pt \
    --model nano=runs/detect/yolov8n/weights/best.pt \
    --model small=runs/detect/yolov8s/weights/best.pt
```

Run a checkpoint on a photo. The annotated image is written under `runs/predict/pred/`.

```
python -m signs predict --weights runs/detect/yolov8n/weights/best.pt --source path/to/photo.jpg
```

## Starter training run

The Mapillary download is about 42 GB and the site asks you to log in before it will send the files. To start the same training loop before that archive is unpacked, draw a small set of speed limit, stop, and yield signs. The files use Mapillary label strings and the train/val folder layout, so convert and train do not change.

```
python -m signs starter --out data/starter --train-images 80 --val-images 20
python -m signs convert --mtsd data/starter --out data/starter_yolo
python -m signs train --data data/starter_yolo/data.yaml --model yolov8n.pt --epochs 20 --imgsz 320 --batch 4 --device cpu --workers 2 --name yolov8n_starter
```

These photos are drawn. They are not MTSD, and a score from this run is not the result on the 52,000 image set. When `data/mtsd` is unpacked, use the convert and train commands in the section above.

## Tests

The tests check label mapping, the MTSD to YOLO conversion, the starter set, and the precision and recall match. They do not download MTSD and they do not train a model.

```
pytest
```

## Layout

`signs/` holds conversion, training, evaluation, and inference. `tests/` holds the checks above. Training runs go to `runs/` and score tables go to `reports/`. The dataset, the runs, and the reports are local and are not part of the repository.

## Reference

Christian Ertler, Jerneja Mislej, Tobias Ollmann, Lorenzo Porzi, Gerhard Neuhold, and Yubin Kuang. The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale. European Conference on Computer Vision (ECCV), 2020.

Dataset page: https://www.mapillary.com/dataset/trafficsign

Paper: https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123680069.pdf
