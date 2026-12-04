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

The baseline is COCO YOLOv8n with no fine tuning, the same `yolov8n.pt` file training starts from. COCO includes a stop sign class and a traffic light class. It does not include speed limits, so it cannot read a limit. Both models are scored at the same operating point. Speed limit recall for this baseline is zero because those classes are not in its vocabulary. mAP is left blank for the baseline, because its class head is not our class list, and the two mAP numbers would not mean the same thing.

The larger YOLOv8s checkpoint can be trained with the command below. This repository reports the nano run and a YOLOv8s run trained on a GPU. The YOLOv8s scores are a separate comparison, and the nano numbers stay as published.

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

`--device` defaults to whatever Ultralytics finds. Pass `--device cpu` to force CPU, or `--device 0` for the first GPU. The reported nano run used `--batch 8 --device cpu`, because that machine had no GPU. The YOLOv8s run used `--batch 8 --device 0`.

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

## Results

These scores use Mapillary's own train and val lists. Convert kept 4,000 of the 36,588 training images and 800 of the 5,319 validation images, seed 42. The test list was not scored.

That conversion kept 14,963 boxes. 13,648 of them are `other_sign`. It dropped 7,532 ambiguous boxes, 799 dummy boxes, and 199 out of frame boxes. Occluded signs were kept.

The reported model is `yolov8n.pt` fine tuned for 50 epochs, image size 640, batch 8, on CPU. Ultralytics selected AdamW. The run took 12.3 hours. The saved best checkpoint is epoch 42, chosen by mAP50-95.

The validation set has 800 images and 2,479 boxes. The operating point is confidence 0.25 and IoU 0.5. A box counts only when the class matches. mAP is Ultralytics validation on the fine tuned checkpoint.

| Model | Precision | Recall | F1 | Speed limit recall | Stop recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| COCO YOLOv8n, no fine tuning | 0.235 | 0.003 | 0.006 | 0.000 | 0.242 |  |  |
| Fine tuned YOLOv8n | 0.598 | 0.474 | 0.529 | 0.016 | 0.273 | 0.156 | 0.121 |

At that operating point the fine tuned model is mostly finding `other_sign`: 1,155 of 2,273. Speed limit recall is 2 of 122 boxes, one `speed_30` and one `speed_60`. Stop is 9 of 33, against 8 of 33 for the COCO model. Yield is 9 of 49. The COCO model has no yield class and no speed limit classes, so those recalls are zero.

During training, the best mAP50-95 was 0.120 at epoch 42, with mAP50 0.156. The highest mAP50 was 0.158 at epoch 27.

The YOLOv8s run is a separate comparison on a GPU. The published nano row stays in the table above. Those weights were not on this machine, so nano was not scored on this conversion.

This run's conversion kept 4,000 training images and 800 validation images. It kept 15,186 boxes. 13,913 of them are `other_sign`. It dropped 7,603 ambiguous boxes, 657 dummy boxes, and 150 out of frame boxes.

YOLOv8s was fine tuned for 50 epochs, image size 640, batch 8, on an RTX 4060, with 4 workers and seed 42. All 50 epochs finished. The logged training time was 41 minutes. Ultralytics saved the best checkpoint at epoch 30, chosen by mAP50-95. In the training log that epoch is mAP50 0.170 and mAP50-95 0.121. Epoch 50 was lower, at mAP50 0.128 and mAP50-95 0.096.

This conversion's validation set has 800 images and 2,498 boxes. The operating point is the same: confidence 0.25 and IoU 0.5. The nano row below is the published score. The COCO row is a new score on this conversion. mAP is blank for COCO, because its class head is not our class list. The YOLOv8s mAP in the table is a fresh Ultralytics validation of the saved checkpoint.

| Model | Precision | Recall | F1 | Speed limit recall | Stop recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| COCO YOLOv8n, no fine tuning, this conversion | 0.235 | 0.003 | 0.006 | 0.000 | 0.364 |  |  |
| Fine tuned YOLOv8n, published | 0.598 | 0.474 | 0.529 | 0.016 | 0.273 | 0.156 | 0.121 |
| Fine tuned YOLOv8s | 0.633 | 0.510 | 0.565 | 0.065 | 0.409 | 0.170 | 0.127 |

At that operating point YOLOv8s is mostly finding `other_sign`: 1,242 of 2,309. Speed limit recall is 8 of 123 boxes: one `speed_20`, two `speed_30`, one `speed_35`, and four `speed_40`. Stop is 9 of 22, against 8 of 22 for the COCO model on this conversion. Yield is 16 of 42. The COCO model has no yield class and no speed limit classes, so those recalls are zero. The published nano stop count, 9 of 33, comes from the other conversion.

`results/per_class_comparison.csv` lines up each class for the published nano run, the COCO baseline on this conversion, and YOLOv8s. The supports differ because the conversions are not the same images. Published COCO class counts stay in `results/per_class_coco.csv`. The YOLOv8s class counts are in `results/per_class_yolov8s.csv`, and the epoch log is in `results/training_yolov8s.csv`.

![Validation scores for COCO, the published nano run, and YOLOv8s](deliverables/figures/coco_nano_yolov8s.png)

![Recall by sign type for COCO and YOLOv8s on this conversion](deliverables/figures/recall_by_type_yolov8s.png)

![YOLOv8s validation mAP by epoch](deliverables/figures/training_map_yolov8s.png)

![Share of YOLOv8s training boxes that are other signs](deliverables/figures/training_mix_yolov8s.png)

No country file came with the download used for the published nano run, so there is no per country table for that run. Class counts and the epoch logs are in `results/`.

## Tests

The tests check label mapping, the MTSD to YOLO conversion, the starter set, and the precision and recall match. They do not download MTSD and they do not train a model.

```
pytest
```

## Layout

`signs/` holds conversion, training, evaluation, and inference. `tests/` holds the checks above. `results/` holds the validation tables from the reported runs. Training runs go to `runs/` and fresh score tables go to `reports/`. The dataset, the weight files, and those local run folders are not part of the repository.

## Reference

Christian Ertler, Jerneja Mislej, Tobias Ollmann, Lorenzo Porzi, Gerhard Neuhold, and Yubin Kuang. The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale. European Conference on Computer Vision (ECCV), 2020.

Dataset page: https://www.mapillary.com/dataset/trafficsign

Paper: https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123680069.pdf
