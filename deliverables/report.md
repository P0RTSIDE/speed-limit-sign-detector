# Speed Limit and Traffic Sign Detection

Aiden Xie, Maitreya Das, Sol Abrian

## 1. Introduction

Driver assistance systems usually take the speed limit from a map. Maps go out of date when a city changes a limit or a road closes. A camera can read the sign the driver sees and can warn the driver, slow the car, or send a correction back to the map.

The hard part is the sign itself. It may be small, far away, partly blocked, or hard to read in bad weather, and the artwork changes from country to country. This project trains a detector that finds traffic signs in a street photo and reads the speed limit printed on them.

## 2. Related Work

Traffic sign recognition has often been studied on cropped signs. The German Traffic Sign Recognition Benchmark is a classification contest: the sign is already cut out of the photo, and the task is to name it [1]. Detection in a full street photo is a different problem. The Tsinghua-Tencent 100K dataset pairs full scenes with sign boxes and was built to study small signs in the wild [2].

The Mapillary Traffic Sign Dataset is the source we train on. It labels signs in street photos from many countries, with a fully annotated portion of about 52,000 images [3]. The labels are fine grained, down to a specific speed limit, which matches the goal of reading the number rather than only finding a round sign.

The detector is YOLOv8, from the YOLO line of one stage detectors [4, 5]. A one stage model looks at the image once and returns a box and a class for every object. We start from weights trained on COCO, a general object dataset that includes a stop sign class and does not include speed limits [6]. Those weights already respond to edges and simple shapes, so fine tuning can spend its time on signs.

## 3. Method

Each maximum speed limit is its own class, from speed_5 through speed_130 in steps of 5. End of speed limit and minimum speed are separate classes. Stop and yield stay separate. Every other sign is other_sign. A prediction of 40 on a sign that says 50 is a miss.

Mapillary stores one JSON file per image, with pixel boxes. Our conversion writes the YOLO label format. Boxes marked dummy, ambiguous, or out of frame are dropped. Occluded signs are kept. A panorama sign that wraps the image edge is stored as two halves, and both halves are written out. Images are linked, not copied.

Training fine tunes the COCO YOLOv8n checkpoint. The loss is the default YOLOv8 loss. The box term penalizes a predicted box that does not sit on the labeled box, including a term on the box edges. The class term penalizes a wrong class. YOLOv8 does not use a separate objectness score the way earlier YOLO versions did. The class head decides both whether a location is a sign and which sign it is. We did not add a custom loss. The network itself is the Ultralytics implementation [5]. The code we wrote is the label conversion, the class list, and the scoring.

## 4. Experiments and Results

We use the fully annotated Mapillary release and Mapillary's own split: 36,588 training images, 5,319 validation images, and 10,543 test images. The reported run keeps 4,000 training images and 800 validation images after a shuffle with seed 42. The test list was not scored. No country file was in the download, so results are not broken out by country.

Conversion of that subset kept 14,963 boxes. 13,648 of them are other_sign. It dropped 7,532 ambiguous boxes, 799 dummy boxes, and 199 out of frame boxes.

The model is YOLOv8n, image size 640, batch 8, 50 epochs, on CPU. Ultralytics selected AdamW with learning rate 0.000286. The run took 12.3 hours. The saved checkpoint is epoch 42, chosen by mAP50-95. The larger YOLOv8s model is the planned second comparison and was still training when these numbers were written, so it is not in the table.

The validation set has 800 images and 2,479 boxes. At confidence 0.25 and IoU 0.5, a box counts only when the class matches. mAP is Ultralytics validation. It is blank for the COCO model because that model does not use our class list.

| Model | Precision | Recall | F1 | Speed recall | Stop recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| COCO YOLOv8n, no fine tuning | 0.235 | 0.003 | 0.006 | 0.000 | 0.242 |  |  |
| Fine tuned YOLOv8n | 0.598 | 0.474 | 0.529 | 0.016 | 0.273 | 0.156 | 0.121 |

Fine tuning raises precision from 0.235 to 0.598 and recall from 0.003 to 0.474. Almost all of that recall is other_sign: 1,155 of 2,273 boxes. Speed limit recall is 2 of 122, one speed_30 and one speed_60. Stop is 9 of 33, against 8 of 33 for COCO. Yield is 9 of 49. COCO has no yield class and no speed limit classes, so those recalls are zero. The operating point precision can be raised without more training. At confidence 0.50, precision is 0.760 and recall is 0.365. The two correct speed reads fall below that cutoff.

The low speed recall follows from the training mix. About 91 percent of kept boxes are other_sign, many limits have only a handful of validation examples, and the subset is about one ninth of the official training list. mAP50 of 0.156 says the same thing: the model finds signs more often than the COCO baseline, and it does not yet read the number reliably.

## 5. Team Member Contributions

Aiden Xie:

Maitreya Das:

Sol Abrian:

## References

[1] J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel. The German Traffic Sign Recognition Benchmark: A multi-class classification competition. International Joint Conference on Neural Networks, 2011.

[2] Z. Zhu, D. Liang, S. Zhang, X. Huang, B. Li, and S. Hu. Traffic-Sign Detection and Classification in the Wild. IEEE Conference on Computer Vision and Pattern Recognition, 2016.

[3] C. Ertler, J. Mislej, T. Ollmann, L. Porzi, G. Neuhold, and Y. Kuang. The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale. European Conference on Computer Vision, 2020.

[4] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi. You Only Look Once: Unified, Real-Time Object Detection. IEEE Conference on Computer Vision and Pattern Recognition, 2016.

[5] G. Jocher, A. Chaurasia, and J. Qiu. Ultralytics YOLO. https://github.com/ultralytics/ultralytics, 2023.

[6] T. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick. Microsoft COCO: Common Objects in Context. European Conference on Computer Vision, 2014.
