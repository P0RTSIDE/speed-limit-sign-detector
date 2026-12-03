# Narration, about 4 minutes

Read this over the slides. It is about 560 words, which is close to four minutes at a steady pace.

The slides are in slides.pptx. Advance when the paragraph moves to the next slide.

Slide 1.

This is our project on speed limit and traffic sign detection. We are Aiden Xie, Maitreya Das, and Sol Abrian.

Slide 2.

Cars usually take the speed limit from a map. That fails when the limit changes or a road closes, because the map is old. A camera on the car can read the same sign the driver sees, and then warn the driver or slow the car down.

The hard part is the photo. The sign can be small, far away, or partly hidden by a truck or a tree. Countries also draw the signs differently. So the model has to find the sign and read the number on it.

Slide 3.

We train on the fully annotated Mapillary Traffic Sign Dataset. It has about 52,000 street photos from many countries, with a box and a class for each sign. Mapillary already split the data: about 36,600 training images, 5,300 validation images, and 10,500 test images. We did not make our own split.

The run we report uses 4,000 of those training images and 800 validation images. Each speed limit is its own class, so 30 and 50 are different answers. Stop and yield stay separate. Everything else is one class called other sign.

Slide 4.

The detector is YOLOv8 nano. It looks at the photo once and returns a box and a class. We start from the copy that was already trained on COCO. COCO knows what a stop sign looks like. It has never seen a speed limit, so on its own it cannot read one.

Our code converts the Mapillary labels into the format YOLOv8 expects. We drop boxes that are dummy, ambiguous, or out of the frame, and we keep signs that are partly blocked. We then fine tune for 50 epochs, at image size 640 and batch 8, on a CPU. That took about 12 hours. The loss is the normal YOLOv8 loss: one term for how well the box fits, and one term for whether the class is right. We did not invent a new loss. The network is the Ultralytics YOLOv8 code. We wrote the conversion and the scoring.

Slide 5.

On the 800 validation images, at a confidence of 0.25, the COCO model with no fine tuning has precision 0.235 and recall 0.003. It does catch some stop signs. Its stop recall is 0.242. After fine tuning, precision is 0.598, recall is 0.474, and mAP50 is 0.156. Speed limit recall is only 0.016. Stop recall is 0.273.

Slide 6.

Those headline numbers are mostly the other sign class. The model got 1,155 of 2,273 other signs. For speed limits it got 2 out of 122: one 30 and one 60. Stop signs went from 8 of 33 to 9 of 33, so fine tuning barely changed stop. If we only keep boxes with confidence above 0.50, precision rises to 0.760 and recall falls to 0.365. The two correct speed reads disappear, because they were not confident.

Slide 7.

So fine tuning does teach the model to find signs, and it does beat the untouched COCO model. It does not yet read the speed limit reliably. About 91 percent of the training boxes were other signs, and we used about one ninth of the official training list. The larger YOLOv8s model is the comparison we still owe. It is training on the same images, and it is not in these numbers yet.
