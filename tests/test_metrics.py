from signs.metrics import Det, match_image, score_dataset


def box(class_id, x1, y1, x2, y2, conf=1.0):
    return Det(class_id=class_id, box=(x1, y1, x2, y2), conf=conf)


def test_match_requires_the_same_class():
    ground_truth = [box(9, 0.0, 0.0, 0.2, 0.2)]
    wrong_class = [box(10, 0.0, 0.0, 0.2, 0.2, conf=0.99)]
    tp, fp, fn, _ = match_image(ground_truth, wrong_class, 0.5)
    assert (tp, fp, fn) == (0, 1, 1)


def test_higher_confidence_prediction_keeps_the_ground_truth_box():
    ground_truth = [box(9, 0.0, 0.0, 0.4, 0.4)]
    predictions = [
        box(9, 0.0, 0.0, 0.4, 0.4, conf=0.2),
        box(9, 0.0, 0.0, 0.4, 0.4, conf=0.9),
    ]
    tp, fp, fn, _ = match_image(ground_truth, predictions, 0.5)
    assert (tp, fp, fn) == (1, 1, 0)


def test_low_overlap_is_a_miss():
    ground_truth = [box(28, 0.0, 0.0, 0.2, 0.2)]
    predictions = [box(28, 0.8, 0.8, 1.0, 1.0, conf=0.8)]
    tp, fp, fn, _ = match_image(ground_truth, predictions, 0.5)
    assert (tp, fp, fn) == (0, 1, 1)


def test_region_and_speed_recall():
    names = ["speed_50", "stop", "other_sign"]
    images = [
        (
            "germany",
            [box(0, 0, 0, 1, 1), box(1, 0, 0, 1, 1)],
            [box(0, 0, 0, 1, 1, 0.9)],
        ),
        (
            "japan",
            [box(0, 0, 0, 1, 1)],
            [],
        ),
        (
            "",
            [box(1, 0, 0, 1, 1)],
            [box(1, 0, 0, 1, 1, 0.7)],
        ),
    ]
    report = score_dataset(images, names, iou_thresh=0.5, speed_ids={0}, stop_id=1)
    assert report.tp == 2
    assert report.fn == 2
    assert report.speed_recall() == 0.5
    # One stop is matched and the stop in germany is missed, so recall is one half.
    assert report.stop_recall() == 0.5
    assert [row.region for row in report.per_region] == ["germany", "japan"]
    germany = report.per_region[0]
    assert germany.images == 1
    assert germany.speed_recall == 1.0
    assert germany.stop_recall == 0.0
    assert report.per_region[1].speed_recall == 0.0
