from signs.labels import CLASS_TO_ID, CLASSES, map_label, ordered_names, resolve_predicted_name


def test_speed_stop_and_yield_labels():
    assert map_label("regulatory--maximum-speed-limit-50--g1") == "speed_50"
    assert map_label("complementary--maximum-speed-limit-30--g2") == "speed_30"
    assert map_label("regulatory--speed-limit-65--g1") == "speed_65"
    assert map_label("regulatory--end-of-maximum-speed-limit-50--g1") == "end_of_speed_limit"
    assert map_label("regulatory--end-of-speed-limit-zone--g1") == "end_of_speed_limit"
    assert map_label("regulatory--minimum-speed-40--g1") == "minimum_speed"
    assert map_label("regulatory--stop--g1") == "stop"
    assert map_label("warning--stop-ahead--g1") == "other_sign"
    assert map_label("regulatory--yield--g1") == "yield"
    assert map_label("regulatory--give-way--g1") == "yield"
    assert map_label("warning--pedestrians-crossing--g4") == "other_sign"
    assert map_label("other-sign") == "other_sign"
    assert map_label("   ") is None


def test_canonical_ids_stay_put_when_a_rare_speed_appears():
    assert CLASS_TO_ID["speed_5"] == 0
    assert CLASS_TO_ID["speed_50"] == 9
    assert CLASS_TO_ID["stop"] == 28
    assert len(CLASSES) == 31
    names = ordered_names(["speed_8", "speed_3"])
    assert names[: len(CLASSES)] == list(CLASSES)
    assert names[len(CLASSES) :] == ["speed_3", "speed_8"]


def test_coco_stop_sign_maps_onto_stop_and_other_coco_classes_do_not():
    assert resolve_predicted_name("stop sign", CLASS_TO_ID) == CLASS_TO_ID["stop"]
    assert resolve_predicted_name("speed_50", CLASS_TO_ID) == CLASS_TO_ID["speed_50"]
    assert resolve_predicted_name("car", CLASS_TO_ID) is None
    assert resolve_predicted_name("traffic light", CLASS_TO_ID) is None
