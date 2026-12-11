import numpy as np
import pytest

from metrics import detection_report, image_auroc, pixel_auroc, threshold_from_good


def test_image_auroc_toy():
    assert image_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert image_auroc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert image_auroc(np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.3, 0.4])) == 0.75


def test_pixel_auroc_toy_and_subsampling():
    masks = np.zeros((2, 8, 8), bool)
    masks[1, 2:4, 2:4] = True
    maps = np.random.default_rng(0).random((2, 8, 8)) * 0.5
    maps[masks] += 1.0
    assert pixel_auroc(masks, maps) == 1.0
    assert pixel_auroc(masks, maps, max_pixels=100) == 1.0


def test_threshold_uses_only_good_validation_scores():
    val_good = np.arange(101, dtype=float)
    assert threshold_from_good(val_good, 0.99) == pytest.approx(99.0)
    with pytest.raises(ValueError):
        threshold_from_good(np.array([]), 0.99)


def test_threshold_is_independent_of_test_labels():
    rng = np.random.default_rng(1)
    val_good = rng.normal(0, 1, 200)
    test_scores = np.concatenate([rng.normal(0, 1, 50), rng.normal(3, 1, 50)])
    labels_a = np.r_[np.zeros(50), np.ones(50)]
    labels_b = rng.permutation(labels_a)
    thr = threshold_from_good(val_good, 0.99)
    ra, rb = detection_report(labels_a, test_scores, thr), detection_report(labels_b, test_scores, thr)
    assert ra["threshold"] == rb["threshold"] == thr
    assert ra["tp"] + ra["fp"] == rb["tp"] + rb["fp"]  # mêmes images signalées


def test_detection_report_counts():
    r = detection_report(np.array([0, 0, 1, 1, 1]), np.array([0.1, 0.9, 0.8, 0.7, 0.2]), 0.5)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 1)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)
    assert r["false_alarm_rate"] == pytest.approx(0.5)
