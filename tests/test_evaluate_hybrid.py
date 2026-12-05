import pytest

from training.evaluate_hybrid import classification_metrics, image_counts


def test_image_counts_reports_both_labels_in_each_split():
    rows = [
        {"split": "train", "label": "molt"},
        {"split": "train", "label": "normal"},
        {"split": "train", "label": "normal"},
        {"split": "val", "label": "molt"},
        {"split": "val", "label": "normal"},
    ]

    assert image_counts(rows) == {
        "train": {"molt": 1, "normal": 2},
        "val": {"molt": 1, "normal": 1},
    }


def test_classification_metrics_include_detector_misses_as_errors():
    metrics = classification_metrics(
        ["molt", "molt", "normal", "normal"],
        ["molt", "no_object", "normal", "no_object"],
    )

    assert metrics["tp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5


def test_classification_metrics_reject_empty_or_mismatched_inputs():
    with pytest.raises(ValueError):
        classification_metrics([], [])
    with pytest.raises(ValueError):
        classification_metrics(["molt"], [])
