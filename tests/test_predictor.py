import hashlib
from pathlib import Path
from threading import Lock

import pytest
from PIL import Image

from app.predictor import YoloHybridPredictor


class Tensor:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, index):
        return Tensor(self.value[index])

    def tolist(self):
        return self.value

    def __float__(self):
        return float(self.value)


class Box:
    def __init__(self, confidence, coordinates):
        self.conf = Tensor([confidence])
        self.xyxy = Tensor([coordinates])


class DetectionResult:
    def __init__(self, boxes):
        self.boxes = boxes


class ClassificationResult:
    names = {0: "molt", 1: "normal"}

    def __init__(self, probabilities):
        self.probs = type("Probabilities", (), {"data": Tensor(probabilities)})()


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [DetectionResult(self.boxes)]


class FakeClassifier:
    names = {0: "molt", 1: "normal"}

    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [ClassificationResult(self.probabilities)]


def predictor_with_models(boxes, probabilities):
    predictor = YoloHybridPredictor()
    predictor._detector = FakeDetector(boxes)
    predictor._classifier = FakeClassifier(probabilities)
    predictor._lock = Lock()
    return predictor


def test_hybrid_predicts_two_objects_and_fuses_classifier_probability(monkeypatch):
    monkeypatch.setenv("CRAB_MOLT_MODEL_VERSION", "hybrid-test")
    predictor = predictor_with_models(
        [
            Box(0.9, [10, 10, 40, 40]),
            Box(0.8, [50, 20, 80, 60]),
        ],
        [0.98, 0.02],
    )

    result = predictor.predict(Image.new("RGB", (100, 100)))

    assert result["label"] == "molt"
    assert result["predicted_label"] == "molt"
    assert result["object_count"] == 2
    assert result["classifier_molt_probability"] == 0.98
    assert result["fused_molt_probability"] == 0.888
    assert result["model_version"] == "hybrid-test"
    assert predictor._classifier.calls[0]["source"].size == (100, 78)


def test_no_detection_returns_uncertain_without_running_classifier():
    predictor = predictor_with_models([], [0.98, 0.02])

    result = predictor.predict(Image.new("RGB", (100, 100)))

    assert result["label"] == "uncertain"
    assert result["object_count"] == 0
    assert result["classifier_molt_probability"] is None
    assert result["detections"] == []
    assert predictor._classifier.calls == []


def test_rail_counts_nested_boxes_once_and_checks_mirror(monkeypatch):
    monkeypatch.setenv("CRAB_MOLT_RAIL_MODE", "1")
    predictor = predictor_with_models(
        [Box(0.6, [30, 30, 55, 60]), Box(0.9, [20, 20, 80, 80])], [0.8, 0.2]
    )
    image = Image.new("RGB", (100, 100))
    image.putpixel((25, 40), (255, 0, 0))
    result = predictor.predict(image)
    assert result["object_count"] == 1
    assert result["detections"][0]["confidence"] == 0.9
    assert result["label"] == "uncertain"
    assert result["fused_molt_probability"] == pytest.approx(0.58)
    original, mirrored = [call["source"] for call in predictor._classifier.calls]
    assert mirrored.tobytes() == original.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()


def test_rail_single_region_disagreement_goes_to_review(monkeypatch):
    monkeypatch.setenv("CRAB_MOLT_RAIL_MODE", "true")
    predictor = predictor_with_models([Box(0.8, [10, 10, 80, 70])], [])
    predictions = iter([[0.1, 0.9], [0.9, 0.1]])
    predictor._classifier.predict = lambda **_: [ClassificationResult(next(predictions))]
    result = predictor.predict(Image.new("RGB", (100, 100)))
    assert result["classifier_molt_probability"] == pytest.approx(0.5)
    assert result["label"] == "uncertain"


def test_rail_keeps_distant_crab_and_shell_in_square_crop(monkeypatch):
    monkeypatch.setenv("CRAB_MOLT_RAIL_MODE", "1")
    image = Image.new("RGB", (320, 100))
    image.putpixel((45, 50), (255, 0, 0))
    image.putpixel((265, 50), (0, 255, 0))
    predictor = predictor_with_models(
        [Box(0.8, [30, 30, 60, 70]), Box(0.75, [250, 30, 280, 70])], [0.98, 0.02]
    )
    result = predictor.predict(image)
    assert result["label"] == "molt"
    assert result["object_count"] == 2
    crop = predictor._classifier.calls[0]["source"]
    assert crop.size == (320, 320)
    assert crop.getpixel((45, 160)) == (255, 0, 0)
    assert crop.getpixel((265, 160)) == (0, 255, 0)


@pytest.mark.parametrize("boxes,expected", [
    ([Box(0.5, [0, 5, 20, 70]), Box(0.55, [55, 2, 99, 50])], "uncertain"),
    ([Box(0.8, [0, 5, 20, 70]), Box(0.55, [55, 2, 99, 50])], "molt"),
    ([Box(0.5, [0, 5, 20, 70]), Box(0.55, [55, 10, 90, 50])], "molt"),
    ([Box(0.7, [0, 5, 20, 70]), Box(0.6, [40, 30, 60, 60]), Box(0.55, [70, 5, 99, 50])], "uncertain"),
])
def test_rail_reviews_ambiguous_molt_without_changing_raw_score(monkeypatch, boxes, expected):
    monkeypatch.setenv("CRAB_MOLT_RAIL_MODE", "1")
    result = predictor_with_models(boxes, [0.99, 0.01]).predict(Image.new("RGB", (100, 100)))
    assert result["label"] == expected
    assert result["predicted_label"] == "molt"
    assert result["confidence"] > 0.85


def test_rail_guard_is_opt_in(monkeypatch):
    monkeypatch.delenv("CRAB_MOLT_RAIL_MODE", raising=False)
    predictor = predictor_with_models(
        [Box(0.5, [0, 5, 20, 70]), Box(0.55, [55, 2, 99, 50])], [0.99, 0.01]
    )
    assert predictor.predict(Image.new("RGB", (100, 100)))["label"] == "molt"


def test_ready_requires_both_matching_model_hashes(monkeypatch, tmp_path):
    detector_path = tmp_path / "detector.pt"
    classifier_path = tmp_path / "classifier.pt"
    detector_path.write_bytes(b"detector")
    classifier_path.write_bytes(b"classifier")
    monkeypatch.setenv("CRAB_MOLT_DETECTOR_SHA256", hashlib.sha256(b"detector").hexdigest())
    monkeypatch.setenv("CRAB_MOLT_CLASSIFIER_SHA256", hashlib.sha256(b"classifier").hexdigest())
    predictor = YoloHybridPredictor()
    predictor._detector_path = Path(detector_path)
    predictor._classifier_path = Path(classifier_path)

    assert predictor.ready

    detector_path.write_bytes(b"changed")
    assert not predictor.ready
