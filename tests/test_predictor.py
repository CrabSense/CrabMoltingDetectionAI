import hashlib
from pathlib import Path
from threading import Lock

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
