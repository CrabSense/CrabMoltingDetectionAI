import io

from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.predictor import ModelNotReadyError


client = TestClient(main.app)
API_KEY = "test-key-that-is-at-least-thirty-two-characters"


def image_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (64, 64), color="white").save(output, format="JPEG")
    return output.getvalue()


def test_detection_returns_classification_and_protected_annotation(monkeypatch, tmp_path):
    monkeypatch.setenv("CRAB_MOLT_API_KEY", API_KEY)
    monkeypatch.setattr(main, "ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(
        main.predictor,
        "predict",
        lambda image: {
            "label": "molt",
            "predicted_label": "molt",
            "confidence": 0.93,
            "model_version": "test-v1",
            "object_count": 2,
            "classifier_molt_probability": 0.98,
            "fused_molt_probability": 0.87,
            "detections": [
                {"class_name": "object", "confidence": 0.9, "xyxy": [4, 5, 40, 50]},
                {"class_name": "object", "confidence": 0.8, "xyxy": [42, 5, 60, 30]},
            ],
        },
    )

    response = client.post(
        "/api/v1/detections",
        headers={"X-API-Key": API_KEY},
        files={"image": ("crab.jpg", image_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["label"] == "molt"
    assert payload["predictedLabel"] == "molt"
    assert payload["confidence"] == 0.93
    assert payload["modelVersion"] == "test-v1"
    assert payload["objectCount"] == 2
    assert payload["classifierMoltProbability"] == 0.98
    assert payload["fusedMoltProbability"] == 0.87
    assert len(payload["detections"]) == 2
    assert payload["detections"][0]["className"] == "object"

    annotation = client.get(
        payload["annotatedImageUrl"],
        headers={"X-API-Key": API_KEY},
    )
    assert annotation.status_code == 200
    assert annotation.headers["content-type"] == "image/jpeg"


def test_annotation_requires_service_credential(monkeypatch, tmp_path):
    monkeypatch.setenv("CRAB_MOLT_API_KEY", API_KEY)
    monkeypatch.setattr(main, "ARTIFACT_DIR", tmp_path)
    artifact_id = "00000000-0000-0000-0000-000000000001"

    response = client.get(f"/api/v1/annotations/{artifact_id}")

    assert response.status_code == 401


def test_detection_rejects_missing_api_key(monkeypatch):
    monkeypatch.setenv("CRAB_MOLT_API_KEY", API_KEY)

    response = client.post(
        "/api/v1/detections",
        files={"image": ("crab.jpg", image_bytes(), "image/jpeg")},
    )

    assert response.status_code == 401


def test_detection_returns_unavailable_without_model(monkeypatch):
    monkeypatch.setenv("CRAB_MOLT_API_KEY", API_KEY)

    def missing_model(image):
        raise ModelNotReadyError("Crab molting model weights are not installed.")

    monkeypatch.setattr(main.predictor, "predict", missing_model)
    response = client.post(
        "/api/v1/detections",
        headers={"X-API-Key": API_KEY},
        files={"image": ("crab.jpg", image_bytes(), "image/jpeg")},
    )

    assert response.status_code == 503


def test_detection_rejects_unsupported_media_type(monkeypatch):
    monkeypatch.setenv("CRAB_MOLT_API_KEY", API_KEY)

    response = client.post(
        "/api/v1/detections",
        headers={"X-API-Key": API_KEY},
        files={"image": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 415
