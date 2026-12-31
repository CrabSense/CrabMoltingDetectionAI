import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.predictor import ModelNotReadyError

client = TestClient(main.app)
path = "/api/v1/preview/compare"
headers = {"X-API-Key": "test-secret-only-for-the-preview-pair-tests"}


def jpeg(color, side=64):
    output = io.BytesIO()
    Image.new("RGB", (side, side), color=color).save(output, format="JPEG")
    return base64.b64encode(output.getvalue()).decode("ascii")


@pytest.fixture
def pair(monkeypatch, tmp_path):
    monkeypatch.setenv(main.API_KEY_ENV, headers["X-API-Key"])
    monkeypatch.setattr(main, "ARTIFACT_DIR", tmp_path)
    return {"previous": jpeg("black"), "current": jpeg("white")}


@pytest.mark.parametrize("old,new,counts,expected", [
    ("normal", "molt", (1, 2), "newMolt"),
    ("molt", "molt", (2, 2), "stillMolt"),
    ("normal", "normal", (1, 2), "normal"),
    ("uncertain", "molt", (1, 2), "review"),
    ("molt", "normal", (2, 1), "review"),
    ("normal", "uncertain", (1, 1), "review"),
    ("normal", "molt", (0, 2), "review"),
])
def test_compares_both_without_annotations(monkeypatch, tmp_path, pair, old, new, counts, expected):
    seen = []

    def predict(image):
        i = len(seen)
        seen.append(image.getpixel((0, 0))[0])
        return {"label": [old, new][i], "confidence": 0.86, "model_version": "test-v1",
                "object_count": counts[i]}

    monkeypatch.setattr(main.predictor, "predict", predict)
    response = client.post(path, headers=headers, json=pair)
    assert response.status_code == 200
    assert seen == [0, 255]
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["decision"] == expected
    assert body["previous"]["label"] == old
    assert body["current"]["label"] == new
    assert body["modelVersion"] == "test-v1"
    assert not list(tmp_path.iterdir())
    assert "annotatedImageUrl" not in body


def test_refuses_missing_key_invalid_frames_and_missing_model(monkeypatch, pair):
    assert client.post(path, json=pair).status_code == 401
    for bad in ["!!!!!!!!", base64.b64encode(b"not jpeg data").decode(), jpeg("white", 40)]:
        result = client.post(path, headers=headers, json={**pair, "current": bad})
        assert result.status_code in (400, 415)

    def missing(image):
        raise ModelNotReadyError("Test model not installed")

    monkeypatch.setattr(main.predictor, "predict", missing)
    assert client.post(path, headers=headers, json=pair).status_code == 503
    assert client.get("/health/ready").json()["previewComparison"] is True
