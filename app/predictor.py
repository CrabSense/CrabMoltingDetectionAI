import hashlib
import hmac
import os
import re
import threading
from pathlib import Path
from typing import Any

from PIL import Image


class ModelNotReadyError(Exception):
    pass


class YoloMoltingClassifier:
    def __init__(self) -> None:
        self._model: Any | None = None
        self._lock = threading.Lock()
        self._model_path = Path(os.getenv("CRAB_MOLT_MODEL_PATH", "models/best.pt")).resolve()
        self._version = os.getenv("CRAB_MOLT_MODEL_VERSION", "unversioned")
        self._threshold = float(os.getenv("CRAB_MOLT_CONFIDENCE_THRESHOLD", "0.65"))
        if not 0 <= self._threshold <= 1:
            raise ValueError("CRAB_MOLT_CONFIDENCE_THRESHOLD must be between 0 and 1.")
        if not self._version.strip() or len(self._version) > 80:
            raise ValueError("CRAB_MOLT_MODEL_VERSION must contain 1 to 80 characters.")

    @property
    def ready(self) -> bool:
        expected = os.getenv("CRAB_MOLT_MODEL_SHA256", "")
        return (
            self._model_path.is_file()
            and self._model_path.suffix.lower() == ".pt"
            and re.fullmatch(r"[0-9a-fA-F]{64}", expected) is not None
        )

    def _verify_artifact(self) -> None:
        expected = os.getenv("CRAB_MOLT_MODEL_SHA256", "").lower()
        if not self._model_path.is_file() or self._model_path.suffix.lower() != ".pt":
            raise ModelNotReadyError("A trusted .pt model artifact is not installed.")
        if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ModelNotReadyError("CRAB_MOLT_MODEL_SHA256 must contain the trusted model SHA-256.")

        digest = hashlib.sha256()
        with self._model_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if not hmac.compare_digest(digest.hexdigest(), expected):
            raise ModelNotReadyError("Model artifact SHA-256 does not match the configured value.")

    def classify(self, image: Image.Image) -> dict[str, str | float]:
        with self._lock:
            if self._model is None:
                self._verify_artifact()
                from ultralytics import YOLO

                self._model = YOLO(str(self._model_path), task="classify")

            results = self._model.predict(source=image, imgsz=256, verbose=False)
            if not results or results[0].probs is None:
                raise ValueError("The configured model did not return classification probabilities.")

            result = results[0]
            class_id = int(result.probs.top1)
            predicted_label = str(result.names[class_id]).strip().lower()
            if predicted_label not in {"molt", "normal"}:
                raise ValueError("Model classes must be named 'molt' and 'normal'.")

            confidence = float(result.probs.top1conf)
            label = predicted_label if confidence >= self._threshold else "uncertain"
            return {
                "label": label,
                "predicted_label": predicted_label,
                "confidence": confidence,
                "model_version": self._version,
            }
