import hashlib
import hmac
import os
import re
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from app.rail_frame import ambiguous_scene, distinct_boxes, preserve_pair


class ModelNotReadyError(Exception):
    pass


class YoloHybridPredictor:
    def __init__(self) -> None:
        self._detector_path = Path(
            os.getenv("CRAB_MOLT_DETECTOR_PATH", "models/detector_best.pt")
        ).resolve()
        self._classifier_path = Path(
            os.getenv("CRAB_MOLT_CLASSIFIER_PATH", "models/classifier_best.pt")
        ).resolve()
        self._version = os.getenv("CRAB_MOLT_MODEL_VERSION", "unversioned")
        self._confidence_threshold = float(
            os.getenv("CRAB_MOLT_CONFIDENCE_THRESHOLD", "0.65")
        )
        self._detection_threshold = float(
            os.getenv("CRAB_MOLT_DETECTION_THRESHOLD", "0.35")
        )
        self._classifier_weight = float(
            os.getenv("CRAB_MOLT_CLASSIFIER_WEIGHT", "0.6")
        )
        self._crop_margin = float(os.getenv("CRAB_MOLT_CROP_MARGIN", "0.35"))
        self._rail_mode = os.getenv("CRAB_MOLT_RAIL_MODE", "0").strip().lower() in {"1", "true"}
        self._device = os.getenv("CRAB_MOLT_DEVICE", "cpu")
        thresholds = (
            self._confidence_threshold,
            self._detection_threshold,
            self._classifier_weight,
        )
        if any(not 0 <= value <= 1 for value in thresholds):
            raise ValueError("Confidence, detection, and classifier weights must be between 0 and 1.")
        if not 0 <= self._crop_margin <= 2:
            raise ValueError("CRAB_MOLT_CROP_MARGIN must be between 0 and 2.")
        if not self._version.strip() or len(self._version) > 80:
            raise ValueError("CRAB_MOLT_MODEL_VERSION must contain 1 to 80 characters.")

        self._detector: Any | None = None
        self._classifier: Any | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _matches_sha256(path: Path, expected: str) -> bool:
        if not path.is_file() or path.suffix.lower() != ".pt":
            return False
        if re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return hmac.compare_digest(digest.hexdigest(), expected.lower())

    @property
    def ready(self) -> bool:
        return (
            self._matches_sha256(
                self._detector_path, os.getenv("CRAB_MOLT_DETECTOR_SHA256", "")
            )
            and self._matches_sha256(
                self._classifier_path, os.getenv("CRAB_MOLT_CLASSIFIER_SHA256", "")
            )
        )

    def _verify_artifacts(self) -> None:
        detector_hash = os.getenv("CRAB_MOLT_DETECTOR_SHA256", "")
        classifier_hash = os.getenv("CRAB_MOLT_CLASSIFIER_SHA256", "")
        if not self._matches_sha256(self._detector_path, detector_hash):
            raise ModelNotReadyError(
                "Detector weights are missing or their SHA-256 does not match."
            )
        if not self._matches_sha256(self._classifier_path, classifier_hash):
            raise ModelNotReadyError(
                "Classifier weights are missing or their SHA-256 does not match."
            )

    def _load_models(self) -> None:
        if self._detector is not None and self._classifier is not None:
            return
        self._verify_artifacts()
        from ultralytics import YOLO

        detector = YOLO(str(self._detector_path), task="detect")
        classifier = YOLO(str(self._classifier_path), task="classify")
        detector_names = detector.names
        if "object" not in {str(name).strip().lower() for name in detector_names.values()}:
            raise ValueError("Detector must contain the 'object' class.")
        classifier_names = {
            str(name).strip().lower(): int(index)
            for index, name in classifier.names.items()
        }
        if not {"molt", "normal"}.issubset(classifier_names):
            raise ValueError("Classifier must contain the 'molt' and 'normal' classes.")
        self._detector = detector
        self._classifier = classifier

    def _molt_probability(self, crop: Image.Image) -> float:
        result = self._classifier.predict(
            source=crop, imgsz=256, device=self._device, verbose=False,
        )[0]
        if result.probs is None:
            raise ValueError("Classifier did not return class probabilities.")
        index = next(int(i) for i, name in result.names.items() if str(name).strip().lower() == "molt")
        return float(result.probs.data[index])

    def predict(self, image: Image.Image) -> dict[str, Any]:
        with self._lock:
            self._load_models()
            detection = self._detector.predict(
                source=image,
                imgsz=640,
                conf=self._detection_threshold,
                max_det=100,
                device=self._device,
                verbose=False,
            )[0]
            boxes = []
            if detection.boxes is not None:
                for box in detection.boxes:
                    boxes.append({
                        "class_name": "object",
                        "confidence": float(box.conf[0]),
                        "xyxy": [float(value) for value in box.xyxy[0].tolist()],
                    })

            if self._rail_mode:
                boxes = distinct_boxes(boxes)
            if not boxes:
                return {
                    "label": "uncertain",
                    "predicted_label": "normal",
                    "confidence": 0.0,
                    "model_version": self._version,
                    "object_count": 0,
                    "classifier_molt_probability": None,
                    "fused_molt_probability": None,
                    "detections": [],
                }

            crop = self._expanded_crop(image.convert("RGB"), boxes)
            molt_probability = self._molt_probability(crop)
            if self._rail_mode and len(boxes) == 1:
                # There is no second independent region to support the count prior.
                mirror = self._molt_probability(crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
                molt_probability = (molt_probability + mirror) / 2
            count_probability = 0.25 if len(boxes) == 1 else 0.75
            fused_probability = (
                self._classifier_weight * molt_probability
                + (1 - self._classifier_weight) * count_probability
            )
            predicted_label = "molt" if fused_probability >= 0.5 else "normal"
            confidence = max(fused_probability, 1 - fused_probability)
            label = (
                predicted_label
                if confidence >= self._confidence_threshold
                else "uncertain"
            )
            if self._rail_mode and label == "molt" and ambiguous_scene(boxes, image.size):
                label = "uncertain"
            return {
                "label": label,
                "predicted_label": predicted_label,
                "confidence": confidence,
                "model_version": self._version,
                "object_count": len(boxes),
                "classifier_molt_probability": molt_probability,
                "fused_molt_probability": fused_probability,
                "detections": boxes,
            }

    def _expanded_crop(self, image: Image.Image, boxes: list[dict[str, Any]]) -> Image.Image:
        width, height = image.size
        left = min(box["xyxy"][0] for box in boxes)
        top = min(box["xyxy"][1] for box in boxes)
        right = max(box["xyxy"][2] for box in boxes)
        bottom = max(box["xyxy"][3] for box in boxes)
        pad_x = (right - left) * self._crop_margin
        pad_y = (bottom - top) * self._crop_margin
        coordinates = (
            max(0, int(left - pad_x)),
            max(0, int(top - pad_y)),
            min(width, int(right + pad_x + 0.5)),
            min(height, int(bottom + pad_y + 0.5)),
        )
        if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
            raise ValueError("Detector returned an invalid object crop.")
        crop = image.crop(coordinates)
        if self._rail_mode and len(boxes) == 2:
            return preserve_pair(crop, boxes, coordinates[:2])
        return crop
