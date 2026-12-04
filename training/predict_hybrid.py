"""Run OBJECT detection, expanded-crop classification, and a simple late fusion."""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def expanded_union_crop(image, boxes, margin):
    width, height = image.size
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    bottom = max(box[3] for box in boxes)
    pad_x = (right - left) * margin
    pad_y = (bottom - top) * margin
    return image.crop((
        max(0, int(left - pad_x)),
        max(0, int(top - pad_y)),
        min(width, int(right + pad_x + 0.5)),
        min(height, int(bottom + pad_y + 0.5)),
    ))


def predict_hybrid(image_path, detector, classifier, device="0", conf=0.35,
                   crop_margin=0.35, classifier_weight=0.6, threshold=0.5):
    detection = detector.predict(
        source=str(image_path), imgsz=640, conf=conf, device=device, verbose=False
    )[0]
    boxes = []
    if detection.boxes is not None:
        boxes = detection.boxes.xyxy.cpu().tolist()
    count = len(boxes)
    if not count:
        return {
            "label": "NO_OBJECT",
            "object_count": 0,
            "classifier_molt_probability": None,
            "fused_molt_probability": None,
            "boxes": [],
        }

    with Image.open(image_path) as source:
        crop = expanded_union_crop(source.convert("RGB"), boxes, crop_margin)
    prediction = classifier.predict(
        source=crop, imgsz=256, device=device, verbose=False
    )[0]
    if prediction.probs is None:
        raise RuntimeError("Classification model did not return class probabilities.")
    names = prediction.names
    molt_index = next((int(index) for index, name in names.items() if name == "molt"), None)
    if molt_index is None:
        raise RuntimeError(f"Classifier must have a 'molt' class; found {names}.")
    molt_probability = float(prediction.probs.data[molt_index])

    count_probability = 0.25 if count == 1 else 0.75
    fused_probability = (
        classifier_weight * molt_probability
        + (1.0 - classifier_weight) * count_probability
    )
    label = "MOLTED" if fused_probability >= threshold else "NOT_MOLTED"
    return {
        "label": label,
        "object_count": count,
        "classifier_molt_probability": molt_probability,
        "fused_molt_probability": fused_probability,
        "boxes": boxes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--detector", required=True, help="trained OBJECT detection checkpoint")
    parser.add_argument("--classifier", required=True, help="trained molt/normal classifier checkpoint")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--crop-margin", type=float, default=0.35)
    parser.add_argument("--classifier-weight", type=float, default=0.6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save-image", help="optional path for an image with detected boxes")
    args = parser.parse_args(argv)
    if not 0 <= args.classifier_weight <= 1:
        parser.error("--classifier-weight must be between 0 and 1.")

    image_path = Path(args.image)
    if not image_path.is_file():
        sys.exit(f"Image not found: {image_path}")
    if not Path(args.detector).is_file() or not Path(args.classifier).is_file():
        sys.exit("Both detector and classifier checkpoints must exist.")

    import torch
    from ultralytics import YOLO
    if args.device != "cpu" and not torch.cuda.is_available():
        sys.exit("CUDA GPU unavailable; use --device cpu or install CUDA-enabled PyTorch.")

    detector = YOLO(args.detector)
    classifier = YOLO(args.classifier)
    result = predict_hybrid(
        image_path, detector, classifier, args.device, args.conf,
        args.crop_margin, args.classifier_weight, args.threshold,
    )
    print("Detected objects:", result["object_count"])
    if result["label"] == "NO_OBJECT":
        print("No object detected; classifier was not run.")
    else:
        print(f"Classifier MOLTED probability: {result['classifier_molt_probability']:.1%}")
        print(f"Fused MOLTED probability: {result['fused_molt_probability']:.1%}")
        print("Result:", result["label"])

    if args.save_image:
        with Image.open(image_path) as source:
            output = source.convert("RGB")
        draw = ImageDraw.Draw(output)
        for index, coords in enumerate(result["boxes"], 1):
            draw.rectangle(coords, outline=(0, 255, 120), width=3)
            draw.text((coords[0] + 3, coords[1] + 3), f"OBJECT {index}", fill=(0, 255, 120))
        output.save(args.save_image)
        print("Annotated image:", Path(args.save_image).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
