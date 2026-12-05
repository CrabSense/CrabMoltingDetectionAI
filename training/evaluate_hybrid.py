"""Evaluate classifier-only, detector-count, and fused predictions on held-out images."""
import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .predict_hybrid import predict_hybrid
else:
    from predict_hybrid import predict_hybrid


def image_counts(rows):
    counts = {
        split: {"molt": 0, "normal": 0}
        for split in ("train", "val")
    }
    for row in rows:
        split = row["split"]
        label = row["label"]
        if split not in counts or label not in counts[split]:
            raise ValueError(f"Unexpected split or label in manifest: {split!r}, {label!r}")
        counts[split][label] += 1
    return counts


def manifest_image_path(row, manifest_path):
    source = Path(row["source"])
    if source.is_file():
        return source

    detector_image = Path(row["detector_image"])
    if detector_image.is_file():
        return detector_image

    prepared_image = (
        manifest_path.parent
        / "detect"
        / "images"
        / row["split"]
        / detector_image.name
    )
    if prepared_image.is_file():
        return prepared_image
    raise FileNotFoundError(
        f"Image not found for manifest record; checked {source} and {prepared_image}"
    )


def classification_metrics(truths, predictions):
    if len(truths) != len(predictions) or not truths:
        raise ValueError("Truths and predictions must have the same non-zero length.")

    tp = tn = fp = fn = 0
    for actual, predicted in zip(truths, predictions):
        if actual not in ("molt", "normal"):
            raise ValueError(f"Unexpected true label: {actual!r}")
        if predicted == "no_object":
            # An abstention is an error: false negative for molt, false positive for normal.
            if actual == "molt":
                fn += 1
            else:
                fp += 1
        elif actual == "molt" and predicted == "molt":
            tp += 1
        elif actual == "normal" and predicted == "normal":
            tn += 1
        elif actual == "normal" and predicted == "molt":
            fp += 1
        elif actual == "molt" and predicted == "normal":
            fn += 1
        else:
            raise ValueError(f"Unexpected prediction: {predicted!r}")

    total = len(truths)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def report(title, truths, predictions):
    metrics = classification_metrics(truths, predictions)
    print(
        f"{title}: Accuracy={metrics['accuracy']:.2%}, "
        f"Precision={metrics['precision']:.2%}, "
        f"Recall={metrics['recall']:.2%}, F1={metrics['f1']:.2%}"
    )
    print(
        f"  TP={metrics['tp']} TN={metrics['tn']} "
        f"FP={metrics['fp']} FN={metrics['fn']}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="dataset_hybrid/manifest.json")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--crop-margin", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--weights", default="0,0.25,0.5,0.6,0.75,1",
                        help="comma-separated classifier weights to compare against the count prior")
    args = parser.parse_args(argv)
    try:
        weights = sorted(set(float(value) for value in args.weights.split(",")))
    except ValueError:
        sys.exit("--weights must be comma-separated numbers between 0 and 1.")
    if not weights or any(weight < 0 or weight > 1 for weight in weights):
        sys.exit("--weights must be comma-separated numbers between 0 and 1.")

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        sys.exit(f"Manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest_rows = json.load(stream)
    if not isinstance(manifest_rows, list):
        sys.exit("Manifest must contain a list of image records.")
    try:
        counts = image_counts(manifest_rows)
    except (KeyError, ValueError) as error:
        sys.exit(f"Invalid manifest: {error}")
    rows = [row for row in manifest_rows if row["split"] == "val"]
    if not rows:
        sys.exit("Manifest contains no validation images.")

    print("Image counts by label and split (manifest):")
    for split in ("train", "val"):
        split_counts = counts[split]
        print(
            f"  {split}: molt={split_counts['molt']}, "
            f"normal={split_counts['normal']}, total={sum(split_counts.values())}"
        )

    import torch
    from ultralytics import YOLO
    if args.device != "cpu" and not torch.cuda.is_available():
        sys.exit("CUDA GPU unavailable; use --device cpu or install CUDA-enabled PyTorch.")
    detector = YOLO(args.detector)
    classifier = YOLO(args.classifier)

    truths = []
    count_predictions = []
    classifier_predictions = []
    fused_predictions = {weight: [] for weight in weights}
    no_detection = 0
    for row in rows:
        actual = row["label"]
        try:
            image_path = manifest_image_path(row, manifest_path)
        except (KeyError, OSError) as error:
            sys.exit(f"Invalid manifest image reference: {error}")
        result = predict_hybrid(
            image_path, detector, classifier, args.device, args.conf,
            args.crop_margin, 1.0, args.threshold,
        )
        truths.append(actual)
        if result["object_count"] == 0:
            no_detection += 1
            count_predictions.append("no_object")
            classifier_predictions.append("no_object")
            for predictions in fused_predictions.values():
                predictions.append("no_object")
        else:
            count = result["object_count"]
            classifier_probability = result["classifier_molt_probability"]
            count_probability = 0.25 if count == 1 else 0.75
            count_predictions.append("normal" if count == 1 else "molt")
            classifier_predictions.append("molt" if classifier_probability >= args.threshold else "normal")
            for weight, predictions in fused_predictions.items():
                probability = weight * classifier_probability + (1.0 - weight) * count_probability
                predictions.append("molt" if probability >= args.threshold else "normal")

    print(
        f"End-to-end validation: {len(rows)} images; "
        f"detector returned no boxes for {no_detection}."
    )
    print("No-detection predictions count as errors in the reported metrics.")
    report("Count only", truths, count_predictions)
    report("Crop classifier only", truths, classifier_predictions)
    for weight, predictions in fused_predictions.items():
        report(f"Fused (classifier weight={weight:g})", truths, predictions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
