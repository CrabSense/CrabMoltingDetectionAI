"""Evaluate classifier-only, detector-count, and fused predictions on held-out images."""
import argparse
import json
import sys
from pathlib import Path

from predict_hybrid import predict_hybrid


def report(title, truths, predictions):
    tp = sum(actual == "molt" and predicted == "molt" for actual, predicted in zip(truths, predictions))
    tn = sum(actual == "normal" and predicted == "normal" for actual, predicted in zip(truths, predictions))
    fp = sum(actual == "normal" and predicted == "molt" for actual, predicted in zip(truths, predictions))
    fn = sum(actual == "molt" and predicted == "normal" for actual, predicted in zip(truths, predictions))
    total = len(truths)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    print(f"{title}: accuracy={(tp + tn) / total:.1%} ({tp + tn}/{total}), "
          f"precision={precision:.1%}, recall={recall:.1%}")
    print(f"  TP={tp} TN={tn} FP={fp} FN={fn}")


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
        rows = [row for row in json.load(stream) if row["split"] == "val"]
    if not rows:
        sys.exit("Manifest contains no validation images.")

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
        result = predict_hybrid(
            row["source"], detector, classifier, args.device, args.conf,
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

    print(f"End-to-end validation: {len(rows)} images; detector returned no boxes for {no_detection}.")
    report("Count only", truths, count_predictions)
    report("Crop classifier only", truths, classifier_predictions)
    for weight, predictions in fused_predictions.items():
        report(f"Fused (classifier weight={weight:g})", truths, predictions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
