"""Create classifier crops from detector predictions to match hybrid inference inputs."""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from predict_hybrid import expanded_union_crop


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="dataset_hybrid/manifest.json")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--out", default="dataset_hybrid/classify_predicted")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--crop-margin", type=float, default=0.35)
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        sys.exit(f"Manifest not found: {manifest_path}")
    output = Path(args.out).resolve()
    if output.exists():
        sys.exit(f"Output already exists; choose a new --out path: {output}")
    with manifest_path.open("r", encoding="utf-8") as stream:
        rows = json.load(stream)
    if not rows:
        sys.exit("Manifest contains no images.")

    import torch
    from ultralytics import YOLO
    if args.device != "cpu" and not torch.cuda.is_available():
        sys.exit("CUDA GPU unavailable; use --device cpu or install CUDA-enabled PyTorch.")
    detector = YOLO(args.detector)

    counts = {part: {"molt": 0, "normal": 0} for part in ("train", "val")}
    missed = {part: 0 for part in ("train", "val")}
    for part in counts:
        for label in counts[part]:
            (output / part / label).mkdir(parents=True)

    for row in rows:
        detection = detector.predict(
            source=row["source"], imgsz=args.imgsz, conf=args.conf,
            device=args.device, verbose=False,
        )[0]
        boxes = detection.boxes.xyxy.cpu().tolist() if detection.boxes is not None else []
        if not boxes:
            missed[row["split"]] += 1
            continue
        with Image.open(row["source"]) as source:
            crop = expanded_union_crop(source.convert("RGB"), boxes, args.crop_margin)
        name = Path(row["detector_image"]).name
        crop.save(output / row["split"] / row["label"] / name, quality=95)
        counts[row["split"]][row["label"]] += 1

    for part, labels in counts.items():
        if not all(labels.values()):
            sys.exit(f"Predicted crops missing a class in {part}: {labels}")
    summary = {"counts": counts, "images_without_detections": missed}
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Predicted crops: {output}")
    print("Crops by split/class:", counts)
    print("Images with no detections:", missed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
