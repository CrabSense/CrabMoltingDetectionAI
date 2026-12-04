"""Train and validate the one-class OBJECT detector for CrabSense."""
import argparse
import hashlib
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="dataset_hybrid/detect/data.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4, help="conservative default for a 4 GB GPU")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="hybrid_detect")
    args = parser.parse_args(argv)

    if not Path(args.data).is_file():
        sys.exit(f"Dataset YAML not found: {args.data}")
    import torch
    from ultralytics import YOLO
    if args.device != "cpu" and not torch.cuda.is_available():
        sys.exit("CUDA GPU unavailable; use --device cpu or install CUDA-enabled PyTorch.")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project="runs/detect",
        name=args.name,
        exist_ok=False,
        patience=20,
        seed=7,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.12,
        degrees=2.0,
        translate=0.02,
        scale=0.1,
        fliplr=0.5,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        sys.exit(f"Training completed but best checkpoint is missing: {best}")
    trained = YOLO(str(best))
    metrics = trained.val(data=args.data, imgsz=args.imgsz, device=args.device, split="val")
    print("Validation:")
    print(f"  mAP50:    {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print("Model:", best.resolve())
    print("SHA-256:", sha256(best))
    return 0


if __name__ == "__main__":
    sys.exit(main())
