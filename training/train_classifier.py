import argparse
import hashlib
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(model, folder: Path, names: dict[int, str]) -> dict[str, tuple[int, int]]:
    results = {}
    for label in ("molt", "normal"):
        files = sorted((folder / label).glob("*.jpg"))
        hits = 0
        for image_path in files:
            probabilities = model.predict(str(image_path), verbose=False)[0].probs
            if names[int(probabilities.top1)] == label:
                hits += 1
        results[label] = (hits, len(files))
    return results


def show_results(title: str, results: dict[str, tuple[int, int]]) -> None:
    print(title)
    hits_total = count_total = 0
    for label, (hits, count) in results.items():
        hits_total += hits
        count_total += count
        score = f" = {hits / count:.0%}" if count else ""
        print(f"  {label}: {hits}/{count}{score}")
    if count_total:
        print(f"  total: {hits_total}/{count_total} = {hits_total / count_total:.0%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the crab molting classifier.")
    parser.add_argument("--data", default="dataset", type=Path)
    parser.add_argument("--model", default="yolo11n-cls.pt", help="Trusted classification checkpoint.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0", help="CUDA device, or 'cpu'.")
    parser.add_argument("--name", default="crab_cls", help="Unique name for this training run.")
    args = parser.parse_args(argv)

    import torch
    from ultralytics import YOLO

    if args.device != "cpu" and not torch.cuda.is_available():
        sys.exit("CUDA was not found. Install a CUDA-enabled PyTorch build or use --device cpu.")

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project="runs",
        name=args.name,
        exist_ok=False,
        patience=12,
        seed=7,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.2,
        fliplr=0.5,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        sys.exit(f"Training completed but best checkpoint is missing: {best}")
    trained = YOLO(str(best), task="classify")
    names = trained.names
    if set(names.values()) != {"molt", "normal"}:
        sys.exit("Training must produce exactly the classes 'molt' and 'normal'.")

    show_results("Validation (unseen original images):", evaluate(trained, args.data / "val", names))
    show_results("Hard validation (dark, blurred, and noisy):", evaluate(trained, args.data / "val_hard", names))
    print(f"Model: {best.resolve()}")
    print(f"SHA-256: {sha256(best)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
