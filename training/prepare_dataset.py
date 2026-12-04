import argparse
import random
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

NAME = re.compile(
    r"(lot|molt|binh_thuong|normal)_(\d{8})-(\d{6})-(\d{3})(?:-\d+)?_[0-9a-f]{4}(?:_(.+?))?\.jpe?g$",
    re.IGNORECASE,
)
CLASS_OF = {"lot": "molt", "molt": "molt", "binh_thuong": "normal", "normal": "normal"}
BUCKET_SECONDS = 600


def scan(source: Path) -> tuple[list[dict[str, object]], int]:
    items: list[dict[str, object]] = []
    skipped = 0
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        match = NAME.search(path.name)
        if match is None:
            skipped += 1
            continue
        captured_at = datetime.strptime(match.group(2) + match.group(3), "%Y%m%d%H%M%S")
        note = (match.group(5) or "").strip("-_").lower()
        group = f"note:{note}" if note else f"time:{int(captured_at.timestamp()) // BUCKET_SECONDS}"
        items.append(
            {
                "path": path,
                "label": CLASS_OF[match.group(1).lower()],
                "captured_at": captured_at,
                "group": group,
            }
        )
    return items, skipped


def split(
    items: list[dict[str, object]], val_ratio: float, seed: int
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    rng = random.Random(seed)
    train: list[dict[str, object]] = []
    validation: list[dict[str, object]] = []
    warnings: list[str] = []
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in items:
        groups[str(item["group"])].append(item)
    group_keys = sorted(groups)
    rng.shuffle(group_keys)
    target_count = len(items) * val_ratio
    validation_count = 0
    for group_key in group_keys:
        destination = validation if validation_count < target_count else train
        destination.extend(groups[group_key])
        if destination is validation:
            validation_count += len(groups[group_key])

    for label in ("molt", "normal"):
        if not any(item["label"] == label for item in train):
            warnings.append(f"{label}: no training images; add more distinct image groups.")
        if not any(item["label"] == label for item in validation):
            warnings.append(f"{label}: no validation images; add more distinct image groups.")
    return train, validation, warnings


def degrade(image: Image.Image, rng: random.Random, strong: bool = False) -> Image.Image:
    gain = rng.uniform(0.25, 0.6) if strong else rng.uniform(0.4, 1.15)
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) * gain
    result = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    radius = rng.uniform(1.5, 3.0) if strong else rng.choice([0, 0, rng.uniform(0.5, 2.5)])
    if radius > 0:
        result = result.filter(ImageFilter.GaussianBlur(radius))
    sigma = rng.uniform(6, 14) if strong else rng.uniform(0, 10)
    if sigma > 0:
        pixels = np.asarray(result, dtype=np.float32)
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(
            0, sigma, (result.height, result.width, 1)
        )
        result = Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))
    return result


def augment(image: Image.Image, rng: random.Random) -> Image.Image:
    result = degrade(image, rng)
    if rng.random() < 0.5:
        result = result.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    result = result.rotate(
        rng.uniform(-5, 5),
        resample=Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    scale = rng.uniform(0.9, 1.0)
    width, height = result.size
    crop_width, crop_height = int(width * scale), int(height * scale)
    x = rng.randint(0, width - crop_width)
    y = rng.randint(0, height - crop_height)
    return result.crop((x, y, x + crop_width, y + crop_height)).resize(
        (width, height), Image.Resampling.BILINEAR
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare grouped crab molting images for training.")
    parser.add_argument("--src", required=True, type=Path, help="Directory containing labeled source images.")
    parser.add_argument("--out", default=Path("dataset"), type=Path, help="New output directory.")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--aug", type=int, default=5, help="Augmented copies per training image.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    if not 0 < args.val_ratio < 0.5 or args.aug < 0:
        parser.error("--val-ratio must be between 0 and 0.5 and --aug cannot be negative.")
    if args.out.exists():
        parser.error(f"Output directory already exists; choose a new path: {args.out}")

    items, skipped = scan(args.src)
    if not items:
        sys.exit(f"No images matching molt_* or normal_* found in {args.src}")
    train, validation, warnings = split(items, args.val_ratio, args.seed)
    rng = random.Random(args.seed)

    for part in ("train", "val", "val_hard"):
        for label in ("molt", "normal"):
            (args.out / part / label).mkdir(parents=True, exist_ok=True)

    for item in train:
        source = item["path"]
        label = str(item["label"])
        with Image.open(source) as image:
            image = image.convert("RGB")
            image.save(args.out / "train" / label / f"{source.stem}.jpg", quality=95)
            for index in range(args.aug):
                augment(image, rng).save(
                    args.out / "train" / label / f"{source.stem}_aug{index}.jpg",
                    quality=92,
                )
    for item in validation:
        source = item["path"]
        label = str(item["label"])
        with Image.open(source) as image:
            image = image.convert("RGB")
            image.save(args.out / "val" / label / f"{source.stem}.jpg", quality=95)
            degrade(image, rng, strong=True).save(
                args.out / "val_hard" / label / f"{source.stem}.jpg",
                quality=92,
            )

    print(f"Read {len(items)} labeled images; skipped {skipped} unmatched images.")
    for warning in warnings:
        print(f"Warning: {warning}")
    for label in ("molt", "normal"):
        count = sum(item["label"] == label for item in train)
        print(f"{label}: {count} original training images, {count * args.aug} augmented copies.")
        if count < 60:
            print(f"Warning: {label} has fewer than 60 original training images.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
