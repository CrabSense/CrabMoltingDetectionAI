"""Prepare detector boxes and expanded classifier crops from annotation exports."""
import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath

from PIL import Image

from prepare_dataset import NAME, BUCKET_SECONDS, split


def annotation_rows(json_path, label, images_root):
    with open(json_path, "r", encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data.get("images"), list):
        raise ValueError(f"{json_path}: missing images array")

    rows = []
    for item in data["images"]:
        rel = PurePosixPath(item["path"])
        image_path = images_root.joinpath(*rel.parts)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image referenced by JSON not found: {image_path}")
        if item.get("reviewed") is not True:
            raise ValueError(f"Image has not been reviewed: {item['path']}")

        boxes = []
        for box in item.get("boxes", []):
            if box.get("label") not in ("object", "crab"):
                raise ValueError(f"Unsupported box label in {item['path']}: {box.get('label')}")
            coords = [float(box[key]) for key in ("x", "y", "w", "h")]
            x, y, w, h = coords
            if not all(math.isfinite(value) for value in coords):
                raise ValueError(f"Non-finite box in {item['path']}")
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > 1.00001 or y + h > 1.00001:
                raise ValueError(f"Invalid normalized box in {item['path']}: {coords}")
            boxes.append((x, y, w, h))

        match = NAME.search(image_path.name)
        if not match:
            raise ValueError(f"Filename does not contain a timestamp/group: {image_path.name}")
        note = (match.group(5) or "").strip("-_").lower()
        timestamp = int(datetime.strptime(
            match.group(2) + match.group(3), "%Y%m%d%H%M%S"
        ).timestamp())
        group = "note:" + note if note else "t:" + str(timestamp // BUCKET_SECONDS)
        rows.append({
            "path": image_path,
            "relative_path": rel.as_posix(),
            "label": label,
            "group": group,
            "boxes": boxes,
        })
    return rows


def yolo_line(box):
    x, y, w, h = box
    return f"0 {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}"


def expanded_union_crop(image, boxes, margin):
    if not boxes:
        return None
    width, height = image.size
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    pad_x = (right - left) * margin
    pad_y = (bottom - top) * margin
    x1 = max(0, int((left - pad_x) * width))
    y1 = max(0, int((top - pad_y) * height))
    x2 = min(width, int(math.ceil((right + pad_x) * width)))
    y2 = min(height, int(math.ceil((bottom + pad_y) * height)))
    return image.crop((x1, y1, x2, y2))


def output_name(row):
    digest = hashlib.sha1(row["relative_path"].encode("utf-8")).hexdigest()[:12]
    return f"{digest}_{row['path'].name}"


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-json", required=True, help="annotations exported for BinhThuong")
    parser.add_argument("--molt-json", required=True, help="annotations exported for Lot")
    parser.add_argument("--images-root", required=True, help="common parent of both source folders")
    parser.add_argument("--out", default="dataset_hybrid")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--crop-margin", type=float, default=0.35,
                        help="fraction of object-union size added around the classifier crop")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    out = Path(args.out).resolve()
    if out.exists():
        sys.exit(f"Output already exists; choose a new --out path: {out}")
    if not 0 <= args.crop_margin <= 2:
        sys.exit("--crop-margin must be between 0 and 2.")

    root = Path(args.images_root).resolve()
    rows = annotation_rows(args.normal_json, "normal", root)
    rows += annotation_rows(args.molt_json, "molt", root)
    if not rows:
        sys.exit("No reviewed images were found in the annotation exports.")

    train_rows, val_rows, warnings = split(rows, args.val_ratio, args.seed)
    if not train_rows or not val_rows:
        sys.exit("Group-based split produced an empty train or validation set.")
    for label in ("molt", "normal"):
        if not any(row["label"] == label for row in train_rows):
            sys.exit(f"Group split left class '{label}' out of train.")
        if not any(row["label"] == label for row in val_rows):
            sys.exit(f"Group split left class '{label}' out of validation.")

    for part in ("train", "val"):
        (out / "detect" / "images" / part).mkdir(parents=True)
        (out / "detect" / "labels" / part).mkdir(parents=True)
        for label in ("molt", "normal"):
            (out / "classify" / part / label).mkdir(parents=True)

    manifest = []
    counts = {"train": {"molt": 0, "normal": 0}, "val": {"molt": 0, "normal": 0}}
    for part, part_rows in (("train", train_rows), ("val", val_rows)):
        for row in part_rows:
            name = output_name(row)
            detector_image = out / "detect" / "images" / part / name
            detector_label = out / "detect" / "labels" / part / f"{Path(name).stem}.txt"
            shutil.copy2(row["path"], detector_image)
            detector_label.write_text(
                "\n".join(yolo_line(box) for box in row["boxes"]),
                encoding="utf-8",
            )

            if row["boxes"]:
                with Image.open(row["path"]) as source:
                    crop = expanded_union_crop(source.convert("RGB"), row["boxes"], args.crop_margin)
                crop.save(out / "classify" / part / row["label"] / name, quality=95)

            counts[part][row["label"]] += 1
            manifest.append({
                "split": part,
                "label": row["label"],
                "group": row["group"],
                "source": str(row["path"]),
                "detector_image": str(detector_image),
                "classifier_crop": str(out / "classify" / part / row["label"] / name)
                    if row["boxes"] else None,
                "box_count": len(row["boxes"]),
            })

    detect_root = (out / "detect").as_posix()
    (out / "detect" / "data.yaml").write_text(
        f'path: "{detect_root}"\n'
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: object\n",
        encoding="utf-8",
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary = {
        "total_images": len(rows),
        "train": counts["train"],
        "val": counts["val"],
        "total_boxes": sum(len(row["boxes"]) for row in rows),
        "classifier_crops": sum(bool(row["boxes"]) for row in rows),
        "crop_margin": args.crop_margin,
        "warnings": warnings,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Prepared {len(rows)} reviewed images in {out}")
    print(f"Detection boxes: {summary['total_boxes']}")
    print(f"Train: {counts['train']}")
    print(f"Val:   {counts['val']}")
    for warning in warnings:
        print("WARNING:", warning)
    return 0


if __name__ == "__main__":
    sys.exit(main())
