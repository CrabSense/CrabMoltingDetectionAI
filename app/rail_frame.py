"""Post-processing for a fixed camera looking into a single crab box."""

from typing import Any

import numpy as np
from PIL import Image


Box = dict[str, Any]


def _area(box: list[float]) -> float:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def _intersection(a: list[float], b: list[float]) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def _duplicate(a: list[float], b: list[float]) -> bool:
    # A tight box inside a loose box can have low IoU but cover the same crab.
    return _intersection(a, b) >= 0.65 * min(_area(a), _area(b))


def distinct_boxes(boxes: list[Box]) -> list[Box]:
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: b["confidence"], reverse=True):
        if _area(box["xyxy"]) and not any(_duplicate(box["xyxy"], other["xyxy"]) for other in kept):
            kept.append(box)
    return kept


def ambiguous_scene(boxes: list[Box], size: tuple[int, int]) -> bool:
    """Require manual review before alerting on clutter or weak edge fragments."""
    # A crab plus its shed shell explains two regions. A third comparably
    # strong region can be a hand or an obstruction.
    if len(boxes) > 2 and boxes[2]["confidence"] >= 0.8 * boxes[1]["confidence"]:
        return True
    width, height = size
    for box in boxes:
        left, top, right, bottom = box["xyxy"]
        clear = (left > 0.01 * width and top > 0.01 * height
                 and right < 0.99 * width and bottom < 0.99 * height)
        if clear or box["confidence"] >= 0.65:
            return False
    return True


def preserve_pair(crop: Image.Image, boxes: list[Box], origin: tuple[int, int]) -> Image.Image:
    """Protect both detections from the classifier's default square center crop."""
    side = min(crop.size)
    x = origin[0] + (crop.width - side) / 2
    y = origin[1] + (crop.height - side) / 2
    square = [x, y, x + side, y + side]
    if all(_intersection(square, b["xyxy"]) >= 0.75 * _area(b["xyxy"]) for b in boxes):
        return crop

    # Limit the allocation even for a very long, narrow source image.
    crop.thumbnail((1280, 1280))
    side = max(crop.size)
    dx, dy = side - crop.width, side - crop.height
    padding = ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0))
    return Image.fromarray(np.pad(np.asarray(crop), padding, mode="edge"))
