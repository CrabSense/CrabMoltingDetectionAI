import base64
import binascii
import hmac
import io
import os
import re
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel
from starlette.concurrency import run_in_threadpool

from app.predictor import ModelNotReadyError, YoloHybridPredictor

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
ARTIFACT_DIR = Path(os.getenv("CRAB_MOLT_ARTIFACT_DIR", "artifacts")).resolve()
API_KEY_ENV = "CRAB_MOLT_API_KEY"

app = FastAPI(title="Crab Molting Detection API", version="1.0.0")
predictor = YoloHybridPredictor()


class DetectionBox(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    class_name: str
    confidence: float
    xyxy: list[float]


class DetectionResponse(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    label: str
    predicted_label: str
    confidence: float
    model_version: str
    annotated_image_url: str
    object_count: int
    classifier_molt_probability: float | None
    fused_molt_probability: float | None
    detections: list[DetectionBox]


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    configured_key = os.getenv(API_KEY_ENV, "")
    if len(configured_key) < 32 or not configured_key.isascii():
        raise HTTPException(status_code=503, detail="AI service API key is not configured.")
    if x_api_key is None or not x_api_key.isascii() or not hmac.compare_digest(x_api_key, configured_key):
        raise HTTPException(status_code=401, detail="Invalid AI service credential.")


def decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=415, detail="Only JPEG, PNG, and WebP images are supported.")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed the allowed limit.")
            source.verify()
        with Image.open(io.BytesIO(data)) as source:
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from error


def save_annotation(image: Image.Image, result: dict) -> uuid.UUID:
    image = image.copy()
    draw = ImageDraw.Draw(image)
    label = str(result["label"]).upper()
    confidence = float(result["confidence"])
    banner_height = min(44, max(32, image.height // 8))
    draw.rectangle((0, 0, image.width, banner_height), fill=(20, 34, 48))
    status = "REVIEW" if label == "UNCERTAIN" else f"{label} | {confidence:.1%}"
    text = f"{status} | {result['object_count']} object(s)"
    draw.text((10, 8), text, fill=(255, 255, 255), font=ImageFont.load_default())
    line_width = max(2, min(image.width, image.height) // 320)
    for index, detection in enumerate(result["detections"], start=1):
        x1, y1, x2, y2 = detection["xyxy"]
        draw.rectangle((x1, y1, x2, y2), outline=(50, 230, 180), width=line_width)
        draw.text(
            (x1 + line_width, max(line_width, y1 - 12)),
            f"OBJECT {index} | {detection['confidence']:.0%}",
            fill=(50, 230, 180),
            font=ImageFont.load_default(),
        )

    artifact_id = uuid.uuid4()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    image.save(ARTIFACT_DIR / f"{artifact_id}.jpg", format="JPEG", quality=90)
    return artifact_id


@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "live"}


@app.get("/health/ready")
def ready() -> dict[str, bool]:
    key = os.getenv(API_KEY_ENV, "")
    return {"ready": predictor.ready and len(key) >= 32 and key.isascii(), "previewComparison": True}


# Preview pairs are JSON rather than uploaded files. Neither image is spooled
# to a temporary file and this route never creates an annotation.
MAX_PREVIEW_BYTES = 4 * 1024 * 1024
JpegText = Annotated[str, Field(min_length=8, max_length=4 * ((MAX_PREVIEW_BYTES + 2) // 3))]


class PreviewPair(BaseModel):
    previous: JpegText
    current: JpegText


def preview_image(encoded: str) -> Image.Image:
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise HTTPException(status_code=400, detail="Invalid preview encoding.") from None
    if len(data) > MAX_PREVIEW_BYTES:
        raise HTTPException(status_code=413, detail="Preview exceeds 4 MB.")
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise HTTPException(status_code=415, detail="Expected a JPEG preview.")
    return decode_image(data)


def preview_result(result: dict) -> dict:
    return {
        "label": result["label"],
        "confidence": result["confidence"],
        "objectCount": result["object_count"],
    }


@app.post("/api/v1/preview/compare", dependencies=[Depends(require_api_key)])
def compare_previews(pair: PreviewPair, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    with preview_image(pair.previous) as before, preview_image(pair.current) as after:
        if before.size != after.size:
            raise HTTPException(status_code=400, detail="Preview dimensions do not match.")
        try:
            previous = predictor.predict(before)
            current = predictor.predict(after)
        except ModelNotReadyError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    # Compare the two independent hybrid predictions. Motion or an extra
    # detection alone is not evidence of a molt. Keep an existing alert visible.
    if previous["model_version"] != current["model_version"]:
        raise HTTPException(status_code=503, detail="The model changed during comparison.")
    change = "review"
    if previous["object_count"] > 0 and current["object_count"] > 0:
        change = {
            ("normal", "molt"): "newMolt",
            ("molt", "molt"): "stillMolt",
            ("normal", "normal"): "normal",
        }.get((previous["label"], current["label"]), "review")
    return {
        "decision": change,
        "previous": preview_result(previous),
        "current": preview_result(current),
        "modelVersion": current["model_version"],
    }


@app.post(
    "/api/v1/detections",
    response_model=DetectionResponse,
    dependencies=[Depends(require_api_key)],
)
async def detect(image: Annotated[UploadFile, File()]) -> DetectionResponse:
    if image.content_type is None or image.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG, PNG, and WebP images are supported.")

    data = await image.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit.")

    decoded = decode_image(data)
    try:
        result = await run_in_threadpool(predictor.predict, decoded)
    except ModelNotReadyError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    artifact_id = await run_in_threadpool(save_annotation, decoded, result)
    return DetectionResponse(
        **result,
        annotated_image_url=f"/api/v1/annotations/{artifact_id}",
    )


@app.get(
    "/api/v1/annotations/{artifact_id}",
    dependencies=[Depends(require_api_key)],
)
def get_annotation(artifact_id: uuid.UUID) -> FileResponse:
    path = ARTIFACT_DIR / f"{artifact_id}.jpg"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Annotated image was not found.")
    return FileResponse(
        path,
        media_type="image/jpeg",
        filename=f"{artifact_id}.jpg",
        headers={"Cache-Control": "private, no-store"},
    )
