# Crab Molting Detection AI

Standalone image-classification API for identifying crab molting status. The
service is isolated from CrabSenseBE and accepts one image per request.

## API

`POST /api/v1/detections` accepts a multipart `image` field and returns JSON:

```json
{
  "label": "molt",
  "predictedLabel": "molt",
  "confidence": 0.93,
  "modelVersion": "crab-molt-v1",
  "annotatedImageUrl": "/api/v1/annotations/00000000-0000-0000-0000-000000000000"
}
```

The annotation URL is relative to the service origin and requires the same
`X-API-Key` header. BE should use its server-side credential to fetch the image
and expose it through an authenticated BE endpoint; never send the key to
mobile or browser clients.
Only JPEG, PNG, and WebP images up to 10 MB are accepted.

`GET /health/live` reports process liveness. `GET /health/ready` reports whether
the model file, model checksum, and API credential are configured.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
$env:CRAB_MOLT_API_KEY = 'replace-with-a-random-secret-at-least-32-characters'
$env:CRAB_MOLT_MODEL_PATH = 'models\best.pt'
$env:CRAB_MOLT_MODEL_VERSION = 'crab-molt-v1'
$env:CRAB_MOLT_MODEL_SHA256 = (Get-FileHash models\best.pt -Algorithm SHA256).Hash.ToLowerInvariant()
uvicorn app.main:app --reload
```

The service deliberately returns `503` until trained weights are supplied.
Place trusted classification weights at `models/best.pt`; the model must have
exactly the classes `molt` and `normal`. Configure the matching SHA-256 before
inference; the service verifies the checkpoint before loading it. No model
weights or training data are stored in this repository.

Images below the configured confidence threshold are returned as `uncertain`;
the original top prediction and confidence are still included.

## Train the classifier

Install the training dependencies in a dedicated environment. Install a
PyTorch build that matches the available CUDA device; CPU-only training can use
the default PyPI build.

Source image names may follow the existing `lot_...` / `binh_thuong_...`
pattern, or use `molt_YYYYMMDD-HHMMSS-mmm_xxxx[_crab-or-box-id].jpg` and
`normal_YYYYMMDD-HHMMSS-mmm_xxxx[_crab-or-box-id].jpg`. The optional identifier
keeps images of the same crab or box in one validation group.

```powershell
pip install numpy ultralytics==8.3.228
python training\prepare_dataset.py --src "D:\labeled_crab_images" --out dataset
python training\train_classifier.py --data dataset --device 0
Copy-Item runs\crab_cls\weights\best.pt models\best.pt
```

The preparation script refuses to overwrite an existing output directory.
Review validation metrics and verify model quality on unseen farm images before
deploying the checkpoint.

## Run in Docker

```powershell
docker build -t crab-molting-detection-ai .
docker run --rm -p 8000:8000 `
  -e CRAB_MOLT_API_KEY='replace-with-a-random-secret-at-least-32-characters' `
  -e CRAB_MOLT_MODEL_PATH=/models/best.pt `
  -e CRAB_MOLT_MODEL_SHA256='paste-the-reviewed-model-sha256-here' `
  -e CRAB_MOLT_MODEL_VERSION='crab-molt-v1' `
  -v "${PWD}\models:/models:ro" `
  -v "${PWD}\artifacts:/service/artifacts" `
  crab-molting-detection-ai
```

Set `CRAB_MOLT_MODEL_PATH=/models/best.pt` when the mounted model has a different
location. Keep API keys out of source control and logs.

## Verify

```powershell
pip install -r requirements-dev.txt
pytest
```

The annotation is a labeled copy of the input image, not a crab bounding-box
overlay. This classifier does not localize crabs in the image; validate model
quality with labeled farm images before using predictions operationally.
