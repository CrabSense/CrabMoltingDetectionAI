# Crab Molting Detection AI

Standalone hybrid inference API for identifying crab molting status. The
service is isolated from CrabSenseBE and accepts one image per request. It runs
an object detector and a crop classifier as separate models, then combines
their signals into one molting prediction.

## API

`POST /api/v1/detections` accepts a multipart `image` field and returns JSON:

```json
{
  "label": "molt",
  "predictedLabel": "molt",
  "confidence": 0.93,
  "modelVersion": "crab-molt-hybrid-v1",
  "objectCount": 2,
  "classifierMoltProbability": 0.98,
  "fusedMoltProbability": 0.87,
  "detections": [
    {
      "className": "object",
      "confidence": 0.91,
      "xyxy": [100.0, 120.0, 360.0, 410.0]
    }
  ],
  "annotatedImageUrl": "/api/v1/annotations/00000000-0000-0000-0000-000000000000"
}
```

`label`, `predictedLabel`, `confidence`, `modelVersion`, and
`annotatedImageUrl` retain the existing BE integration contract. Additional
fields report detector boxes/count and classifier/fusion probabilities. The
annotation URL is relative to the service origin and requires the same
`X-API-Key` header. BE should use its server-side credential to fetch the image
and expose it through an authenticated BE endpoint; never send the key to
mobile or browser clients. Only JPEG, PNG, and WebP images up to 10 MB are
accepted.

`GET /health/live` reports process liveness. `GET /health/ready` checks that
both model artifacts match their configured SHA-256 values and the API
credential is configured.

The detector threshold defaults to `0.35` for low-light IR images. It detects
the `object` class, then the service crops the union of detected boxes with
35% surrounding context and classifies that crop as `molt` or `normal`.
Fusion combines classifier molt probability with an object-count prior (one
object: 0.25; two or more: 0.75) with classifier weight `0.6` by default. Set
`CRAB_MOLT_CLASSIFIER_WEIGHT` to tune after validation. The label is
`uncertain` when fused confidence is below the configured confidence threshold.
If no object is detected, the service returns `uncertain`, with zero
confidence and no classifier probability.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
$env:CRAB_MOLT_API_KEY = 'replace-with-a-random-secret-at-least-32-characters'
$env:CRAB_MOLT_DETECTOR_PATH = 'models\detector_best.pt'
$env:CRAB_MOLT_CLASSIFIER_PATH = 'models\classifier_best.pt'
$env:CRAB_MOLT_MODEL_VERSION = 'crab-molt-hybrid-v1'
$env:CRAB_MOLT_DETECTOR_SHA256 = (Get-FileHash models\detector_best.pt -Algorithm SHA256).Hash.ToLowerInvariant()
$env:CRAB_MOLT_CLASSIFIER_SHA256 = (Get-FileHash models\classifier_best.pt -Algorithm SHA256).Hash.ToLowerInvariant()
$env:CRAB_MOLT_DETECTION_THRESHOLD = '0.35'
$env:CRAB_MOLT_CLASSIFIER_WEIGHT = '0.6'
uvicorn app.main:app --reload
```

Place trusted hybrid weights at `models/detector_best.pt` and
`models/classifier_best.pt`. Configure matching hashes before inference; the
service verifies both checkpoints before loading them. The detector must have
an `object` class, and the classifier must have `molt` and `normal`. No model
weights or training data are committed to this repository. Set
`CRAB_MOLT_DEVICE=0` to use the first CUDA GPU; the default is CPU.

## Train the hybrid models

All preparation, training, prediction, and evaluation scripts are in this
repository's `training` directory; training no longer depends on a checkout of
the BE repository. Install the same requirements above in a Python environment
with CUDA-enabled PyTorch for GPU training. Keep your image files and annotation
exports outside Git.

```powershell
# Prepare reviewed COCO-style annotation exports and split by crab/time group.
python training\prepare_hybrid_dataset.py `
  --normal-json "C:\path\to\normal\annotations.json" `
  --molt-json "C:\path\to\molt\annotations.json" `
  --images-root "C:\path\to\image-export-root" `
  --out dataset_hybrid

# Train the one-class object detector.
python training\train_detector.py `
  --data dataset_hybrid\detect\data.yaml `
  --model yolo11n.pt --epochs 80 --imgsz 640 --batch 2 --workers 2 `
  --name crab_detector

# Generate classifier crops using detector predictions (same input style as API).
python training\prepare_predicted_crops.py `
  --manifest dataset_hybrid\manifest.json `
  --detector runs\detect\crab_detector\weights\best.pt `
  --out dataset_hybrid\classify_predicted

# Train the molt/normal classifier using the generated crops.
python training\train_classifier.py `
  --data dataset_hybrid\classify_predicted `
  --model yolo11n-cls.pt --epochs 40 --imgsz 256 --batch 8 --workers 2 `
  --name crab_crop_classifier

# Compare detector-count, crop-classifier, and fusion results on held-out images.
python training\evaluate_hybrid.py `
  --manifest dataset_hybrid\manifest.json `
  --detector runs\detect\crab_detector\weights\best.pt `
  --classifier runs\crab_crop_classifier\weights\best.pt `
  --device 0 --conf 0.35 --crop-margin 0.35 --threshold 0.5

# Reports train/validation image counts and Accuracy, Precision, Recall, and F1.

# Copy the selected checkpoints to the API's local model paths.
New-Item -ItemType Directory -Force models | Out-Null
Copy-Item runs\detect\crab_detector\weights\best.pt models\detector_best.pt
Copy-Item runs\crab_crop_classifier\weights\best.pt models\classifier_best.pt
```

The evaluator prints image counts for each label in train and validation, then
Accuracy, Precision, Recall, and F1 for count-only, crop-classifier-only, and
each fusion weight on the held-out validation images. A detector miss counts as
an error (false negative for molt images, false positive for normal images).

The output directory must not already exist; choose a fresh `--out` and `--name`
for each run so datasets and prior checkpoints are not overwritten. Use a
smaller `--batch` (for example 1 or 2) or `--device cpu` if GPU memory is
insufficient. Set both model SHA-256 values from `Get-FileHash` as shown in the
local run section. Model weights and image data are deliberately excluded from
Git; clone the code, then copy trusted checkpoints into `models` or train them
locally as above.

## Run in Docker

```powershell
docker build -t crab-molting-detection-ai .
docker run --rm -p 8000:8000 `
  -e CRAB_MOLT_API_KEY='replace-with-a-random-secret-at-least-32-characters' `
  -e CRAB_MOLT_DETECTOR_PATH=/models/detector_best.pt `
  -e CRAB_MOLT_DETECTOR_SHA256='paste-the-reviewed-detector-sha256-here' `
  -e CRAB_MOLT_CLASSIFIER_PATH=/models/classifier_best.pt `
  -e CRAB_MOLT_CLASSIFIER_SHA256='paste-the-reviewed-classifier-sha256-here' `
  -e CRAB_MOLT_DETECTION_THRESHOLD=0.35 `
  -e CRAB_MOLT_CLASSIFIER_WEIGHT=0.6 `
  -e CRAB_MOLT_DEVICE=cpu `
  -e CRAB_MOLT_MODEL_VERSION='crab-molt-hybrid-v1' `
  -v "${PWD}\models:/models:ro" `
  -v "${PWD}\artifacts:/service/artifacts" `
  crab-molting-detection-ai
```

Keep both trusted weights in the mounted `models` directory. Keep API keys and
model checksums out of source control and logs.

## Verify

```powershell
pip install -r requirements-dev.txt
pytest
```

The annotation is a copy of the input image with detector boxes and the fused
prediction. Validate the detector, classifier, and combined behavior on
independent farm sessions before using predictions operationally.
