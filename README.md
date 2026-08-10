# Employee Phone Usage Detection — POC

A proof-of-concept computer-vision system that watches a camera feed or an
uploaded video, detects employees and mobile phones, decides when a phone is
plausibly being *used* (as opposed to just visible on a desk), and logs each
event with a timestamp. Ships as both a **CLI** and a **FastAPI** HTTP API.

This is a POC — see `docs/ARCHITECTURE.md` for scope, accuracy caveats,
privacy considerations, and a path to production.

---

## 1. What it does

1. **Person + phone detection** — every frame runs through a pretrained
   YOLOv8 model, which localizes people and `cell phone` objects (both are
   native COCO classes, no custom training needed).
2. **Usage heuristic** — a phone box overlapping a person's upper-body
   region for several consecutive frames (dwell-time filter) is treated as
   "in use," which cuts down false positives from a phone just lying on a
   desk.
3. **Timestamped logging** — every confirmed usage event is written to a
   CSV log with a timestamp, employee track ID, and confidence.

---

## 2. Project structure

```
POC_Employe_Phone/
├── main.py                        <- FastAPI entry point
├── requirements.txt
├── routers/
│   └── detectionRoutes.py         <- API endpoints
├── services/
│   └── Detection/
│       └── detectorService.py     <- detection + tracking + usage logic
├── helpers/
│   ├── videoHelper.py             <- shared video loop (used by CLI + API)
│   └── fileHelper.py              <- upload helper
├── src/
│   ├── run.py                     <- CLI entry point (webcam or video file)
│   └── make_demo_video.py         <- generates a placeholder video for smoke-testing
├── sample_data/                    <- put your demo video here (not committed)
├── logs/                           <- detections.csv + annotated output land here
└── docs/
    └── ARCHITECTURE.md            <- technical design, limitations
```

---

## 3. Setup

Requires Python 3.9+.

```bash
git clone https://github.com/RAOMMA/POC_Employe_Phone.git
cd POC_Employe_Phone
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
```

The first run automatically downloads the pretrained YOLOv8 nano weights
(`yolov8n.pt`, ~6 MB) — no manual model download or custom training needed.

---

## 4. Running it — CLI

**On a webcam:**
```bash
python src/run.py --source 0
```

**On a video file:**
```bash
python src/run.py --source sample_data/demo.mp4 --output logs/annotated_demo.mp4 --no-preview
```

**Useful flags:**
| Flag | Purpose | Default |
|---|---|---|
| `--model` | swap `yolov8n.pt` for `yolov8s.pt`/`yolov8m.pt` for higher accuracy at more compute cost | `yolov8n.pt` |
| `--dwell-frames` | consecutive frames a phone must stay near a person before it's logged as "usage" | `5` |
| `--output` | write an annotated MP4 alongside the CSV log | none |
| `--no-preview` | disable the interactive `cv2.imshow` window (needed on headless machines) | off |

Press `q` in the preview window to stop early, or `Ctrl+C` in the terminal.

**Quick pipeline smoke test** (no real camera/footage needed):
```bash
python src/make_demo_video.py
python src/run.py --source sample_data/synthetic_smoketest.mp4 --no-preview
```

---

## 5. Running it — API

Start the server:
```bash
python main.py
# or: uvicorn main:app --reload
```
Server runs at `http://localhost:8000`.

### `POST /detection/analyze`
Upload a video for analysis. Multipart form fields:

| Field | Required | Default |
|---|---|---|
| `video` | yes | — |
| `model` | no | `yolov8n.pt` |
| `dwellFrames` | no | `5` |

```bash
curl -X POST http://localhost:8000/detection/analyze \
  -F "video=@sample_data/demo.mp4" \
  -F "dwellFrames=5"
```

Response:
```json
{
  "framesProcessed": 185,
  "logPath": "logs/detections_<jobId>.csv",
  "outputPath": "logs/annotated_<jobId>.mp4",
  "jobId": "<jobId>"
}
```

### `GET /detection/results/{jobId}`
Returns the confirmed usage events logged for that job.

```bash
curl http://localhost:8000/detection/results/<jobId>
```

```json
{
  "jobId": "<jobId>",
  "totalEvents": 3,
  "events": [
    {"timestamp": "...", "employeeTrackId": "1", "confidence": "0.67", "personBox": "...", "phoneBox": "associated_phone"}
  ]
}
```

---

## 6. Output

- **`logs/detections.csv`** (CLI) / **`logs/detections_<jobId>.csv`** (API) —
  one row per confirmed usage event: `timestamp, employeeTrackId,
  confidence, personBox, phoneBox`
- **Annotated video** — green box on employees, red + labeled once phone use
  is confirmed, blue box on detected phones.

Note: `logs/`, `sample_data/`, and `temp/` (API upload staging) are gitignored
for their generated content — only the folder structure is committed.

---

## 7. Known limitations (POC scope)

- Single camera/video at a time; usage heuristic is spatial/temporal, not
  true activity recognition.
- Centroid tracker can lose identity through heavy occlusion.
- Runs on CPU by default; add a CUDA build of `torch` for real-time
  performance on higher resolutions or multiple streams.

Full rationale, alternatives considered, and production path are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
