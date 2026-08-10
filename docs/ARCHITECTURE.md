# Architecture & Technical Documentation

## 1. Goal and scope of this POC

Prove that off-the-shelf, pretrained computer-vision models can be
combined with a simple spatial/temporal heuristic to reliably flag
"employee using a mobile phone" events from a single camera feed, with
bounding-box visualization and a timestamped audit log — without any
custom model training or labeled dataset, so it can be evaluated quickly.

Explicitly out of scope for this POC: multi-camera fusion, a management
dashboard/UI, database-backed storage, alerting/notifications, and
production-grade tracking. These are natural next steps, noted in §7.

## 2. Pipeline overview

```
 Camera / video file
        │
        ▼
 ┌─────────────────┐
 │ Frame capture    │  OpenCV VideoCapture
 └──────┬───────────┘
        ▼
 ┌─────────────────┐
 │ YOLOv8 inference │  single forward pass per frame
 │ (person + phone) │  COCO classes: 'person' (0), 'cell phone' (67)
 └──────┬───────────┘
        ▼
 ┌─────────────────┐
 │ Centroid tracker │  assigns stable IDs to person detections
 │ (per-person IDs) │  across frames
 └──────┬───────────┘
        ▼
 ┌─────────────────────────────┐
 │ Usage heuristic per track:   │
 │  - upper-body region check   │  is a phone box overlapping this
 │  - dwell-frame counter        │  person's head/torso/hand zone,
 │  - confirm at N frames        │  for N consecutive frames?
 └──────┬───────────────────────┘
        ▼
 ┌─────────────────┐     ┌──────────────────────┐
 │ Draw boxes /      │────▶ logs/detections.csv   │
 │ annotate frame    │     │ (on confirmed events) │
 └──────┬───────────┘     └──────────────────────┘
        ▼
 Annotated video / live preview
```

## 3. Model choice: why YOLOv8 (COCO-pretrained)

- **No training data required.** `person` and `cell phone` are both
  native COCO classes, so the stock pretrained weights (`yolov8n.pt`)
  already detect both with no fine-tuning — critical for hitting a
  short POC deadline.
- **Single model, single pass** for both object types, instead of
  running two separate detectors.
- **Speed/accuracy tradeoff is swappable.** `yolov8n` (nano) is used by
  default for CPU-friendly real-time performance; `yolov8s`/`yolov8m`
  can be dropped in via `--model` for higher accuracy once GPU
  inference is available, with no code changes.
- **Alternatives considered:**
  - *MediaPipe / pose-based hand-to-ear or hand-to-face detection* —
    would give a stronger "usage" signal (e.g., phone near ear vs. on
    desk) but adds a second model and more complexity than a POC needs.
    Recommended as a v2 upgrade (§7).
  - *SSD / Faster R-CNN* — heavier, slower, no accuracy benefit over
    YOLOv8 for this class set.
  - *Custom-trained detector on office CCTV footage* — would likely be
    more accurate for a specific camera's angle/lighting long-term, but
    requires labeled data collection, which isn't feasible by Sunday.

## 4. Why a heuristic instead of a single "phone usage" classifier

Raw phone detection alone ("a phone is visible in the frame") produces
too many false positives — a phone lying on a desk, in a bag, or held by
someone just carrying it would all trigger it. Two additional signals
are combined:

1. **Spatial association** — the phone's bounding box must overlap the
   detected person's *upper-body region* (head, torso, hands), not just
   the whole camera frame or the person's full box (which would include
   their legs and the desk below them).
2. **Temporal persistence (dwell time)** — the phone must stay
   associated with that person for several consecutive frames
   (default: 5, ≈0.25–0.5s depending on frame rate) before an event is
   confirmed and logged. This filters out a phone briefly passing
   through frame or a single noisy detection.

This is a deliberately simple, fully explainable rule (no black-box
"usage classifier"), which makes it easy to tune (`--dwell-frames`) and
easy to justify to stakeholders/HR reviewing flagged events.

## 5. Tracking approach

A lightweight custom centroid tracker (in `services/Detection/detectorService.py`) assigns each
detected person a persistent integer ID across frames by matching
detection centroids to existing tracks by nearest distance, with a
frame-persistence window to survive brief detection dropout (e.g., a
person turning their head). This is intentionally minimal for the POC.

**Production upgrade path:** swap in ByteTrack or DeepSORT (both
integrate directly with Ultralytics via `model.track()`), which handle
occlusion, re-entry, and identity swaps far more robustly than a
centroid tracker, at the cost of extra dependencies/compute.

## 6. Privacy, ethics, and compliance notes

This is employee-monitoring technology and carries real legal/ethical
weight beyond the code itself:

- **Consent & notice.** Deploying this requires clear employee
  notification and, depending on jurisdiction, explicit consent and/or
  works-council or union sign-off. Laws vary significantly by country
  and state (e.g., GDPR in the EU/UK, state-level workplace-monitoring
  and biometric statutes in the US).
- **Data minimization.** The POC only logs bounding boxes, a timestamp,
  and a track ID — not face recognition or identity linkage. Any
  production version that adds identity resolution should be scoped and
  reviewed carefully, and retention periods should be minimized.
- **Human-in-the-loop.** This system is designed to *flag for review*,
  not to auto-discipline. Detections are probabilistic and can be wrong
  (false positives from holding a wallet/notepad, false negatives from
  occlusion); any policy action should have human review of the logged
  event/clip first.
- **Recommend legal review** before any pilot beyond this POC.

## 7. Recommended next steps toward production

1. Swap the centroid tracker for ByteTrack/DeepSORT for robustness
   under occlusion and crowded scenes.
2. Add a pose-estimation signal (e.g., MediaPipe Hands/Pose) to
   distinguish "phone raised to ear/face" from "phone merely near
   torso," reducing false positives further.
3. Move logging from CSV to a proper datastore (Postgres/Timescale) and
   add a review dashboard for flagged events with the associated video
   clip snippet.
4. Multi-camera support with per-camera zone configuration (e.g.,
   exclude break rooms).
5. GPU deployment (`torch` CUDA build) for real-time multi-stream
   throughput.
6. Formal privacy/legal review and an employee notice/consent workflow
   before any real deployment.
7. Evaluate accuracy on real office footage with a small labeled
   validation set to tune `--dwell-frames` and confidence thresholds
   for the target environment (lighting, camera angle, distance).

## 8. File-level reference

| File | Responsibility |
|---|---|
| `services/Detection/detectorService.py` | `DetectorConfig`, `CentroidTracker`, `PhoneUsageDetector` — all detection, tracking, usage-decision, drawing, and CSV logging logic |
| `helpers/videoHelper.py` | Shared video-processing loop (opens a source, feeds frames to the detector, writes annotated output) reused by both the CLI and the API |
| `helpers/fileHelper.py` | Upload helper for saving a multipart file to disk |
| `routers/detectionRoutes.py` | FastAPI endpoints — `POST /detection/analyze`, `GET /detection/results/{jobId}` |
| `main.py` | FastAPI app entry point |
| `src/run.py` | CLI: opens a video source, feeds frames to the detector, optionally writes an annotated output video and/or shows a live preview |
| `src/make_demo_video.py` | Generates a placeholder video to smoke-test the pipeline without real footage |
