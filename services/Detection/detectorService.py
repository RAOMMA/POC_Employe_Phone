import csv
import os
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

COCO_PERSON_ID = 0
COCO_PHONE_ID = 67  # 'cell phone' in the standard COCO label set used by YOLOv8 pretrained weights


class DetectorConfig:
    def __init__(self, modelPath="yolov8n.pt", personConf=0.45, phoneConf=0.35,
                 iouExpandRatio=0.35, dwellFramesRequired=5, dwellResetGap=3,
                 logPath="logs/detections.csv", trackPersistenceFrames=15):
        self.modelPath = modelPath
        self.personConf = personConf
        self.phoneConf = phoneConf
        self.iouExpandRatio = iouExpandRatio
        self.dwellFramesRequired = dwellFramesRequired
        self.dwellResetGap = dwellResetGap
        self.logPath = logPath
        self.trackPersistenceFrames = trackPersistenceFrames


class Track:
    def __init__(self, trackId, box, lastSeenFrame):
        self.trackId = trackId
        self.box = box
        self.lastSeenFrame = lastSeenFrame
        self.dwellCount = 0
        self.dwellGap = 0
        self.usageConfirmed = False
        self.usageLogged = False


# lightweight centroid tracker, keeps the POC dependency-light
# swap for ByteTrack / DeepSORT in a production build
class CentroidTracker:
    def __init__(self, persistenceFrames):
        self.nextId = 1
        self.tracks = {}
        self.persistenceFrames = persistenceFrames

    def _centroid(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def update(self, frameIdx, boxes):
        assigned = {}
        unmatched = list(range(len(boxes)))

        for tid, track in self.tracks.items():
            if not unmatched:
                break
            tc = self._centroid(track.box)
            bestJ, bestDist = None, float("inf")
            for j in unmatched:
                bc = self._centroid(boxes[j])
                dist = ((tc[0] - bc[0]) ** 2 + (tc[1] - bc[1]) ** 2) ** 0.5
                if dist < bestDist:
                    bestDist, bestJ = dist, j
            # only match if reasonably close (avoid identity swaps)
            if bestJ is not None and bestDist < 150:
                track.box = boxes[bestJ]
                track.lastSeenFrame = frameIdx
                assigned[tid] = boxes[bestJ]
                unmatched.remove(bestJ)

        for j in unmatched:
            tid = self.nextId
            self.nextId += 1
            self.tracks[tid] = Track(tid, boxes[j], frameIdx)
            assigned[tid] = boxes[j]

        stale = [tid for tid, t in self.tracks.items() if frameIdx - t.lastSeenFrame > self.persistenceFrames]
        for tid in stale:
            del self.tracks[tid]

        return assigned


class PhoneUsageDetector:
    def __init__(self, config=None):
        self.cfg = config if config else DetectorConfig()
        print("loading yolo model " + self.cfg.modelPath)
        self.model = YOLO(self.cfg.modelPath)
        self.personTracker = CentroidTracker(self.cfg.trackPersistenceFrames)
        self.frameIdx = 0
        os.makedirs(os.path.dirname(self.cfg.logPath), exist_ok=True)
        self._initLog()

    def _initLog(self):
        newFile = not os.path.exists(self.cfg.logPath)
        self.logFile = open(self.cfg.logPath, "a", newline="")
        self.logWriter = csv.writer(self.logFile)
        if newFile:
            self.logWriter.writerow(["timestamp", "employeeTrackId", "confidence", "personBox", "phoneBox"])

    def _logEvent(self, trackId, confidence, personBox, phoneBox):
        self.logWriter.writerow([
            datetime.now().isoformat(timespec="seconds"),
            trackId,
            round(float(confidence), 3),
            personBox,
            phoneBox,
        ])
        self.logFile.flush()
        print("phone usage detected for employee #" + str(trackId) + " with confidence " + str(confidence))

    def _expandBox(self, box, ratio):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        return (x1 - w * ratio, y1 - h * ratio, x2 + w * ratio, y2 + h * ratio)

    # restrict association to the upper ~55% of a person's box (head/torso/hands)
    # so a phone near someone's feet or on a desk below them isn't wrongly attributed
    def _upperBodyRegion(self, box):
        x1, y1, x2, y2 = box
        return (x1, y1, x2, y1 + (y2 - y1) * 0.55)

    def _boxOverlap(self, a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        bArea = max(1.0, (bx2 - bx1) * (by2 - by1))
        return inter / bArea  # fraction of the phone box inside the region

    def processFrame(self, frame):
        self.frameIdx += 1
        results = self.model.predict(frame, verbose=False, conf=min(self.cfg.personConf, self.cfg.phoneConf))[0]

        personBoxes, phoneBoxes, phoneConfs = [], [], []
        for box, cls, conf in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.cls.cpu().numpy(), results.boxes.conf.cpu().numpy()):
            cls = int(cls)
            if cls == COCO_PERSON_ID and conf >= self.cfg.personConf:
                personBoxes.append(tuple(box))
            elif cls == COCO_PHONE_ID and conf >= self.cfg.phoneConf:
                phoneBoxes.append(tuple(box))
                phoneConfs.append(float(conf))

        tracks = self.personTracker.update(self.frameIdx, personBoxes)

        for tid, pbox in tracks.items():
            track = self.personTracker.tracks[tid]
            region = self._expandBox(self._upperBodyRegion(pbox), self.cfg.iouExpandRatio)

            bestConf, found = 0.0, False
            for pb, pc in zip(phoneBoxes, phoneConfs):
                overlap = self._boxOverlap(region, pb)
                if overlap > 0.5:
                    found = True
                    bestConf = max(bestConf, pc)

            if found:
                track.dwellCount += 1
                track.dwellGap = 0
            else:
                track.dwellGap += 1
                if track.dwellGap > self.cfg.dwellResetGap:
                    track.dwellCount = 0
                    track.usageConfirmed = False
                    track.usageLogged = False

            if track.dwellCount >= self.cfg.dwellFramesRequired:
                track.usageConfirmed = True
                if not track.usageLogged:
                    self._logEvent(tid, bestConf, tuple(round(v) for v in pbox), "associated_phone")
                    track.usageLogged = True
            else:
                track.usageConfirmed = False

        return self._draw(frame, tracks, phoneBoxes, phoneConfs)

    def _draw(self, frame, tracks, phoneBoxes, phoneConfs):
        annotated = frame.copy()
        for tid, pbox in tracks.items():
            track = self.personTracker.tracks[tid]
            x1, y1, x2, y2 = [int(v) for v in pbox]
            if track.usageConfirmed:
                color = (0, 0, 255)  # red = phone usage confirmed
                label = "Employee #" + str(tid) + " - PHONE USE DETECTED"
            else:
                color = (0, 200, 0)  # green = normal
                label = "Employee #" + str(tid)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        for pb, pc in zip(phoneBoxes, phoneConfs):
            x1, y1, x2, y2 = [int(v) for v in pb]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 128, 0), 2)
            cv2.putText(annotated, "phone " + str(round(pc, 2)), (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated, ts, (10, annotated.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return annotated

    def close(self):
        self.logFile.close()
