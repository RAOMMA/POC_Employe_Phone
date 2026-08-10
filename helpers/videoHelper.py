import cv2

from services.Detection.detectorService import PhoneUsageDetector, DetectorConfig


def runDetectionOnVideo(source, output=None, logPath="logs/detections.csv", modelPath="yolov8n.pt", dwellFrames=5, showPreview=False):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise Exception("could not open video source '" + str(source) + "'")

    cfg = DetectorConfig(modelPath=modelPath, dwellFramesRequired=dwellFrames, logPath=logPath)
    detector = PhoneUsageDetector(cfg)

    writer = None
    if output:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output, fourcc, fps, (w, h))

    frameCount = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated = detector.processFrame(frame)
            frameCount += 1

            if writer is not None:
                writer.write(annotated)

            if showPreview:
                try:
                    cv2.imshow("Phone Usage Detection POC", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    # no display available (headless environment) — fall back silently
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if showPreview:
            cv2.destroyAllWindows()
        detector.close()

    print("processed " + str(frameCount) + " frames from " + str(source))

    result = {}
    result['framesProcessed'] = frameCount
    result['logPath'] = logPath
    result['outputPath'] = output
    return result
