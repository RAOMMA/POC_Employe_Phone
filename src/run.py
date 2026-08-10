import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helpers.videoHelper import runDetectionOnVideo


def parseArgs():
    p = argparse.ArgumentParser(description="Mobile phone usage detection POC")
    p.add_argument("--source", default="0", help="Video source: webcam index (e.g. 0) or path to a video file")
    p.add_argument("--output", default=None, help="Optional path to write an annotated output video (e.g. logs/annotated.mp4)")
    p.add_argument("--model", default="yolov8n.pt", help="YOLOv8 weights to use (yolov8n.pt / yolov8s.pt / yolov8m.pt ...)")
    p.add_argument("--no-preview", action="store_true", help="Disable the live cv2 preview window (useful on headless servers)")
    p.add_argument("--dwell-frames", type=int, default=5, help="Consecutive frames a phone must stay near a person before logging usage")
    return p.parse_args()


def main():
    args = parseArgs()
    source = int(args.source) if args.source.isdigit() else args.source

    print("running... press 'q' in the preview window to stop (or Ctrl+C in terminal)")
    try:
        result = runDetectionOnVideo(source=source, output=args.output, modelPath=args.model,
                                      dwellFrames=args.dwell_frames, showPreview=not args.no_preview)
    except Exception as error:
        print("ERROR: " + str(error), file=sys.stderr)
        sys.exit(1)

    summary = "done. processed " + str(result['framesProcessed']) + " frames. detection log: " + result['logPath']
    if result['outputPath']:
        summary += " | annotated video: " + str(result['outputPath'])
    print(summary)


if __name__ == "__main__":
    main()
