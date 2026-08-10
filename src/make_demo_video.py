import cv2
import numpy as np

outPath = "sample_data/synthetic_smoketest.mp4"
w, h, fps, seconds = 640, 480, 20, 6


def main():
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(outPath, fourcc, fps, (w, h))
    nFrames = fps * seconds

    for i in range(nFrames):
        frame = np.full((h, w, 3), 230, dtype=np.uint8)
        cv2.putText(frame, "SYNTHETIC SMOKETEST - not for demo submission",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        # simple moving "person" silhouette
        cx = 320
        cv2.rectangle(frame, (cx - 60, 120), (cx + 60, 400), (120, 120, 120), -1)
        cv2.circle(frame, (cx, 90), 40, (150, 150, 150), -1)
        writer.write(frame)

    writer.release()
    print("wrote " + outPath + " (" + str(nFrames) + " frames). this is a placeholder for pipeline smoke-testing only.")


if __name__ == "__main__":
    main()
