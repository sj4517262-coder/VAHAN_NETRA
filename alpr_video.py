import sys
import cv2
from alpr_core import ALPR


def main():
    if len(sys.argv) < 2:
        print("Usage: python alpr_video.py <video_path>")
        return

    video_path = sys.argv[1]

    print("[INFO] Loading ALPR...")
    alpr = ALPR()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 25

    output_width = 1280
    output_height = 720

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        "output_annotated.mp4",
        fourcc,
        fps,
        (output_width, output_height)
    )

    frame_count = 0
    last_annotated = None

    print("[INFO] Processing video... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, (output_width, output_height))

        frame_count += 1

        # Run ALPR every 3rd frame
        if frame_count % 3 == 0:
            try:
                annotated, _ = alpr.process_frame(frame, draw=True)
                last_annotated = annotated
            except Exception as e:
                print(f"[ERROR] {e}")
                annotated = frame
        else:
            annotated = last_annotated if last_annotated is not None else frame

        out.write(annotated)

        cv2.imshow("ALPR Video", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("\n[INFO] Finished.")
    print("[INFO] Output saved as output_annotated.mp4")


if __name__ == "__main__":
    main()