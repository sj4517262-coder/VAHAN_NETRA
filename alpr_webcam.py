import time
import cv2
import config
from alpr_core import ALPR

def main():
    alpr = ALPR()
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Change CAMERA_INDEX in config.py")
        return
    print("[INFO] Running. q=quit  s=save  c=clear")
    fps, fcount, t0 = 0.0, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, dets = alpr.process_frame(frame, draw=True)
        fcount += 1
        if fcount % 10 == 0:
            now = time.time(); fps = 10/(now-t0); t0 = now
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        mode = "PLATE MODEL" if alpr.detector.is_plate_model else "VEHICLE+CV FALLBACK"
        cv2.putText(annotated, mode, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,0), 2)
        cv2.imshow("Indian ALPR", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            fn = f"captures/manual_{int(time.time())}.jpg"
            cv2.imwrite(fn, annotated); print(f"[INFO] Saved {fn}")
        elif key == ord('c'):
            alpr.vote_buffer.clear(); alpr.stable_plate = ""; print("[INFO] Cleared.")
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
