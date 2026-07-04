"""
Multi-Camera ALPR System (laptop + phone).
Run: python multi_camera.py
Press 'q' in a window to stop that camera.
"""
import threading
import time
import cv2

import config
from alpr_core import ALPR


class CameraWorker(threading.Thread):
    def __init__(self, cam_id, location, source):
        super().__init__(daemon=True)
        self.cam_id = cam_id
        self.location = location
        self.source = source
        self.running = True
        self.alpr = ALPR()
        # Force this camera's ALPR to always use ITS location
        self.alpr.camera_location = location

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"[ERROR] {self.cam_id}: cannot open '{self.source}'")
            print(f"        (Check WiFi / URL / camera index)")
            return

        print(f"[INFO] {self.cam_id} ({self.location}) started.")
        window = f"{self.cam_id} - {self.location}"

        while self.running:
            ok, frame = cap.read()
            if not ok:
                if isinstance(self.source, str) and self.source.endswith(".mp4"):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print(f"[WARN] {self.cam_id}: frame read failed")
                    time.sleep(0.1)
                    continue

            annotated, dets = self.alpr.process_frame(frame, draw=True)

            cv2.putText(annotated, f"{self.cam_id} | {self.location}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)

            cv2.imshow(window, annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False

        cap.release()
        cv2.destroyWindow(window)
        print(f"[INFO] {self.cam_id} stopped.")


def main():
    print("=" * 60)
    print("   MULTI-CAMERA ALPR SYSTEM")
    print("=" * 60)
    for cam in config.CAMERAS:
        print(f"   {cam['id']} -> {cam['location']} (source: {cam['source']})")
    print("=" * 60)

    workers = []
    for cam in config.CAMERAS:
        w = CameraWorker(cam["id"], cam["location"], cam["source"])
        w.start()
        workers.append(w)
        time.sleep(3)  # stagger startup

    try:
        while any(w.running for w in workers):
            time.sleep(0.5)
    except KeyboardInterrupt:
        for w in workers:
            w.running = False

    print("\n[INFO] All cameras stopped.")


if __name__ == "__main__":
    main()