import config
from clone_detector import check_clone
import time
import os
from collections import deque, Counter
import cv2
import config
from detector import PlateDetector
from ocr_engine import PlateOCR
from database import PlateLogger
from speed_tracker import SpeedTracker
from utils import validate_indian_plate, format_display_plate


class ALPR:
    def __init__(self):
        self.detector = PlateDetector()
        self.ocr = PlateOCR()
        self.logger = PlateLogger()
        self.tracker = SpeedTracker()
        self.frame_count = 0
        self.vote_buffer = deque(maxlen=config.VOTE_WINDOW)
        self.stable_plate = ""
        self.stable_state = ""
        self.stable_conf = 0.0

    def _update_vote(self, text, state, conf):
        if len(text) >= config.MIN_PLATE_LEN:
            self.vote_buffer.append((text, state, conf))
        if self.vote_buffer:
            texts = [v[0] for v in self.vote_buffer]
            best_text, _ = Counter(texts).most_common(1)[0]
            states = [v[1] for v in self.vote_buffer if v[0] == best_text]
            confs = [v[2] for v in self.vote_buffer if v[0] == best_text]
            self.stable_plate = best_text
            self.stable_state = Counter(states).most_common(1)[0][0] if states else ""
            self.stable_conf = max(confs) if confs else 0.0

    def process_frame(self, frame, draw=True):
        self.frame_count += 1
        annotated = frame.copy() if draw else frame
        detections = []
        boxes = self.detector.detect(frame)
        do_ocr = (self.frame_count % config.OCR_EVERY_N_FRAMES == 0)

        for (x1, y1, x2, y2, conf) in boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            speed = None
            if config.ENABLE_SPEED:
                speed = self.tracker.update((x1, y1, x2, y2))

            if do_ocr:
                text, ocr_conf = self.ocr.read(roi)
                valid, formatted, state = validate_indian_plate(text)
                if valid:
                    self._update_vote(formatted, state, ocr_conf)
                elif len(text) >= config.MIN_PLATE_LEN:
                    self._update_vote(text, "", ocr_conf)

            label = self.stable_plate if self.stable_plate else "Detecting..."

            if self.stable_plate:
                valid, _, _ = validate_indian_plate(self.stable_plate)
                if valid:
                    # ----- CLONE DETECTION -----
                    is_clone, clone_reason = check_clone(
                        self.stable_plate, config.CAMERA_LOCATION)

                    saved = self.logger.log(
                        self.stable_plate, self.stable_state,
                        self.stable_conf, speed=speed,
                        location=config.CAMERA_LOCATION,
                        is_clone=is_clone)

                    if saved:
                        fname = os.path.join(
                            config.CAPTURE_DIR,
                            f"{self.stable_plate}_{int(time.time())}.jpg")
                        cv2.imwrite(fname, frame[max(0, y1-20):y2+20,
                                                 max(0, x1-20):x2+20])
                        if is_clone:
                            print(f"[ALERT] CLONE DETECTED: {self.stable_plate} "
                                  f"-> {clone_reason}")

                    detections.append({
                        "plate": self.stable_plate,
                        "state": self.stable_state,
                        "conf": self.stable_conf,
                        "speed": speed,
                        "is_clone": is_clone,
                        "box": (x1, y1, x2, y2)})
            if draw:
                color = (0, 255, 0) if self.stable_plate else (0, 165, 255)
                disp = format_display_plate(label)

                if speed is not None and speed > 1:
                    disp = f"{disp}  {speed:.0f} km/h"
                    if speed > config.SPEED_LIMIT:
                        color = (0, 0, 255)

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(disp, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(annotated, (x1, y1-th-10), (x1+tw+6, y1), color, -1)
                cv2.putText(annotated, disp, (x1+3, y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                                # Clone alert banner
                if self.stable_plate:
                    _valid, _, _ = validate_indian_plate(self.stable_plate)
                    if _valid:
                        _is_clone, _ = check_clone(self.stable_plate,
                                                   config.CAMERA_LOCATION)
                        if _is_clone:
                            cv2.rectangle(annotated, (x1, y1), (x2, y2),
                                          (0, 0, 255), 4)
                            cv2.putText(annotated, "CLONE ALERT!",
                                        (x1, y2 + 25),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                        (0, 0, 255), 2)

        if config.ENABLE_SPEED:
            self.tracker.cleanup()
        return annotated, detections