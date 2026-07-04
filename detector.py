import os
from ultralytics import YOLO
import config
from utils import find_plate_in_vehicle

class PlateDetector:
    def __init__(self):
        self.device = 0 if config.USE_GPU else 'cpu'
        if os.path.exists(config.PLATE_MODEL_PATH):
            print(f"[INFO] Loaded plate model: {config.PLATE_MODEL_PATH}")
            self.model = YOLO(config.PLATE_MODEL_PATH)
            self.is_plate_model = True
        else:
            print(f"[WARN] No plate model. Using vehicle model + CV fallback.")
            self.model = YOLO(config.VEHICLE_MODEL_PATH)
            self.is_plate_model = False

    def detect(self, frame):
        plate_boxes = []
        if self.is_plate_model:
            res = self.model(frame, conf=config.PLATE_CONF, device=self.device, verbose=False)[0]
            if res.boxes is not None:
                for b in res.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    plate_boxes.append((x1, y1, x2, y2, float(b.conf[0])))
            return plate_boxes
        res = self.model(frame, conf=config.VEHICLE_CONF, device=self.device, verbose=False)[0]
        if res.boxes is None:
            return plate_boxes
        H, W = frame.shape[:2]
        for b in res.boxes:
            cls_id = int(b.cls[0])
            if cls_id not in config.VEHICLE_CLASSES:
                continue
            vx1, vy1, vx2, vy2 = map(int, b.xyxy[0])
            vx1, vy1 = max(0, vx1), max(0, vy1)
            vx2, vy2 = min(W, vx2), min(H, vy2)
            vroi = frame[vy1:vy2, vx1:vx2]
            for (cx, cy, cw, ch) in find_plate_in_vehicle(vroi):
                px1 = vx1 + cx; py1 = vy1 + cy
                plate_boxes.append((px1, py1, px1+cw, py1+ch, float(b.conf[0])))
        return plate_boxes
