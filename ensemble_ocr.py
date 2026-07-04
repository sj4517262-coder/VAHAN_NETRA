"""
Ensemble OCR: combines EasyOCR + custom CNN.
EasyOCR-primary strategy: trust EasyOCR, use CNN as backup.
"""
from ocr_engine import PlateOCR
from cnn_ocr_engine import CNNPlateOCR
from utils import validate_indian_plate, clean_plate_text, correct_common_ocr_errors


class EnsembleOCR:
    def __init__(self):
        print("[INFO] Loading Ensemble OCR (EasyOCR + CNN)...")
        self.easy = PlateOCR()
        try:
            self.cnn = CNNPlateOCR()
            self.has_cnn = True
        except Exception as e:
            print(f"[WARN] CNN not loaded: {e}")
            self.has_cnn = False
        print("[INFO] Ensemble OCR ready.")

    def read(self, plate_roi):
        """Return best (text, confidence). EasyOCR-primary strategy."""
        # EasyOCR result (primary)
        e_text, e_conf = self.easy.read(plate_roi)
        e_text = correct_common_ocr_errors(clean_plate_text(e_text))
        e_valid, _, _ = validate_indian_plate(e_text)

        # CNN result (backup)
        c_text, c_conf = "", 0.0
        if self.has_cnn:
            c_text, c_conf = self.cnn.read(plate_roi)
            c_text = correct_common_ocr_errors(clean_plate_text(c_text))
        c_valid, _, _ = validate_indian_plate(c_text)

        # Strategy:
        # 1. If EasyOCR gives a valid-format plate -> trust it
        if e_valid:
            return e_text, e_conf
        # 2. If EasyOCR invalid but CNN valid -> use CNN
        if c_valid and not e_valid:
            return c_text, c_conf
        # 3. Otherwise -> prefer EasyOCR (non-empty)
        if e_text:
            return e_text, e_conf
        return c_text, c_conf