"""
CNN-based OCR engine using YOUR trained model.
Segments plate into characters, then classifies each with the CNN.
"""
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 32
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


class CNNPlateOCR:
    def __init__(self, model_path="cnn_ocr_model.h5"):
        print("[INFO] Loading CNN OCR model...")
        self.model = tf.keras.models.load_model(model_path)
        print("[INFO] CNN OCR ready.")

    def _preprocess(self, plate_img):
        """Convert plate to clean binary for segmentation."""
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY) \
            if len(plate_img.shape) == 3 else plate_img
        # upscale
        h, w = gray.shape[:2]
        if w < 300:
            s = 300 / max(w, 1)
            gray = cv2.resize(gray, (int(w*s), int(h*s)))
        # binary (white chars on black)
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return gray, binary

    def _segment_characters(self, binary):
        """Find individual character regions."""
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        H = binary.shape[0]
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            aspect = h / float(w) if w > 0 else 0
            # character filters: tall enough, right proportions
            if h > 0.4 * H and 0.8 < aspect < 8 and w > 3:
                boxes.append((x, y, w, h))
        # sort left to right
        boxes.sort(key=lambda b: b[0])
        return boxes

    def _predict_char(self, char_img):
        """Classify a single character image with the CNN."""
        img = cv2.resize(char_img, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0
        img = img.reshape(1, IMG_SIZE, IMG_SIZE, 1)
        pred = self.model.predict(img, verbose=0)
        idx = int(np.argmax(pred))
        conf = float(np.max(pred))
        return CHARS[idx], conf

    def read(self, plate_img):
        """Read the full plate. Returns (text, avg_confidence)."""
        if plate_img is None or plate_img.size == 0:
            return "", 0.0

        gray, binary = self._preprocess(plate_img)
        boxes = self._segment_characters(binary)

        if not boxes:
            return "", 0.0

        text = ""
        confs = []
        for (x, y, w, h) in boxes:
            # extract char (add small padding)
            pad = 2
            y1 = max(0, y - pad); y2 = min(binary.shape[0], y + h + pad)
            x1 = max(0, x - pad); x2 = min(binary.shape[1], x + w + pad)
            char_img = binary[y1:y2, x1:x2]
            if char_img.size == 0:
                continue
            ch, conf = self._predict_char(char_img)
            text += ch
            confs.append(conf)

        avg_conf = sum(confs) / len(confs) if confs else 0.0
        return text, avg_conf