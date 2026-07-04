"""EasyOCR wrapper specialized for Indian plates - IMPROVED."""
import cv2
import numpy as np
import easyocr
import config
from utils import clean_plate_text, correct_common_ocr_errors


class PlateOCR:
    def __init__(self):
        print("[INFO] Loading EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=config.USE_GPU)
        self.allowlist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        print("[INFO] EasyOCR ready.")

    def _variants(self, roi):
        """Multiple processed versions of the plate."""
        out = []
        if roi is None or roi.size == 0:
            return out
        h, w = roi.shape[:2]
        if w < 300:
            s = 300 / max(w, 1)
            roi = cv2.resize(roi, (int(w*s), int(h*s)), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        v1 = cv2.bilateralFilter(clahe.apply(gray), 11, 17, 17)
        out.append(v1)

        _, v2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out.append(v2)
        return out

    def _looks_like_plate(self, text):
        """Score how plate-like a text fragment is (filter junk)."""
        junk_words = ["IND", "NUMERIX", "EURO", "GOV", "WWW"]
        for j in junk_words:
            text = text.replace(j, "")
        return text

    def read(self, plate_roi):
        best_text, best_score = "", -1
        for img in self._variants(plate_roi):
            results = self.reader.readtext(
                img, detail=1, allowlist=self.allowlist, paragraph=False)
            if not results:
                continue

            # Keep only fragments that are reasonably large (real plate chars)
            # and merge them left-to-right
            frags = []
            heights = [abs(r[0][2][1] - r[0][0][1]) for r in results]
            max_h = max(heights) if heights else 0
            for r, h in zip(results, heights):
                # ignore tiny text (logos, "IND", borders)
                if max_h > 0 and h < 0.5 * max_h:
                    continue
                frags.append(r)

            if not frags:
                frags = results
            frags.sort(key=lambda r: r[0][0][0])
            text = "".join(r[1] for r in frags)
            confs = [r[2] for r in frags]
            avg = sum(confs) / len(confs) if confs else 0

            text = self._looks_like_plate(text)
            text = clean_plate_text(text)
            text = correct_common_ocr_errors(text)

            # score: prefer confident + plausible length (9-11)
            score = avg + (0.2 if 9 <= len(text) <= 11 else 0)
            if score > best_score and len(text) >= 6:
                best_score, best_text = score, text

        return best_text, max(best_score, 0)