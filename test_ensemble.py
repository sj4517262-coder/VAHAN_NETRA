"""Compare EasyOCR vs CNN vs Ensemble on eval set."""
import os
import csv
import cv2
from detector import PlateDetector
from ocr_engine import PlateOCR
from cnn_ocr_engine import CNNPlateOCR
from ensemble_ocr import EnsembleOCR
from utils import clean_plate_text, correct_common_ocr_errors

IMAGES_DIR = os.path.join("eval_data", "images")
LABELS = os.path.join("eval_data", "labels.csv")


def clean(t):
    return correct_common_ocr_errors(clean_plate_text(t))


def main():
    det = PlateDetector()
    easy = PlateOCR()
    cnn = CNNPlateOCR()
    ens = EnsembleOCR()

    samples = []
    with open(LABELS) as f:
        for row in csv.DictReader(f):
            samples.append((row["filename"].strip(),
                            row["plate"].strip().upper()))

    e_ok = c_ok = ens_ok = 0
    print("="*75)
    print(f"{'TRUTH':<12}{'EASYOCR':<12}{'CNN':<12}{'ENSEMBLE':<12}")
    print("="*75)

    for fname, truth in samples:
        img = cv2.imread(os.path.join(IMAGES_DIR, fname))
        if img is None:
            continue
        boxes = det.detect(img)
        if not boxes:
            continue
        boxes.sort(key=lambda b: b[4], reverse=True)
        x1, y1, x2, y2, _ = boxes[0]
        roi = img[max(0,y1):y2, max(0,x1):x2]

        e = clean(easy.read(roi)[0])
        c = clean(cnn.read(roi)[0])
        en = ens.read(roi)[0]

        if e == truth: e_ok += 1
        if c == truth: c_ok += 1
        if en == truth: ens_ok += 1

        print(f"{truth:<12}{e:<12}{c:<12}{en:<12}")

    n = len(samples)
    print("="*75)
    print(f"EasyOCR : {e_ok}/{n} = {e_ok/n*100:.1f}%")
    print(f"CNN     : {c_ok}/{n} = {c_ok/n*100:.1f}%")
    print(f"Ensemble: {ens_ok}/{n} = {ens_ok/n*100:.1f}%")
    print("="*75)


if __name__ == "__main__":
    main()