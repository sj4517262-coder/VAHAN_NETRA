"""Test CNN OCR on eval images and compare to EasyOCR."""
import os
import csv
import cv2
from detector import PlateDetector
from cnn_ocr_engine import CNNPlateOCR
from utils import clean_plate_text, correct_common_ocr_errors

IMAGES_DIR = os.path.join("eval_data", "images")
LABELS = os.path.join("eval_data", "labels.csv")


def main():
    detector = PlateDetector()
    cnn_ocr = CNNPlateOCR()

    samples = []
    with open(LABELS) as f:
        for row in csv.DictReader(f):
            samples.append((row["filename"].strip(),
                            row["plate"].strip().upper()))

    correct = 0
    print("="*60)
    print(f"{'FILE':<15}{'TRUTH':<13}{'CNN READ':<13}")
    print("="*60)

    for fname, truth in samples:
        img = cv2.imread(os.path.join(IMAGES_DIR, fname))
        if img is None:
            continue
        boxes = detector.detect(img)
        pred = ""
        if boxes:
            boxes.sort(key=lambda b: b[4], reverse=True)
            x1, y1, x2, y2, _ = boxes[0]
            roi = img[max(0,y1):y2, max(0,x1):x2]
            pred, _ = cnn_ocr.read(roi)
            pred = correct_common_ocr_errors(clean_plate_text(pred))

        mark = "OK" if pred == truth else ""
        if pred == truth:
            correct += 1
        print(f"{fname:<15}{truth:<13}{pred:<13}{mark}")

    print("="*60)
    print(f"CNN OCR Accuracy: {correct}/{len(samples)} = "
          f"{correct/len(samples)*100:.1f}%")


if __name__ == "__main__":
    main()