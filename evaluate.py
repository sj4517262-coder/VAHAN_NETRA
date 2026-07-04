"""
ALPR Evaluation Script - measures recognition accuracy.
Run: python evaluate.py
"""
import os
import csv
import cv2
from collections import Counter

from detector import PlateDetector
from ocr_engine import PlateOCR
from utils import validate_indian_plate

EVAL_DIR = "eval_data"
IMAGES_DIR = os.path.join(EVAL_DIR, "images")
LABELS_CSV = os.path.join(EVAL_DIR, "labels.csv")


def levenshtein(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    return dp[m][n]


def char_confusions(truth, pred):
    return [(t, p) for t, p in zip(truth, pred) if t != p]


def main():
    if not os.path.exists(LABELS_CSV):
        print(f"[ERROR] {LABELS_CSV} not found. Create it first!")
        return

    print("[INFO] Loading models...")
    detector = PlateDetector()
    ocr = PlateOCR()
    print("[INFO] Models ready.\n")

    samples = []
    with open(LABELS_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append((row["filename"].strip(),
                            row["plate"].strip().upper()))

    total = len(samples)
    if total == 0:
        print("[ERROR] No samples in labels.csv")
        return

    exact_correct = 0
    total_chars = 0
    total_edits = 0
    valid_format = 0
    all_confusions = Counter()
    results = []

    print("=" * 70)
    print(f"{'FILE':<18}{'TRUTH':<13}{'PREDICTED':<13}{'RESULT':<10}")
    print("=" * 70)

    for fname, truth in samples:
        path = os.path.join(IMAGES_DIR, fname)
        img = cv2.imread(path)
        if img is None:
            print(f"{fname:<18}  [could not load image - check filename]")
            continue

        boxes = detector.detect(img)
        pred = ""
        if boxes:
            boxes.sort(key=lambda b: b[4], reverse=True)
            x1, y1, x2, y2, _ = boxes[0]
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(img.shape[1], x2)
            y2 = min(img.shape[0], y2)
            # crop 5% inward to skip plate border/logos
            bw, bh = x2 - x1, y2 - y1
            mx, my = int(bw * 0.03), int(bh * 0.08)
            roi = img[y1+my:y2-my, x1+mx:x2-mx]
            if roi.size == 0:
                roi = img[y1:y2, x1:x2]
            pred, _ = ocr.read(roi)
        else:
            pred, _ = ocr.read(img)

        pred = pred.upper()

        is_exact = (pred == truth)
        if is_exact:
            exact_correct += 1

        edits = levenshtein(truth, pred)
        total_edits += edits
        total_chars += len(truth)

        valid, _, _ = validate_indian_plate(pred)
        if valid:
            valid_format += 1

        for c in char_confusions(truth, pred):
            all_confusions[c] += 1

        result = "PERFECT" if is_exact else f"{edits} err"
        shown = pred if pred else "(none)"
        print(f"{fname:<18}{truth:<13}{shown:<13}{result:<10}")
        results.append((fname, truth, pred, edits, is_exact))

    plate_acc = exact_correct / total * 100
    cer = total_edits / total_chars * 100 if total_chars else 0
    char_acc = 100 - cer
    format_rate = valid_format / total * 100

    print("=" * 70)
    print("\n" + "=" * 70)
    print("                    EVALUATION RESULTS")
    print("=" * 70)
    print(f"  Total test plates         : {total}")
    print(f"  Perfectly read plates     : {exact_correct}")
    print(f"  Plate-Level Accuracy      : {plate_acc:.1f}%")
    print(f"  Character Accuracy        : {char_acc:.1f}%")
    print(f"  Character Error Rate (CER): {cer:.1f}%")
    print(f"  Valid Indian Format Rate  : {format_rate:.1f}%")
    print("=" * 70)

    if all_confusions:
        print("\n  TOP CHARACTER CONFUSIONS (truth -> predicted):")
        for (t, p), cnt in all_confusions.most_common(8):
            print(f"     '{t}' misread as '{p}'  ->  {cnt} time(s)")
    print("=" * 70)

    out_csv = os.path.join(EVAL_DIR, "eval_results.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "truth", "predicted", "edit_distance", "exact_match"])
        w.writerows(results)
    print(f"\n[INFO] Detailed results saved to {out_csv}")


if __name__ == "__main__":
    main()