"""Debug: shows detection + OCR on each eval image visually."""
import os
import cv2
from detector import PlateDetector
from ocr_engine import PlateOCR

IMAGES_DIR = os.path.join("eval_data", "images")

def main():
    detector = PlateDetector()
    ocr = PlateOCR()

    files = sorted(os.listdir(IMAGES_DIR))
    for fname in files:
        path = os.path.join(IMAGES_DIR, fname)
        img = cv2.imread(path)
        if img is None:
            print(f"{fname}: cannot load")
            continue

        boxes = detector.detect(img)
        print(f"\n{fname}: found {len(boxes)} plate box(es)")

        disp = img.copy()
        for i, (x1, y1, x2, y2, conf) in enumerate(boxes):
            x1, y1 = max(0, x1), max(0, y1)
            roi = img[y1:y2, x1:x2]
            text, c = ocr.read(roi)
            print(f"   box{i}: conf={conf:.2f}  read='{text}'")
            cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(disp, text, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # show the image (press any key for next)
        cv2.imshow(f"{fname}", disp)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()