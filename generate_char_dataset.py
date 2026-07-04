"""
Generate a character dataset (A-Z, 0-9) using fonts.
Creates training images for the CNN OCR.
Run: python generate_char_dataset.py
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "char_dataset"
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
IMG_SIZE = 32
SAMPLES_PER_CHAR = 200  # variations per character

# Try common system fonts (Windows)
FONT_PATHS = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/verdana.ttf",
]


def make_char_image(char, font, size=IMG_SIZE):
    """Render a character with random variations."""
    img = Image.new("L", (size, size), color=0)
    draw = ImageDraw.Draw(img)

    # random font size
    fsize = np.random.randint(int(size*0.6), int(size*0.9))
    try:
        f = ImageFont.truetype(font, fsize)
    except Exception:
        f = ImageFont.load_default()

    # center the character
    bbox = draw.textbbox((0, 0), char, font=f)
    w, h = bbox[2]-bbox[0], bbox[3]-bbox[1]
    x = (size - w)//2 - bbox[0] + np.random.randint(-2, 3)
    y = (size - h)//2 - bbox[1] + np.random.randint(-2, 3)
    draw.text((x, y), char, fill=255, font=f)

    arr = np.array(img)

    # random augmentations
    # rotation
    angle = np.random.randint(-12, 13)
    M = cv2.getRotationMatrix2D((size/2, size/2), angle, 1.0)
    arr = cv2.warpAffine(arr, M, (size, size))
    # noise
    if np.random.rand() < 0.5:
        noise = np.random.randint(0, 40, arr.shape, dtype=np.uint8)
        arr = cv2.add(arr, noise)
    # blur
    if np.random.rand() < 0.3:
        arr = cv2.GaussianBlur(arr, (3, 3), 0)

    return arr


def main():
    fonts = [f for f in FONT_PATHS if os.path.exists(f)]
    if not fonts:
        print("[WARN] No system fonts found, using default.")
        fonts = [None]

    print(f"[INFO] Using {len(fonts)} fonts.")
    os.makedirs(OUT_DIR, exist_ok=True)

    for char in CHARS:
        # folder name: use 'digit_5' or 'letter_A' to avoid case issues
        folder = os.path.join(OUT_DIR, char)
        os.makedirs(folder, exist_ok=True)
        for i in range(SAMPLES_PER_CHAR):
            font = np.random.choice(fonts)
            img = make_char_image(char, font)
            cv2.imwrite(os.path.join(folder, f"{char}_{i}.png"), img)
        print(f"  Generated {SAMPLES_PER_CHAR} images for '{char}'")

    print(f"\n[INFO] Dataset saved in '{OUT_DIR}/' "
          f"({len(CHARS)*SAMPLES_PER_CHAR} images total)")


if __name__ == "__main__":
    main()