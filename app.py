"""
Indian ALPR - Streamlit Web App
Run locally: streamlit run app.py
Deploy on Hugging Face Spaces for a public link.
"""
import streamlit as st
import cv2
import numpy as np
from PIL import Image

from detector import PlateDetector
from ocr_engine import PlateOCR
from utils import validate_indian_plate, format_display_plate

# ---------- Page config ----------
st.set_page_config(page_title="Indian ALPR System",
                   page_icon="🚗", layout="wide")

# ---------- Load models (cached so they load once) ----------
@st.cache_resource
def load_models():
    detector = PlateDetector()
    ocr = PlateOCR()
    return detector, ocr

# ---------- Header ----------
st.title("🚗 Indian Automatic License Plate Recognition")
st.markdown("Upload an image of a vehicle to detect and read the Indian number plate.")
st.markdown("---")

# ---------- Sidebar info ----------
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This system uses:
    - **YOLOv8** (custom-trained, 99.4% mAP) for plate detection
    - **EasyOCR** for character recognition
    - **Indian plate validation** & error correction
    """)
    st.write("**Detects:** Standard Indian plates (e.g. MH12AB1234)")
    st.markdown("---")
    st.caption("Built by [Your Name]")

# ---------- Main ----------
detector, ocr = load_models()

uploaded = st.file_uploader("📤 Upload a vehicle image",
                            type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # read image
    image = Image.open(uploaded).convert("RGB")
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Uploaded Image")
        st.image(image, use_column_width=True)

    # detect
    with st.spinner("🔍 Detecting plate..."):
        boxes = detector.detect(img)

    annotated = img.copy()
    detections = []

    for (x1, y1, x2, y2, conf) in boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(img.shape[1], x2)
        y2 = min(img.shape[0], y2)
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        text, ocr_conf = ocr.read(roi)
        valid, formatted, state = validate_indian_plate(text)
        display = format_display_plate(formatted) if valid else text

        # draw
        color = (0, 255, 0) if valid else (0, 165, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(annotated, display, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        detections.append({
            "plate": display,
            "valid": valid,
            "state": state,
            "det_conf": conf,
            "ocr_conf": ocr_conf,
        })

    with col2:
        st.subheader("✅ Detection Result")
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, use_column_width=True)

    # results
    st.markdown("---")
    if detections:
        st.subheader("📋 Detected Plates")
        for i, d in enumerate(detections, 1):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Plate", d["plate"])
            c2.metric("State", d["state"] if d["state"] else "—")
            c3.metric("Detection Conf.", f"{d['det_conf']*100:.0f}%")
            c4.metric("Valid Format", "✅ Yes" if d["valid"] else "⚠️ Check")
    else:
        st.warning("No plate detected. Try a clearer image.")

else:
    st.info("👆 Upload an image to get started!")
    st.markdown("### 💡 Tips for best results:")
    st.markdown("""
    - Use a clear, well-lit image
    - Plate should be clearly visible
    - Front or rear view of the vehicle works best
    """)