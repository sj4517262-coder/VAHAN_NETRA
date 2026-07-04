import re
import cv2

INDIAN_STATE_CODES = {
    'AP','AR','AS','BR','CG','CH','DD','DL','DN','GA','GJ','HP','HR','JH',
    'JK','KA','KL','LA','LD','MH','ML','MN','MP','MZ','NL','OD','OR','PB',
    'PY','RJ','SK','TN','TR','TS','UK','UP','WB','AN'
}

def clean_plate_text(text):
    return re.sub(r'[^A-Z0-9]', '', text.upper())

def correct_common_ocr_errors(text):
    """Fix OCR misreads using Indian plate position rules.
    Format: [2 letters][2 digits][1-3 letters][4 digits]
    Example: MH 12 AB 1234
    """
    digit_to_alpha = {'0': 'O', '1': 'I', '5': 'S', '8': 'B', '2': 'Z', '6': 'G'}
    alpha_to_digit = {'O': '0', 'I': '1', 'S': '5', 'B': '8', 'Z': '2',
                      'G': '6', 'Q': '0', 'D': '0', 'A': '4', 'H': '4'}

    chars = list(text)
    n = len(chars)
    if not (9 <= n <= 11):
        return text

    # Positions 0-1: must be LETTERS (state code, e.g. MH)
    for i in range(2):
        if chars[i].isdigit() and chars[i] in digit_to_alpha:
            chars[i] = digit_to_alpha[chars[i]]

    # Positions 2-3: must be DIGITS (RTO number, e.g. 12)  <-- THE FIX
    for i in range(2, 4):
        if i < n and chars[i].isalpha() and chars[i] in alpha_to_digit:
            chars[i] = alpha_to_digit[chars[i]]

    # Last 4 positions: must be DIGITS (e.g. 1234)
    for i in range(max(0, n - 4), n):
        if chars[i].isalpha() and chars[i] in alpha_to_digit:
            chars[i] = alpha_to_digit[chars[i]]

    return ''.join(chars)
def validate_indian_plate(text):
    text = clean_plate_text(text)
    text = correct_common_ocr_errors(text)
    std = r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$'
    bh = r'^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$'
    if re.match(std, text):
        state = text[:2] if text[:2] in INDIAN_STATE_CODES else ""
        return True, text, state
    if re.match(bh, text):
        return True, text, "BH"
    return False, text, ""

def format_display_plate(text):
    m = re.match(r'^([A-Z]{2})([0-9]{1,2})([A-Z]{1,3})([0-9]{4})$', text)
    if m:
        return f"{m.group(1)} {m.group(2)} {m.group(3)} {m.group(4)}"
    return text

def preprocess_plate_roi(roi):
    if roi is None or roi.size == 0:
        return roi
    h, w = roi.shape[:2]
    if w < 220:
        scale = 220 / max(w, 1)
        roi = cv2.resize(roi, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    return gray

def find_plate_in_vehicle(vehicle_roi):
    if vehicle_roi is None or vehicle_roi.size == 0:
        return []
    gray = cv2.cvtColor(vehicle_roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    vh, vw = vehicle_roi.shape[:2]
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h == 0:
            continue
        ar = w / float(h)
        area = w * h
        if 2.0 <= ar <= 6.0 and area > 0.01 * vw * vh and w > 60:
            candidates.append((x, y, w, h))
    candidates.sort(key=lambda b: b[2]*b[3], reverse=True)
    return candidates[:3]
