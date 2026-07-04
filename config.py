import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PLATE_MODEL_PATH = os.path.join(BASE_DIR, "license_plate_detector.pt")
VEHICLE_MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

PLATE_CONF = 0.30
VEHICLE_CONF = 0.40
VEHICLE_CLASSES = (2, 3, 5, 7)
USE_GPU = False

CAMERA_INDEX = "http://192.168.29.3:8080/video"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

OCR_EVERY_N_FRAMES = 5
VOTE_WINDOW = 15
MIN_PLATE_LEN = 6
SAVE_COOLDOWN_SEC = 5

CAPTURE_DIR = os.path.join(BASE_DIR, "captures")
DB_PATH = os.path.join(BASE_DIR, "plates_db.sqlite")

os.makedirs(CAPTURE_DIR, exist_ok=True)

# ---------------- Speed Estimation ----------------
ENABLE_SPEED = True

# Calibration: how many real-world METERS one PIXEL represents.
# You MUST calibrate this for your setup (see calibrate.py in Step 6).
METERS_PER_PIXEL = 0.05

# A plate moving more than this many pixels between frames
# is treated as a DIFFERENT object (not the same plate).
MAX_TRACK_DISTANCE = 200

# How long (seconds) to keep a track alive after last seen.
TRACK_MAX_AGE = 2.0

# Need at least this much movement (pixels) to bother computing speed
# (prevents huge fake speeds from tiny jitter).
MIN_MOVE_PIXELS = 3

# Speed limit for the red "over-speed" alert (km/h)
SPEED_LIMIT = 60

# ---------------- Multi-Camera Setup ----------------
# Define all your cameras here.
# "source" can be:
#    0, 1, 2...        -> USB webcam index
#    "video.mp4"       -> a video file
#    "http://ip:port/video" -> IP/phone camera stream
CAMERAS = [
    {"id": "CAM-1", "location": "Gate-A", "source": 0},
    {"id": "CAM-2", "location": "Gate-B", 
     "source": "http://192.168.29.3:8080/video"},
]
# ---------------- Cloning Detection ----------------
# This camera's location name (change per camera/location)
CAMERA_LOCATION = "Gate-A"

# Approx GPS-ish coordinates of this location (for distance calc)
# (You can use fake coordinates for demo, e.g. two campus gates)
LOCATION_COORDS = {
    "Gate-A": (28.6139, 77.2090),   # example: Delhi
    "Gate-B": (19.0760, 72.8777),   # example: Mumbai
    "Gate-C": (12.9716, 77.5946),   # example: Bangalore
}

# Max realistic vehicle speed (km/h) for clone logic
MAX_REALISTIC_SPEED_KMH = 150

# Minimum time (seconds) between same-location detections to consider
CLONE_MIN_GAP_SEC = 5