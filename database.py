"""SQLite logging of detected plates (with speed + location + clone flag)."""
import sqlite3
import time
from datetime import datetime
import config


def init_db():
    conn = sqlite3.connect(config.DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT NOT NULL,
            state TEXT,
            confidence REAL,
            speed REAL,
            location TEXT,
            is_clone INTEGER DEFAULT 0,
            timestamp TEXT NOT NULL,
            image_path TEXT
        )
    """)
    # Safe upgrades for old databases
    for col, coltype in [("speed", "REAL"),
                         ("location", "TEXT"),
                         ("is_clone", "INTEGER DEFAULT 0")]:
        try:
            c.execute(f"ALTER TABLE detections ADD COLUMN {col} {coltype}")
        except sqlite3.OperationalError:
            pass
    conn.commit()
    conn.close()


class PlateLogger:
    def __init__(self):
        init_db()
        self._last_saved = {}

    def log(self, plate, state, confidence, speed=None,
            location="", is_clone=False, image_path=""):
        now = time.time()
        last = self._last_saved.get(plate, 0)
        if now - last < config.SAVE_COOLDOWN_SEC:
            return False
        self._last_saved[plate] = now

        conn = sqlite3.connect(config.DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO detections "
            "(plate, state, confidence, speed, location, is_clone, timestamp, image_path) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (plate, state, round(confidence, 3),
             round(speed, 1) if speed else None,
             location, 1 if is_clone else 0,
             datetime.now().strftime("%Y-%m-%d %H:%M:%S"), image_path)
        )
        conn.commit()
        conn.close()
        return True

    @staticmethod
    def get_recent_by_plate(plate, limit=5):
        """Get recent detections of a specific plate (for clone check)."""
        conn = sqlite3.connect(config.DB_PATH)
        c = conn.cursor()
        c.execute(
            "SELECT plate, location, timestamp FROM detections "
            "WHERE plate = ? ORDER BY id DESC LIMIT ?", (plate, limit))
        rows = c.fetchall()
        conn.close()
        return rows

    @staticmethod
    def fetch_all(limit=200):
        conn = sqlite3.connect(config.DB_PATH)
        c = conn.cursor()
        c.execute("SELECT plate, state, confidence, speed, location, is_clone, "
                  "timestamp, image_path FROM detections ORDER BY id DESC LIMIT ?",
                  (limit,))
        rows = c.fetchall()
        conn.close()
        return rows