"""
Flask web dashboard to view detected plates (with speed).
    python dashboard.py
Then open http://127.0.0.1:5000
"""
from flask import Flask, render_template, send_from_directory
import os
import config
from database import PlateLogger

app = Flask(__name__)


@app.route("/")
def index():
    rows = PlateLogger.fetch_all(limit=300)
    # rows = (plate, state, confidence, speed, timestamp, image_path)
    records = []
    over_speed_count = 0
    for r in rows:
        speed = r[3]
        is_over = speed is not None and speed > config.SPEED_LIMIT
        if is_over:
            over_speed_count += 1
        records.append({
            "plate": r[0],
            "state": r[1],
            "conf": r[2],
            "speed": speed,
            "time": r[4],
            "image": os.path.basename(r[5]) if r[5] else "",
            "over_speed": is_over,
        })
    return render_template(
        "dashboard.html",
        records=records,
        total=len(records),
        over_speed=over_speed_count,
        limit=config.SPEED_LIMIT,
    )


@app.route("/captures/<path:fname>")
def captures(fname):
    return send_from_directory(config.CAPTURE_DIR, fname)


if __name__ == "__main__":
    app.run(debug=True, port=5000)