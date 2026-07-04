"""Simple plate tracker + speed estimator (single camera, approximate)."""
import time
import math
import config


class SpeedTracker:
    def __init__(self):
        # id -> {center, last_time, speed, plate}
        self.tracks = {}
        self.next_id = 0

    @staticmethod
    def _center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def _dist(p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def update(self, box, plate_text=""):
        """
        Feed one plate box. Returns estimated speed (km/h) or None
        (None means we just started tracking, no speed yet).
        """
        center = self._center(box)
        now = time.time()

        # 1) Find the closest existing track to this detection
        best_id, best_dist = None, config.MAX_TRACK_DISTANCE
        for tid, data in self.tracks.items():
            d = self._dist(center, data["center"])
            if d < best_dist:
                best_dist, best_id = d, tid

        # 2) No nearby track -> this is a NEW object
        if best_id is None:
            self.tracks[self.next_id] = {
                "center": center,
                "last_time": now,
                "speed": 0.0,
                "plate": plate_text,
            }
            self.next_id += 1
            return None

        # 3) Update the matched track and compute speed
        data = self.tracks[best_id]
        dt = now - data["last_time"]
        pixel_dist = self._dist(center, data["center"])

        # ignore tiny jitter
        if dt <= 0 or pixel_dist < config.MIN_MOVE_PIXELS:
            data["center"] = center
            data["last_time"] = now
            if plate_text:
                data["plate"] = plate_text
            return round(data["speed"], 1) if data["speed"] > 0 else None

        meters = pixel_dist * config.METERS_PER_PIXEL
        speed_kmh = (meters / dt) * 3.6  # m/s -> km/h

        # smooth: blend with previous reading to reduce jumpiness
        if data["speed"] > 0:
            speed_kmh = 0.6 * data["speed"] + 0.4 * speed_kmh

        data["center"] = center
        data["last_time"] = now
        data["speed"] = speed_kmh
        if plate_text:
            data["plate"] = plate_text

        return round(speed_kmh, 1)

    def cleanup(self):
        """Remove tracks not seen for a while."""
        now = time.time()
        dead = [tid for tid, d in self.tracks.items()
                if now - d["last_time"] > config.TRACK_MAX_AGE]
        for tid in dead:
            del self.tracks[tid]