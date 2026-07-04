"""
Plate Cloning Detection.
Flags a plate as a possible clone if the SAME plate appears at a
DIFFERENT location within a time too short to physically travel there.
"""
import math
from datetime import datetime
import config
from database import PlateLogger


def haversine_km(coord1, coord2):
    """Distance in km between two (lat, lon) points."""
    R = 6371.0
    lat1, lon1 = math.radians(coord1[0]), math.radians(coord1[1])
    lat2, lon2 = math.radians(coord2[0]), math.radians(coord2[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def check_clone(plate, current_location):
    """
    Returns (is_clone, reason).
    Compares the current detection with recent history of this plate.
    """
    history = PlateLogger.get_recent_by_plate(plate, limit=5)
    if not history:
        return False, ""

    cur_coord = config.LOCATION_COORDS.get(current_location)
    if cur_coord is None:
        return False, ""

    now = datetime.now()

    for (_, prev_loc, prev_time_str) in history:
        if not prev_loc or prev_loc == current_location:
            continue  # same location = normal
        prev_coord = config.LOCATION_COORDS.get(prev_loc)
        if prev_coord is None:
            continue

        # time gap in hours
        try:
            prev_time = datetime.strptime(prev_time_str, "%Y-%m-%d %H:%M:%S")
        except Exception:
            continue
        time_gap_hr = (now - prev_time).total_seconds() / 3600.0
        if time_gap_hr <= 0:
            continue

        # distance between the two locations
        dist_km = haversine_km(cur_coord, prev_coord)

        # minimum time physically needed at max realistic speed
        min_time_needed_hr = dist_km / config.MAX_REALISTIC_SPEED_KMH

        # if it appeared faster than physically possible -> clone!
        if time_gap_hr < min_time_needed_hr:
            reason = (f"Seen at {prev_loc} ({dist_km:.0f} km away) "
                      f"{time_gap_hr*60:.0f} min ago — impossible travel!")
            return True, reason

    return False, ""