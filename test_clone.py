"""Quick test of cloning logic with simulated data."""
import time
from database import PlateLogger
from clone_detector import check_clone
import config

logger = PlateLogger()

# Simulate: plate seen at Gate-A now
plate = "MH20BY3665"
print(f"1) Logging {plate} at Gate-A...")
logger.log(plate, "MH", 0.9, location="Gate-A")

time.sleep(1)

# Now the SAME plate appears at Gate-B (Mumbai, far away)
print(f"2) Same plate {plate} now appears at Gate-B...")
is_clone, reason = check_clone(plate, "Gate-B")

print("\n" + "="*50)
if is_clone:
    print(f"🚨 CLONE DETECTED!")
    print(f"   Reason: {reason}")
else:
    print("✅ No clone detected.")
print("="*50)