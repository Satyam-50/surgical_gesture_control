import os

# Maps MediaPipe gesture names to application actions
GESTURE_MAP = {
    "Thumb_Up":    "next_scan",
    "Thumb_Down":  "prev_scan",
    "Pointing_Up": "zoom_in",
    "Victory":     "zoom_out",
    "Closed_Fist": "toggle_info",
    "Open_Palm":   "toggle_pause",
    "ILoveYou":    "reset_view",
}

# Human-readable labels for the HUD
GESTURE_GUIDE = {
    "Thumb Up":    "Next Scan",
    "Thumb Down":  "Prev Scan",
    "Pointing Up": "Zoom In",
    "Victory":     "Zoom Out",
    "Closed Fist": "Info Panel",
    "Open Palm":   "Pause",
    "ILoveYou":    "Reset View",
}

# Camera
CAMERA_INDEX = 0

# Model (auto-downloaded on first run)
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "gesture_recognizer.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
)

# Detection behaviour
MIN_CONFIDENCE = 0.75
GESTURE_COOLDOWN_SEC = 1.0   # prevents the same gesture from firing repeatedly
NUM_SCANS = 8                 # synthetic CT slices to generate