import os
import time
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from config import MODEL_PATH, MODEL_URL, MODEL_DIR, MIN_CONFIDENCE, GESTURE_COOLDOWN_SEC, GESTURE_MAP


class GestureEngine:
    """
    Wraps MediaPipe's pre-trained GestureRecognizer.
    Handles model download, inference, and cooldown logic so that
    a gesture fires at most once per GESTURE_COOLDOWN_SEC seconds.
    """

    def __init__(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        if not os.path.exists(MODEL_PATH):
            print("Downloading gesture model (~10 MB) — one-time setup...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("Model ready.")

        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)
        self._last_trigger_time = 0.0
        self._last_gesture = ""

    def process(self, rgb_frame):
        """
        Args:
            rgb_frame: uint8 numpy array in RGB format (H x W x 3)

        Returns:
            action (str | None): action key if a gesture should fire this frame
            display_info (dict): gesture name, confidence, landmarks for the UI
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._recognizer.recognize(mp_image)

        display_info = {"gesture": None, "confidence": 0.0, "landmarks": None}

        if not result.gestures:
            return None, display_info

        top = result.gestures[0][0]
        gesture_name = top.category_name
        confidence = top.score
        landmarks = result.hand_landmarks[0] if result.hand_landmarks else None

        display_info = {
            "gesture": gesture_name,
            "confidence": confidence,
            "landmarks": landmarks,
        }

        if gesture_name == "None" or confidence < MIN_CONFIDENCE:
            return None, display_info

        # Fire the action only once per cooldown window (or on gesture change)
        now = time.monotonic()
        if (gesture_name != self._last_gesture or
                now - self._last_trigger_time >= GESTURE_COOLDOWN_SEC):
            self._last_gesture = gesture_name
            self._last_trigger_time = now
            return GESTURE_MAP.get(gesture_name), display_info

        return None, display_info

    def close(self):
        self._recognizer.close()