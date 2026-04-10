import cv2
import numpy as np
from config import GESTURE_GUIDE

# MediaPipe hand skeleton connections (21 keypoints)
_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (0, 9), (9, 10), (10, 11), (11, 12),      # middle
    (0, 13), (13, 14), (14, 15), (15, 16),    # ring
    (0, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (5, 9), (9, 13), (13, 17),                # palm arch
]


def draw_hand(frame: np.ndarray, landmarks):
    """Draw the hand skeleton over the camera frame."""
    if not landmarks:
        return
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for a, b in _HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 210, 0), 2)
    for pt in pts:
        cv2.circle(frame, pt, 5, (255, 255, 255), -1)
        cv2.circle(frame, pt, 5, (0, 200, 0), 1)


def draw_gesture_guide(frame: np.ndarray, x: int = 8, y: int = 62):
    """Render a semi-transparent gesture cheat-sheet on the camera panel."""
    items = list(GESTURE_GUIDE.items())
    box_h = len(items) * 22 + 30

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + 255, y + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "GESTURE GUIDE", (x + 8, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 210, 255), 1)

    for i, (gesture, action) in enumerate(items):
        cv2.putText(frame, f"{gesture}: {action}", (x + 8, y + 38 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1)


def draw_hud(frame: np.ndarray, display_info: dict, action_label: str, is_active: bool):
    """Top status bar + bottom action label across the full combined frame."""
    h, w = frame.shape[:2]
    gesture = display_info.get("gesture")
    confidence = display_info.get("confidence", 0.0)

    # Top bar
    bar_color = (0, 70, 0) if is_active else (55, 0, 0)
    cv2.rectangle(frame, (0, 0), (w, 52), bar_color, -1)

    status_text = "ACTIVE" if is_active else "PAUSED"
    status_color = (0, 255, 110) if is_active else (80, 80, 255)
    cv2.putText(frame, status_text, (14, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)

    cv2.putText(frame, "SURGICAL GESTURE DISPLAY SYSTEM", (210, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (200, 200, 200), 1)

    if gesture and gesture != "None":
        label = f"{gesture}  {confidence:.0%}"
        cv2.putText(frame, label, (w - 360, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 255, 255), 2)

    # Bottom bar
    cv2.rectangle(frame, (0, h - 38), (w, h), (10, 10, 10), -1)
    if action_label:
        cv2.putText(frame, f"Last action:  {action_label}", (14, h - 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 215, 0), 2)
    cv2.putText(frame, "Q = quit", (w - 130, h - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 130, 130), 1)