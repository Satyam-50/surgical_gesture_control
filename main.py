# Suppress MediaPipe / TensorFlow log noise before any imports
import os
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np

from gesture_engine import GestureEngine
from scan_viewer import ScanViewer
from ui_renderer import draw_hand, draw_gesture_guide, draw_hud
from config import CAMERA_INDEX

PANEL_W, PANEL_H = 640, 480


def main():
    engine = GestureEngine()
    viewer = ScanViewer()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, PANEL_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PANEL_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # minimise latency

    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Surgical Gesture Display System running — press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera feed lost.")
            break

        frame = cv2.flip(frame, 1)   # mirror so it feels natural
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        action, display_info = engine.process(rgb)

        # toggle_pause must work even while paused; all others are gated
        if action == "toggle_pause" or viewer.active:
            viewer.apply_action(action)

        # Camera panel: skeleton + guide overlay
        draw_hand(frame, display_info["landmarks"])
        draw_gesture_guide(frame)
        cam_panel = cv2.resize(frame, (PANEL_W, PANEL_H))

        # Scan panel
        scan_panel = viewer.get_frame((PANEL_W, PANEL_H))

        # Combine side-by-side, then draw the shared HUD
        combined = np.hstack([cam_panel, scan_panel])
        draw_hud(combined, display_info, viewer.last_action_label, viewer.active)

        cv2.imshow("Surgical Gesture Display System", combined)

        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    engine.close()


if __name__ == "__main__":
    main()