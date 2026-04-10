import cv2
import numpy as np
from config import NUM_SCANS


class ScanViewer:
    """
    Simulates a medical CT-scan viewer.
    Maintains navigation state (current scan, zoom level, info overlay)
    and applies actions fired by the gesture engine.
    """

    def __init__(self):
        self._scans = [self._generate_scan(i) for i in range(NUM_SCANS)]
        self.index = 0
        self.zoom = 1.0
        self.show_info = True
        self.active = True          # False = paused (gestures ignored by main loop)
        self.last_action_label = "Ready"

    def apply_action(self, action: str | None):
        if action is None:
            return
        if action == "next_scan":
            self.index = (self.index + 1) % NUM_SCANS
            self.last_action_label = f"Next Scan  [{self.index + 1}/{NUM_SCANS}]"
        elif action == "prev_scan":
            self.index = (self.index - 1) % NUM_SCANS
            self.last_action_label = f"Prev Scan  [{self.index + 1}/{NUM_SCANS}]"
        elif action == "zoom_in":
            self.zoom = min(self.zoom + 0.25, 3.0)
            self.last_action_label = f"Zoom In  {self.zoom:.2f}x"
        elif action == "zoom_out":
            self.zoom = max(self.zoom - 0.25, 0.5)
            self.last_action_label = f"Zoom Out  {self.zoom:.2f}x"
        elif action == "toggle_info":
            self.show_info = not self.show_info
            self.last_action_label = "Info: ON" if self.show_info else "Info: OFF"
        elif action == "toggle_pause":
            self.active = not self.active
            self.last_action_label = "System ACTIVE" if self.active else "System PAUSED"
        elif action == "reset_view":
            self.zoom = 1.0
            self.last_action_label = "View Reset"

    def get_frame(self, size=(640, 480)) -> np.ndarray:
        scan = self._scans[self.index].copy()
        h, w = scan.shape[:2]

        if self.zoom > 1.0:
            # Crop a smaller centre region and stretch it — magnification effect
            crop_w = max(10, int(w / self.zoom))
            crop_h = max(10, int(h / self.zoom))
            x0 = (w - crop_w) // 2
            y0 = (h - crop_h) // 2
            scan = scan[y0:y0 + crop_h, x0:x0 + crop_w]
        elif self.zoom < 1.0:
            # Shrink and centre on a black canvas — zoom-out effect
            new_w, new_h = int(w * self.zoom), int(h * self.zoom)
            small = cv2.resize(scan, (new_w, new_h))
            padded = np.zeros((h, w, 3), dtype=np.uint8)
            px, py = (w - new_w) // 2, (h - new_h) // 2
            padded[py:py + new_h, px:px + new_w] = small
            scan = padded

        scan = cv2.resize(scan, size)

        if self.show_info:
            self._draw_info_overlay(scan)

        return scan

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _draw_info_overlay(self, img: np.ndarray):
        h, w = img.shape[:2]
        overlay = img.copy()
        cv2.rectangle(overlay, (w - 210, 0), (w, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

        lines = [
            "PATIENT : ANON",
            f"SCAN    : {self.index + 1:03d} / {NUM_SCANS:03d}",
            f"ZOOM    : {self.zoom:.2f}x",
            "STUDY   : CT HEAD",
            "STATUS  : REVIEW",
        ]
        for i, line in enumerate(lines):
            cv2.putText(img, line, (w - 205, 22 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 100), 1)

    def _generate_scan(self, idx: int) -> np.ndarray:
        """Procedurally generate a synthetic axial CT-brain-style image."""
        s = 480
        img = np.zeros((s, s, 3), dtype=np.uint8)
        cx, cy = s // 2, s // 2

        # Skull ring (bright outer, dark inner diploe gap)
        cv2.ellipse(img, (cx, cy), (205, 220), 0, 0, 360, (72, 72, 72), -1)
        cv2.ellipse(img, (cx, cy), (188, 204), 0, 0, 360, (15, 15, 15), -1)

        # Brain parenchyma
        cv2.ellipse(img, (cx, cy - 5), (175, 188), 0, 0, 360, (92, 92, 92), -1)

        # Gyral texture variations per slice
        rng = np.random.default_rng(idx * 13 + 7)
        for _ in range(14):
            ex = int(cx + rng.integers(-140, 140))
            ey = int(cy + rng.integers(-140, 140))
            axes = (int(rng.integers(12, 50)), int(rng.integers(8, 32)))
            angle = int(rng.integers(0, 180))
            brightness = int(rng.integers(70, 118))
            cv2.ellipse(img, (ex, ey), axes, angle, 0, 360, (brightness,) * 3, -1)

        # Lateral ventricles (CSF = dark)
        cv2.ellipse(img, (cx - 20, cy + 8), (22, 32), 18, 0, 360, (32, 32, 32), -1)
        cv2.ellipse(img, (cx + 20, cy + 8), (22, 32), -18, 0, 360, (32, 32, 32), -1)

        # Falx cerebri (midline fissure)
        cv2.line(img, (cx, cy - 185), (cx, cy + 185), (48, 48, 48), 2)

        # DICOM-style annotations
        cv2.putText(img, f"AXIAL  POS:{idx * 8 + 30:+.0f}mm", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 170, 170), 1)
        cv2.putText(img, "CT HEAD  TE:2.5  TR:600  W:80 L:40", (8, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 130, 130), 1)
        cv2.putText(img, f"IMG {idx + 1:03d}/{NUM_SCANS:03d}", (8, s - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (150, 150, 150), 1)

        return img