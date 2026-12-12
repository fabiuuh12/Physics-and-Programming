"""Two-hand exploded-view workbench with a schematic smartphone assembly."""
import math

import cv2
import numpy as np

from lensing_camera import HandInput, text


# Back to front. Dimensions are schematic design units.
PHONE = (
    ("Rear shell", 122, 235, (103, 99, 92)),
    ("Charging coil", 95, 95, (66, 129, 199)),
    ("Electronics", 112, 220, (81, 115, 64)),
    ("Midframe", 119, 231, (139, 145, 151)),
    ("Display", 122, 235, (62, 45, 32)),
)


class Grip:
    def __init__(self):
        self.opening = 0.0
        self.last_span = None
        self.pinched = set()

    def update(self, hands, width, height):
        tips = {}
        for side, landmarks in hands.items():
            points = np.asarray(landmarks)[:, :2] * [width, height]
            palm = max(1, np.linalg.norm(points[5] - points[17]))
            threshold = 0.52 if side in self.pinched else 0.36
            if np.linalg.norm(points[4] - points[8]) < threshold * palm:
                tips[side] = (points[4] + points[8]) / 2
        self.pinched = set(tips)
        if len(tips) == 2:
            a, b = tips.values()
            span = np.linalg.norm(a - b) / width
            if self.last_span is not None:
                self.opening = np.clip(self.opening + (span - self.last_span) / 0.45, 0, 1)
            self.last_span = span
        else:
            self.last_span = None
        return tips


def draw_assembly(frame, layers, opening):
    height, width = frame.shape[:2]
    scale = min(width / 660, height / 390)
    for i, (name, w, h, color) in enumerate(layers):
        depth = (i - (len(layers)-1)/2) * (3 + 96 * opening)

        def project(x, y, z=0):
            return (round(width/2 + scale*(0.79*x + depth + z)),
                    round(height/2 + scale*(y + 0.28*x - 0.15*(depth + z))))

        def panel(x, y, pw, ph, tint, z=0):
            corners = [project(x, y, z), project(x+pw, y, z),
                       project(x+pw, y+ph, z), project(x, y+ph, z)]
            cv2.fillConvexPoly(frame, np.int32(corners), tint, cv2.LINE_AA)
            cv2.polylines(frame, [np.int32(corners)], True, (155, 154, 145), 1, cv2.LINE_AA)

        panel(-w/2, -h/2, w, h, tuple(c//2 for c in color), -3)
        panel(-w/2, -h/2, w, h, color)
        if name == "Charging coil":
            for radius in range(14, 45, 4):
                ring = [project(radius*math.cos(t), radius*math.sin(t))
                        for t in np.linspace(0, 2*math.pi, 65)]
                cv2.polylines(frame, [np.int32(ring)], True, (72, 188, 239), 1, cv2.LINE_AA)
        elif name == "Electronics":
            panel(-46, -35, 92, 132, (59, 60, 61))
            for x in (-43, -9, 25):
                panel(x, -94, 24, 33, (43, 45, 46))
        elif name == "Display":
            panel(-52, -103, 104, 205, (97, 66, 34))
            panel(-13, -98, 26, 4, (28, 28, 26))
        if opening > 0.7:
            text(frame, name, project(-w/2, h/2+20), size=0.46)


def main():
    camera = cv2.VideoCapture(0)
    tracker = None
    try:
        if not camera.isOpened():
            raise SystemExit("Could not open webcam. Check camera access and try again.")
        tracker = HandInput()
        grip = Grip()
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Webcam stopped delivering frames.")
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            tips = grip.update(tracker.detect(frame), w, h)
            frame = cv2.convertScaleAbs(frame, alpha=0.55)
            draw_assembly(frame, PHONE, grip.opening)
            for point in tips.values():
                cv2.circle(frame, tuple(point.astype(int)), 9, (133, 247, 184), 2, cv2.LINE_AA)
            text(frame, "Phone workbench | Pinch both hands and spread | R reset | Q quit", (12, 25))
            cv2.imshow("Object workbench", frame)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty("Object workbench", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                grip = Grip()
    finally:
        if tracker is not None:
            tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
