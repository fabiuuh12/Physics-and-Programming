"""Scan an upright object from eight webcam silhouettes and explore its volume."""
import argparse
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


class SilhouetteScan:
    """Intersect eight upright silhouettes about a fixed vertical rotation axis."""

    def __init__(self, size=64):
        self.axis = np.linspace(-1, 1, size)
        self.x, self.y, self.z = np.meshgrid(self.axis, self.axis, self.axis, indexing="ij")
        self.volume = np.ones(self.x.shape, bool)
        self.views = 0

    def capture(self, mask):
        angle = self.views * math.pi / 4
        radius = (mask.shape[0] - 1) / 2
        u = np.rint(radius * (1 + self.x*np.cos(angle) + self.z*np.sin(angle))).astype(int)
        v = np.rint(radius * (1 + self.y)).astype(int)
        candidate = self.volume & (u >= 0) & (u < mask.shape[1])
        candidate &= mask[v, np.clip(u, 0, mask.shape[1]-1)] > 0
        if candidate.sum() < 16:
            return False
        self.volume = candidate
        self.views += 1
        return True

    def render(self, canvas, angle, opening):
        # Spread eight parallel sections. Amber faces expose unobserved material.
        ix, iy, iz = np.nonzero(self.volume)
        x, y, z = self.axis[ix], self.axis[iy], self.axis[iz]
        sections = np.minimum(7, ix * 8 // len(self.axis))
        x = x + opening * (sections - 3.5) * 0.24
        depth = -x*np.sin(angle) + z*np.cos(angle)
        h, w = canvas.shape[:2]
        scale = min(h * 0.35, w * 0.21)
        u = (w/2 + scale*(x*np.cos(angle) + z*np.sin(angle))).astype(int)
        v = (h/2 + scale*(y*0.92 - depth*0.23)).astype(int)
        # Only surface voxels of each section contribute visible points.
        padded = np.pad(self.volume, 1)
        interior = self.volume.copy()
        for axis in range(3):
            for shift in (-1, 1):
                interior &= np.roll(padded, shift, axis)[1:-1, 1:-1, 1:-1]
        cut = ((ix % (len(self.axis)//8) == 0) |
               (ix % (len(self.axis)//8) == len(self.axis)//8-1)) & (opening > 0.01)
        surface = ~interior[ix, iy, iz]
        visible = np.flatnonzero(surface | cut)
        radius = max(2, round(scale/len(self.axis)*1.6))
        for i in visible[np.argsort(depth[visible])]:
            shade = int(np.clip(146+42*depth[i]-20*y[i], 55, 215))
            color = (shade, int(shade*.87), int(shade*.52)) if surface[i] else (53, 137, 202)
            cv2.circle(canvas, (u[i], v[i]), radius, color, -1)


def run_scan(camera, tracker):
    background = None
    scan = SilhouetteScan()
    grip = Grip()
    angle = 0.38
    notice = ""
    while True:
        ok, frame = camera.read()
        if not ok:
            raise SystemExit("Camera stopped delivering frames.")
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        side = int(min(h, w)*0.72)
        left, top = (w-side)//2, (h-side)//2
        roi = frame[top:top+side, left:left+side]
        sample = cv2.resize(roi, (192, 192), interpolation=cv2.INTER_AREA)
        mask = np.zeros(sample.shape[:2], np.uint8)
        if scan.views < 8:
            if background is not None:
                delta = cv2.absdiff(sample, background).max(axis=2)
                mask = cv2.medianBlur(np.uint8(delta > 30)*255, 5)
                roi[cv2.resize(mask, (side, side)) > 127] //= 2
            cv2.rectangle(frame, (left, top), (left+side, top+side), (158, 215, 133), 2)
            cv2.line(frame, (w//2, top), (w//2, top+side), (130,130,130), 1)
            prompt = ("Empty frame: B captures background" if background is None else
                      f"View {scan.views+1}/8 at {scan.views*45} deg | SPACE captures shaded object")
        else:
            grip.update(tracker.detect(frame), w, h)
            frame //= 4
            scan.render(frame, angle, grip.opening)
            prompt = "A/D rotate | Pinch both hands and spread, or +/- | Amber: interior unknown"
        text(frame, prompt, (10, 24))
        text(frame, notice or "Fixed camera, plain backdrop. Center object on axis; turn in 45-degree steps.", (10, h-32))
        text(frame, "R restart | Q quit", (10, h-10))
        cv2.imshow("Object workbench", frame)
        key = cv2.waitKey(1) & 255
        if key in (27, ord("q")) or cv2.getWindowProperty("Object workbench", cv2.WND_PROP_VISIBLE) < 1:
            return
        if key == ord("r"):
            background, scan, grip, notice = None, SilhouetteScan(), Grip(), ""
        elif key == ord("b") and scan.views == 0:
            background = sample.copy()
        elif key == 32 and background is not None and scan.views < 8:
            bounded = not (mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
            if bounded and scan.capture(mask):
                notice = "Turn object 45 degrees about same center; remove hands before capture."
                if scan.views == 8:
                    notice = "Silhouette reconstruction | Sections show the estimated outer volume."
            else:
                notice = "Check silhouette, centering and framing; retry this view."
        elif scan.views == 8:
            angle += 0.1 * ((key == ord("d")) - (key == ord("a")))
            grip.opening = np.clip(grip.opening + 0.1*((key in (43,61)) - (key == 45)), 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone", action="store_true", help="open the schematic phone assembly")
    args = parser.parse_args()
    camera = cv2.VideoCapture(0)
    tracker = None
    try:
        if not camera.isOpened():
            raise SystemExit("Could not open webcam. Check camera access and try again.")
        tracker = HandInput()
        if not args.phone:
            return run_scan(camera, tracker)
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
