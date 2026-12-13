#!/usr/bin/env python3
"""
calibrate.py - turn pixels into centimetres using one sheet of known size.

Usage:
  python calibrate.py video/01_normal.mp4 --frame 346
Click the 4 corners of ONE full sheet (it must lie flat on the belt):
  top-left, top-right, bottom-right, bottom-left     (r = redo, q = quit)
It saves calib.json, which belt_counter.py then uses to report cm/s.

Sheet size defaults to A4 (21 x 29.7 cm). Change with --width / --height.
Headless test:  --points "x1,y1;x2,y2;x3,y3;x4,y4"
"""
import argparse, json, sys
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--width", type=float, default=21.0, help="sheet width in cm (short side)")
    ap.add_argument("--height", type=float, default=29.7, help="sheet height in cm (long side)")
    ap.add_argument("--out", default="calib.json")
    ap.add_argument("--points", default=None, help="skip the GUI: 'x,y;x,y;x,y;x,y'")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    if not ok:
        print("Could not read that frame. Check the video path / frame number.")
        return 1

    if a.points:
        pts = [tuple(float(v) for v in p.split(",")) for p in a.points.split(";")]
    else:
        pts = []
        names = ["top-left", "top-right", "bottom-right", "bottom-left"]

        def on_mouse(ev, x, y, flags, _):
            if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
                pts.append((float(x), float(y)))

        cv2.namedWindow("calibrate")
        cv2.setMouseCallback("calibrate", on_mouse)
        while True:
            vis = frame.copy()
            for i, p in enumerate(pts):
                cv2.circle(vis, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1)
                cv2.putText(vis, str(i + 1), (int(p[0]) + 6, int(p[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if len(pts) == 4:
                cv2.polylines(vis, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
                msg = "4 points set. Press s to save, r to redo"
            else:
                msg = f"Click corner {len(pts) + 1}/4: {names[len(pts)]}"
            cv2.putText(vis, msg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("calibrate", vis)
            k = cv2.waitKey(30) & 0xFF
            if k == ord("r"):
                pts.clear()
            elif k == ord("q") or k == 27:
                return 1
            elif k == ord("s") and len(pts) == 4:
                break
        cv2.destroyAllWindows()

    src = np.array(pts, np.float32)
    dst = np.array([[0, 0], [a.width, 0], [a.width, a.height], [0, a.height]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    with open(a.out, "w") as f:
        json.dump({"H": H.tolist(), "unit": "cm", "sheet_cm": [a.width, a.height],
                   "points": src.tolist(), "video": a.video, "frame": a.frame}, f, indent=1)
    c = src.mean(axis=0)
    p0 = cv2.perspectiveTransform(np.array([[c]], np.float32), H)[0, 0]
    p1 = cv2.perspectiveTransform(np.array([[c + [0, 10]]], np.float32), H)[0, 0]
    print(f"Saved {a.out}.  Near the sheet centre, 10 px down = {np.linalg.norm(p1 - p0):.2f} cm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
