"""
check_video.py - quick health check for a conveyor demo clip.

Usage (Windows):  python check_video.py my_clip.mp4
Needs:            pip install opencv-python numpy
"""
import sys
import cv2
import numpy as np


def main(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[FAIL] Could not open '{path}'. Check the file name and folder.")
        return 1

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps if fps > 0 else 0

    print(f"File        : {path}")
    print(f"Resolution  : {w} x {h}")
    print(f"FPS         : {fps:.2f}")
    print(f"Frames      : {n}   Duration: {dur:.1f} s")

    if n <= 0:
        print("[FAIL] No frames found in this file.")
        return 1

    # sample ~12 frames spread across the clip
    idxs = np.linspace(0, n - 1, 12).astype(int)
    brightness, sharp = [], []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness.append(g.mean())
        sharp.append(cv2.Laplacian(g, cv2.CV_64F).var())
    cap.release()

    if not brightness:
        print("[FAIL] Could not read any frames.")
        return 1

    b_mean, b_min, b_max = np.mean(brightness), min(brightness), max(brightness)
    s_mean = np.mean(sharp)
    print(f"Brightness  : avg {b_mean:.0f}  (min {b_min:.0f}, max {b_max:.0f})  [0=black, 255=white]")
    print(f"Sharpness   : {s_mean:.0f}  (higher = sharper)")
    print()

    problems = []
    if max(w, h) > 1280:
        problems.append("Resolution is above 720p. Set the phone to 1280x720 (task asks for not-4K).")
    if fps < 24:
        problems.append("FPS is low. Use 30 fps.")
    if dur < 30:
        problems.append("Clip is shorter than 30 s. Aim for 60-120 s.")
    if b_mean < 60:
        problems.append("Scene is dark. Add more light (no harsh glare).")
    if b_mean > 200:
        problems.append("Scene is overexposed. Reduce light or glare.")
    if s_mean < 40:
        problems.append("Frames look blurry. Clean the lens and let it focus; avoid shaky hands.")

    if problems:
        for p in problems:
            print("[CHECK]", p)
        return 0
    print("[OK] Clip looks good for the project.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python check_video.py <video_file>")
        sys.exit(1)
    sys.exit(main(sys.argv[1]))
