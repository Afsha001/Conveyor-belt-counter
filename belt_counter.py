#!/usr/bin/env python3
"""
belt_counter.py  -  real-time conveyor belt counter (CPU only, OpenCV + NumPy)

Gives three live numbers from a single camera:
  1. how many objects have passed a counting line
  2. the speed of every object
  3. the speed of the belt itself

How it works (short version):
  * Paper-colour model: the belt colour is learned every frame, anything that
    differs in colour is an object. Shadows keep the paper colour, so they are
    ignored. This copes with changing light.
  * Belt speed: sparse optical flow on the belt texture only (objects masked out).
    Because it is measured, it drops to ~0 when the belt stops.
  * Tracking: every object gets an ID. Objects ride the belt, so when two
    objects touch and merge into one blob, each track keeps moving with the belt
    speed instead of being lost. Each ID is counted once when it crosses the line.
  * Speed in cm/s: a 4-corner calibration (homography) turns pixels into cm.

Usage:
  python belt_counter.py video/01_normal.mp4 --calib calib.json
  python belt_counter.py 0                       (live webcam)
"""
import argparse, csv, json, os, sys, time
from collections import deque
import cv2
import numpy as np

# ----------------------------------------------------------------------------
# settings (all in one place, easy to explain / tune)
# ----------------------------------------------------------------------------
CFG = dict(
    line_frac=0.35,        # counting line, as a fraction of frame height from the top
    direction="up",        # direction the belt carries objects: up | down | left | right
    chroma_T=4.0,          # colour distance from paper that counts as "object"
    dark_drop=120,         # also object if this much darker than paper (very black items only;
                           # shadows are not that dark and keep the paper colour)
    min_area=350,          # smallest blob (px) accepted as an object
    split_area=1800,       # only blobs bigger than this are tested for splitting
    min_thickness=6.5,     # an object must be at least this 'fat' (half-width, px): ignores seams/lines
    new_track_area=600,    # a NEW object must be at least this big (ignores slivers)
    max_area_frac=0.30,    # blobs bigger than this share of the belt = hand / junk
    open_k=5, close_k=9,   # morphology kernel sizes
    stop_px_per_frame=0.12,  # belt slower than this = STOPPED
    min_track_age=8,       # frames a track must live before it can be counted
    max_missed=25,         # frames a track may go unseen before it is dropped
    speed_window=20,       # frames used to estimate each object's speed
)

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def load_calib(path):
    if path and os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return np.array(d["H"], dtype=np.float64), d.get("unit", "cm")
    return None, "px"


def to_world(H, pts):
    """pixel points (N,2) -> belt-plane points (cm). Identity if no calibration."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if H is None or len(pts) == 0:
        return pts
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


def paper_reference(a, b, prev):
    """Most common colour in the frame = the belt. Returns (a0, b0)."""
    sa = a[::4, ::4].astype(np.int32).ravel()
    sb = b[::4, ::4].astype(np.int32).ravel()
    hist = np.bincount(sa * 256 + sb, minlength=65536).reshape(256, 256).astype(np.float32)
    hist = cv2.GaussianBlur(hist, (7, 7), 0)
    a0, b0 = np.unravel_index(int(hist.argmax()), hist.shape)
    near = (np.abs(sa - a0) <= 3) & (np.abs(sb - b0) <= 3)
    if near.sum() > 50:
        a0, b0 = sa[near].mean(), sb[near].mean()
    cur = np.array([a0, b0], dtype=np.float32)
    if prev is None:
        return cur
    return 0.85 * prev + 0.15 * cur          # smooth -> follows slow light changes


class Segmenter:
    """frame -> (object mask, belt region). Colour model of the paper."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.ref = None
        self.roi_prev = None
        self.dev = None
        self.k_open = np.ones((cfg["open_k"],) * 2, np.uint8)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["close_k"],) * 2)

    def __call__(self, frame):
        cfg = self.cfg
        lab = cv2.cvtColor(cv2.medianBlur(frame, 5), cv2.COLOR_BGR2LAB)
        L, a, b = cv2.split(lab)
        self.ref = paper_reference(a, b, self.ref)
        a0, b0 = self.ref
        dev = np.sqrt((a.astype(np.float32) - a0) ** 2 + (b.astype(np.float32) - b0) ** 2)
        self.dev = dev

        # ---- belt region: the big paper-coloured area, filled and shrunk a bit
        paper = (dev < cfg["chroma_T"]).astype(np.uint8) * 255
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        cnts, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi = np.zeros(L.shape, np.uint8)
        if cnts:
            big = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(big) > 0.15 * L.size:
                cv2.fillPoly(roi, [cv2.convexHull(big)], 255)
        if roi.sum() == 0 and self.roi_prev is not None:
            roi = self.roi_prev
        self.roi_prev = roi
        roi = cv2.erode(roi, np.ones((21, 21), np.uint8))   # stay away from the belt edges

        # ---- paper brightness (for very dark items)
        paper_px = (dev < cfg["chroma_T"]) & (roi > 0)
        L0 = float(np.median(L[paper_px])) if paper_px.sum() > 200 else 150.0

        fg = ((dev > cfg["chroma_T"]) | (L < L0 - cfg["dark_drop"])).astype(np.uint8) * 255
        fg = cv2.bitwise_and(fg, roi)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)    # kills thin ruled lines
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)  # joins broken objects
        # fill holes (tape ring) without touching the outside
        cn, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fg = np.zeros_like(fg)
        cv2.drawContours(fg, cn, -1, 255, cv2.FILLED)
        return fg, roi


class BeltSpeed:
    """Belt motion from optical flow on the belt texture (objects excluded)."""

    def __init__(self):
        self.prev_gray = None
        self.last = np.zeros(2)          # px / frame (dx, dy)
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01))
        self.n_feat = 0

    def update(self, gray, roi, fg):
        out = None
        if self.prev_gray is not None:
            mask = cv2.bitwise_and(roi, cv2.bitwise_not(cv2.dilate(fg, np.ones((15, 15), np.uint8))))
            p0 = cv2.goodFeaturesToTrack(self.prev_gray, 200, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **self.lk)
                pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **self.lk)
                good = (st.ravel() == 1) & (st2.ravel() == 1) & \
                       (np.linalg.norm(p0 - pb, axis=2).ravel() < 0.5)
                if good.sum() >= 8:
                    p0g, p1g = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)
                    d = p1g - p0g
                    med = np.median(d, axis=0)
                    keep = np.linalg.norm(d - med, axis=1) < 1.5      # reject outliers
                    if keep.sum() >= 6:
                        out = (p0g[keep], p1g[keep])
                        self.last = np.median(d[keep], axis=0)
                        self.n_feat = int(keep.sum())
        self.prev_gray = gray
        return out



def split_blob(blob, dev, frame, min_piece=1200, colour_T=30.0):
    """
    Split a blob that is really several touching objects - by colour.
    Coloured parts (pen, pencil, ...) are separated from neutral parts
    (white bottle, tape, metal ...). Each big enough part becomes its own piece,
    and a watershed on the real image edges grows every part back to the blob outline.
    Returns a list of masks (same size as `blob`), or [blob] if there is nothing to split.
    """
    k5 = np.ones((5, 5), np.uint8)
    colourful = ((dev > colour_T) & (blob > 0)).astype(np.uint8) * 255
    colourful = cv2.morphologyEx(colourful, cv2.MORPH_OPEN, k5)
    neutral = cv2.bitwise_and(blob, cv2.bitwise_not(cv2.dilate(colourful, k5)))
    neutral = cv2.morphologyEx(neutral, cv2.MORPH_OPEN, k5)
    markers = np.zeros(blob.shape, np.int32)
    lab_id, kinds = 0, []
    for kind, m in (("colour", colourful), ("neutral", neutral)):
        n, cl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= min_piece:
                lab_id += 1
                markers[cl == i] = lab_id
                kinds.append(kind)
    if lab_id < 2 or "colour" not in kinds:
        return [blob]
    markers[blob == 0] = 0
    ws = cv2.watershed(frame, markers.copy())
    out = []
    for i in range(1, lab_id + 1):
        m = ((ws == i) & (blob > 0)).astype(np.uint8) * 255
        if m.sum() // 255 >= min_piece:
            out.append(m)
    return out if len(out) >= 2 else [blob]


def thick_enough(lab, bl, min_half_width):
    """Reject thin streaks (sheet seams, ruled lines, text): objects have some body."""
    x, y, w, h = bl["bbox"]
    blob = ((lab[y:y + h, x:x + w] == bl["id"]).astype(np.uint8)) * 255
    blob = cv2.copyMakeBorder(blob, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return float(cv2.distanceTransform(blob, cv2.DIST_L2, 3).max()) >= min_half_width


def make_pieces(lab, bl, dev, frame):
    """blob dict -> list of dicts (one per object found inside the blob)."""
    x, y, w, h = bl["bbox"]
    pad = 3
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(lab.shape[1], x + w + pad), min(lab.shape[0], y + h + pad)
    blob = ((lab[y0:y1, x0:x1] == bl["id"]).astype(np.uint8)) * 255
    pieces = []
    for m in split_blob(blob, dev[y0:y1, x0:x1], np.ascontiguousarray(frame[y0:y1, x0:x1])):
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        pieces.append(dict(area=int(len(xs)), c=(xs.mean() + x0, ys.mean() + y0),
                           bbox=(int(xs.min() + x0), int(ys.min() + y0),
                                 int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))))
    return pieces


class Track:
    _next = 1

    def __init__(self, cx, cy, bbox, area, t, frame_idx):
        self.id = Track._next
        Track._next += 1
        self.cx, self.cy, self.bbox, self.area = cx, cy, bbox, area
        self.born = frame_idx
        self.age = 1
        self.missed = 0
        self.state = "seen"              # seen | merged | coasting
        self.counted = False
        self.prev_cy, self.prev_cx = cy, cx
        self.meas = deque(maxlen=60)     # measured (t, cx, cy) only when seen alone
        self.speed = None                # cm/s (or px/s)
        self.belt_ok = 0                 # frames moving with the belt
        self.belt_n = 0


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def run(args):
    cfg = dict(CFG)
    cfg["line_frac"] = args.line
    cfg["direction"] = args.direction
    H, unit = load_calib(args.calib)
    speed_unit = f"{unit}/s"

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Could not open '{args.source}'. Check the path.")
        return 1
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); Hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    live = isinstance(src, int)

    # direction handling: work in an "along-belt" axis
    d = cfg["direction"]
    axis = 1 if d in ("up", "down") else 0                 # which pixel axis the belt moves on
    sign = -1.0 if d in ("up", "left") else 1.0            # +1 means increasing pixel coordinate
    line_pos = cfg["line_frac"] * (Hh if axis == 1 else W)

    writer = None
    if args.out:
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, Hh))
    csv_f = open(args.csv, "w", newline="") if args.csv else None
    csv_w = csv.writer(csv_f) if csv_f else None
    if csv_w:
        csv_w.writerow(["frame", "time_s", "count", f"belt_speed_{speed_unit}", "belt_state", "n_tracks"])
    ev_f = open(args.events, "w", newline="") if args.events else None
    ev_w = csv.writer(ev_f) if ev_f else None
    if ev_w:
        ev_w.writerow(["object_id", "count_no", "time_s", f"speed_{speed_unit}"])

    seg = Segmenter(cfg)
    belt = BeltSpeed()
    tracks, count = [], 0
    belt_v = 0.0                    # cm/s along the belt direction (signed, + = forward)
    belt_hist = deque(maxlen=5)
    stop_run = 0
    state = "RUNNING"
    t_prev, frame_idx = None, 0
    ms_hist = deque(maxlen=60)
    stop_frames = 0
    n_frames_proc = 0
    t_wall0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tic = time.perf_counter()
        t = (time.perf_counter() - t_wall0) if live else (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                                                          if cap.get(cv2.CAP_PROP_POS_MSEC) > 0 else frame_idx / fps_in)
        dt = (t - t_prev) if t_prev is not None else 1.0 / fps_in
        if dt <= 0:
            dt = 1.0 / fps_in
        t_prev = t

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg, roi = seg(frame)

        # ---------------- belt speed ----------------
        flow = belt.update(gray, roi, fg)
        if flow is not None:
            p0, p1 = flow
            w0, w1 = to_world(H, p0), to_world(H, p1)
            along = (w1[:, axis] - w0[:, axis]) * sign            # forward along the belt
            belt_inst = float(np.median(along)) / dt              # cm/s (or px/s)
            belt_hist.append(belt_inst)
        else:
            belt_hist.append(belt_hist[-1] if belt_hist else 0.0)
        belt_v = float(np.median(belt_hist))
        px_per_frame = abs(belt.last[axis])
        stop_run = stop_run + 1 if px_per_frame < cfg["stop_px_per_frame"] else 0
        state = "STOPPED" if stop_run >= 5 else "RUNNING"
        if state == "STOPPED":
            belt_v = 0.0
        bdx, bdy = (0.0, 0.0) if state == "STOPPED" else (float(belt.last[0]), float(belt.last[1]))

        # ---------------- blobs ----------------
        n, lab, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
        roi_area = float((roi > 0).sum()) + 1.0
        blobs = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < cfg["min_area"] or area > cfg["max_area_frac"] * roi_area:
                continue
            x, y, w, h = (int(stats[i, k]) for k in range(4))
            blobs.append(dict(id=i, area=int(area), c=cents[i], bbox=(x, y, w, h)))

        # ---------------- tracking ----------------
        for tr in tracks:                                   # predict: objects ride the belt
            tr.prev_cx, tr.prev_cy = tr.cx, tr.cy
            tr.cx += bdx; tr.cy += bdy
            x, y, w, h = tr.bbox
            tr.bbox = (x + bdx, y + bdy, w, h)

        blob_tracks = {bl["id"]: [] for bl in blobs}
        track_blob = {}
        for tr in tracks:
            px_, py_ = int(round(tr.cx)), int(round(tr.cy))
            if 0 <= px_ < W and 0 <= py_ < Hh:
                li = lab[py_, px_]
                if li in blob_tracks:
                    blob_tracks[li].append(tr)
                    track_blob[tr.id] = li
        # a track whose centre fell in a gap: look for the nearest blob overlapping its box
        for tr in tracks:
            if tr.id in track_blob:
                continue
            x, y, w, h = tr.bbox
            best, best_ov = None, 0.0
            for bl in blobs:
                bx, by, bw, bh = bl["bbox"]
                ix = max(0, min(x + w, bx + bw) - max(x, bx)); iy = max(0, min(y + h, by + bh) - max(y, by))
                ov = ix * iy / max(1.0, w * h)
                if ov > best_ov:
                    best, best_ov = bl, ov
            if best is not None and best_ov > 0.3:
                blob_tracks[best["id"]].append(tr)
                track_blob[tr.id] = best["id"]

        new_tracks = []
        for bl in blobs:
            owners = blob_tracks[bl["id"]]
            cx, cy = bl["c"]
            if len(owners) == 1 and bl["area"] > 1.7 * owners[0].area and bl["area"] >= cfg["split_area"]:
                pcs = make_pieces(lab, bl, seg.dev, frame)  # did a new object land against it?
                if len(pcs) >= 2:
                    tr = owners[0]
                    d2 = [np.hypot(pc["c"][0] - tr.cx, pc["c"][1] - tr.cy) for pc in pcs]
                    j = int(np.argmin(d2))
                    tr.state, tr.missed = "merged", 0
                    for k2, pc in enumerate(pcs):
                        if k2 != j and pc["area"] >= cfg["new_track_area"]:
                            nt = Track(pc["c"][0], pc["c"][1], pc["bbox"], pc["area"], t, frame_idx)
                            nt.state = "merged"
                            new_tracks.append(nt)
                    continue
            if len(owners) == 1:                            # normal case: 1 blob = 1 object
                tr = owners[0]
                tr.cx, tr.cy = 0.6 * cx + 0.4 * tr.cx, 0.6 * cy + 0.4 * tr.cy
                tr.bbox, tr.area = bl["bbox"], bl["area"]
                tr.state, tr.missed = "seen", 0
                tr.meas.append((t, tr.cx, tr.cy))
            elif len(owners) >= 2:                          # touching: tracks coast with the belt
                for tr in owners:
                    tr.state, tr.missed = "merged", 0
            else:                                           # nothing owns it: new object?
                near = False
                for tr in tracks:
                    x, y, w, h = tr.bbox
                    if x - 12 <= cx <= x + w + 12 and y - 12 <= cy <= y + h + 12:
                        near = True
                        break
                if not near and bl["area"] >= cfg["new_track_area"] and thick_enough(lab, bl, cfg["min_thickness"]):
                    pcs = make_pieces(lab, bl, seg.dev, frame) if bl["area"] >= cfg["split_area"] else []
                    if len(pcs) >= 2:                          # several touching objects
                        for pc in pcs:
                            new_tracks.append(Track(pc["c"][0], pc["c"][1], pc["bbox"], pc["area"], t, frame_idx))
                            new_tracks[-1].state = "merged"
                    else:
                        new_tracks.append(Track(cx, cy, bl["bbox"], bl["area"], t, frame_idx))

        owned = set(track_blob)
        for tr in tracks:
            tr.age += 1
            if tr.id not in owned:
                tr.state = "coasting"
                if state == "RUNNING":                      # belt stopped -> nothing is lost
                    tr.missed += 1
        tracks += new_tracks

        # belt-consistency (rejects hands: they do not move with the belt)
        for tr in tracks:
            if tr.state == "seen" and len(tr.meas) >= 2 and state == "RUNNING":
                (t0, x0, y0), (t1, x1, y1) = tr.meas[-2], tr.meas[-1]
                mv = np.array([x1 - x0, y1 - y0])
                tr.belt_n += 1
                if np.linalg.norm(mv - np.array([bdx, bdy])) < 2.5:
                    tr.belt_ok += 1

        # ---------------- object speed ----------------
        for tr in tracks:
            if len(tr.meas) >= 6:
                pts = list(tr.meas)[-cfg["speed_window"]:]
                ts = np.array([p[0] for p in pts])
                wp = to_world(H, np.array([[p[1], p[2]] for p in pts]))
                if ts[-1] - ts[0] > 0.2:
                    slope = np.polyfit(ts, wp[:, axis] * sign, 1)[0]
                    tr.speed = float(slope)
            if state == "STOPPED":
                tr.speed = 0.0
            elif tr.state != "seen":
                tr.speed = belt_v            # touching / hidden: assumed to ride the belt

        # ---------------- counting ----------------
        for tr in tracks:
            pos_now = (tr.cy if axis == 1 else tr.cx)
            pos_prev = (tr.prev_cy if axis == 1 else tr.prev_cx)
            crossed = (pos_prev - line_pos) * (pos_now - line_pos) < 0 or pos_now == line_pos
            forward = (pos_now - pos_prev) * sign > 0
            consistent = tr.belt_n == 0 or tr.belt_ok / max(1, tr.belt_n) > 0.5
            if (not tr.counted and crossed and forward and tr.age >= cfg["min_track_age"]
                    and consistent):
                tr.counted = True
                count += 1
                if ev_w:
                    ev_w.writerow([tr.id, count, f"{t:.2f}", "" if tr.speed is None else f"{tr.speed:.2f}"])

        # ---------------- drop dead tracks ----------------
        alive = []
        for tr in tracks:
            out = not (0 <= tr.cx < W and 0 <= tr.cy < Hh)
            inside_roi = (not out) and roi[int(tr.cy), int(tr.cx)] > 0
            if tr.missed > cfg["max_missed"] or out or (tr.state == "coasting" and not inside_roi and tr.missed > 5):
                continue
            alive.append(tr)
        tracks = alive

        ms = (time.perf_counter() - tic) * 1000
        ms_hist.append(ms)

        # ---------------- draw ----------------
        if writer or args.show:
            vis = frame.copy()
            cnt, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnt, -1, (120, 120, 120), 1)
            if axis == 1:
                cv2.line(vis, (0, int(line_pos)), (W, int(line_pos)), (0, 255, 255), 2)
            else:
                cv2.line(vis, (int(line_pos), 0), (int(line_pos), Hh), (0, 255, 255), 2)
            colors = {"seen": (0, 220, 0), "merged": (0, 140, 255), "coasting": (170, 170, 170)}
            for tr in tracks:
                x, y, w, h = (int(v) for v in tr.bbox)
                col = (255, 0, 0) if tr.counted and tr.state == "seen" else colors[tr.state]
                cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
                sp = "-" if tr.speed is None else f"{tr.speed:.1f}"
                cv2.putText(vis, f"#{tr.id} {sp}", (x, max(12, y - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            fps_now = 1000.0 / (np.mean(ms_hist) + 1e-6)
            panel = vis[0:92, 0:250].copy()
            vis[0:92, 0:250] = (panel * 0.25).astype(np.uint8)
            cv2.putText(vis, f"COUNT: {count}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, f"BELT: {belt_v:5.1f} {speed_unit}", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, state, (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 255) if state == "STOPPED" else (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, f"{fps_now:.0f} FPS (proc)", (8, 87), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (200, 200, 200), 1, cv2.LINE_AA)
            if writer:
                writer.write(vis)
            if args.show:
                cv2.imshow("belt counter  (q = quit)", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        if csv_w:
            csv_w.writerow([frame_idx, f"{t:.3f}", count, f"{belt_v:.2f}", state, len(tracks)])
        frame_idx += 1
        n_frames_proc += 1

    cap.release()
    if writer:
        writer.release()
    for f in (csv_f, ev_f):
        if f:
            f.close()
    cv2.destroyAllWindows()
    avg_ms = float(np.mean(ms_hist)) if ms_hist else 0.0
    print(f"Frames: {n_frames_proc}   FINAL COUNT: {count}   "
          f"avg processing: {avg_ms:.1f} ms/frame  (~{1000/(avg_ms+1e-6):.0f} FPS)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Real-time conveyor belt counter")
    ap.add_argument("source", help="video file path, or 0 for webcam")
    ap.add_argument("--calib", default="calib.json", help="calibration file from calibrate.py")
    ap.add_argument("--out", default=None, help="save annotated video (mp4)")
    ap.add_argument("--csv", default=None, help="save per-frame log")
    ap.add_argument("--events", default=None, help="save one row per counted object")
    ap.add_argument("--line", type=float, default=CFG["line_frac"], help="counting line position (0-1)")
    ap.add_argument("--direction", default=CFG["direction"], choices=["up", "down", "left", "right"])
    ap.add_argument("--show", action="store_true", help="show a live window")
    sys.exit(run(ap.parse_args()))
