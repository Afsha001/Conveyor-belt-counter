#!/usr/bin/env python3
"""
find_items.py - find and label every onion / sweet potato in ONE photo.
Classical computer vision only: no YOLO, no pre-trained detector, no training.

Idea (search -> describe -> decide):
  1. SEARCH   : the background is pale and colourless, the items are coloured.
                Threshold the colour saturation (Otsu) and clean it with morphology.
  2. SPLIT    : touching items form one blob. They are divided by (a) the thin dark
                seam between them (brightness cut + watershed), (b) a neck cut for
                round items that pinch together, and tiny fragments are glued back.
  3. DESCRIBE : each region -> a small description (colour a*-b* in LAB, elongation).
  4. DECIDE   : two-group k-means on those descriptions. The rounder group gets the
                first name, the more elongated group the second.

Usage:
  python find_items.py photo.jpg --names "onion,sweet potato" --out result.jpg
"""
import argparse
import sys
import cv2
import numpy as np

MAX_SIDE = 1000          # work at reduced size: keeps it light for edge devices


def load(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    s = MAX_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def foreground(img):
    """Coloured items vs pale background."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    t, mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # fill holes
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    # drop specks
    n, lab, st, _ = cv2.connectedComponentsWithStats(out)
    min_area = 0.002 * out.size
    keep = np.zeros_like(out)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 255
    return keep


def split_touching(mask, img, seam_pct=25):
    """Separate touching items.
    Two touching items are divided by a thin dark seam (shadow / gap). So:
      1) inside the coloured mask, drop the darkest pixels (a low brightness
         percentile) -> the seams open up and every item becomes its own 'core';
      2) every core is a marker; a watershed grows the cores back out to the full
         item outline (so the dropped seam pixels are given back to their item)."""
    V = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2HSV)[:, :, 2]
    vt = np.percentile(V[mask > 0], seam_pct)
    core = ((mask > 0) & (V > vt)).astype(np.uint8) * 255
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, cl, st, _ = cv2.connectedComponentsWithStats(core)
    markers = np.zeros(mask.shape, np.int32)
    k = 0
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 0.003 * mask.size:
            k += 1
            markers[cl == i] = k
    bg = k + 1
    markers[cv2.erode(mask, np.ones((5, 5), np.uint8)) == 0] = bg
    ws = cv2.watershed(img, markers)
    ws[(ws == bg) | (ws < 0)] = 0
    ws[mask == 0] = 0
    return split_pinched(merge_fragments(ws))


def split_pinched(ws, big=1.5, max_solidity=0.90):
    """A region much bigger than the others and visibly pinched in the middle
    (low solidity) is two round items touching: cut it at the narrow neck."""
    labels = [int(l) for l in np.unique(ws) if l > 0]
    if len(labels) < 3:
        return ws
    med = float(np.median([(ws == l).sum() for l in labels]))
    nxt = max(labels) + 1
    for l in labels:
        m = (ws == l).astype(np.uint8) * 255
        if m.sum() / 255 < big * med:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) / max(1.0, cv2.contourArea(cv2.convexHull(c))) > max_solidity:
            continue
        dist = cv2.GaussianBlur(cv2.distanceTransform(m, cv2.DIST_L2, 5), (0, 0), 3)
        peaks = ((dist == cv2.dilate(dist, np.ones((51, 51), np.uint8))) & (dist > 0.5 * dist.max())).astype(np.uint8)
        n, mk = cv2.connectedComponents(peaks)
        if n - 1 < 2:
            continue
        # every pixel goes to the nearest body centre (weighted by body size)
        cents = []
        for j in range(1, n):
            ys, xs = np.nonzero(mk == j)
            cents.append((xs.mean(), ys.mean(), float(dist[mk == j].max())))
        ys, xs = np.nonzero(m)
        cost = np.stack([(xs - cx) ** 2 + (ys - cy) ** 2 - r ** 2 for cx, cy, r in cents])
        pick = cost.argmin(axis=0)
        for j in range(1, len(cents)):
            sel = pick == j
            ws[ys[sel], xs[sel]] = nxt
            nxt += 1
    return ws


def merge_fragments(ws, frac=0.45):
    """A piece much smaller than the typical item, glued to a neighbour, is a fragment
    of that neighbour (e.g. one item cut in two by a crease), so give it back."""
    while True:
        labels = [int(l) for l in np.unique(ws) if l > 0]
        if len(labels) < 3:
            return ws
        areas = {l: int((ws == l).sum()) for l in labels}
        med = float(np.median(list(areas.values())))
        small = [l for l in labels if areas[l] < frac * med]
        merged = False
        for l in sorted(small, key=lambda x: areas[x]):
            others = ((ws > 0) & (ws != l)).astype(np.uint8)
            d_to_others = cv2.distanceTransform(1 - others, cv2.DIST_L2, 5)   # distance to nearest other item
            ys, xs = np.nonzero(ws == l)
            near = d_to_others[ys, xs]
            if near.min() < 45:                                    # close enough to belong to it
                i = int(near.argmin())
                y0, x0 = ys[i], xs[i]
                win = ws[max(0, y0 - 50):y0 + 51, max(0, x0 - 50):x0 + 51]
                win = win[(win > 0) & (win != l)]
                if len(win):
                    ws[ws == l] = np.bincount(win).argmax()
                    merged = True
                    break
        if not merged:
            return ws


def describe(img, region_mask):
    cnts, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    elong = max(w, h) / max(1.0, min(w, h))
    hull = cv2.contourArea(cv2.convexHull(c))
    solid = area / max(1.0, hull)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = region_mask > 0
    hue = hsv[:, :, 0][m].astype(np.float32)
    h_rad = hue * 2 * np.pi / 180.0                     # hue is a circle
    mean_hue = (np.degrees(np.arctan2(np.sin(h_rad).mean(), np.cos(h_rad).mean())) % 360) / 2.0
    sat = hsv[:, :, 1][m].mean() / 255.0
    val = hsv[:, :, 2][m].mean() / 255.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
    la, lb = lab[:, 1].mean() - 128, lab[:, 2].mean() - 128
    allpts = np.concatenate(cnts)
    return dict(contour=c, allc=cnts, area=area, elong=elong, solid=solid, hue=mean_hue, sat=sat, val=val, la=la, lb=lb,
                box=cv2.boundingRect(allpts))


def feature_vec(d):
    # colour: onion skin is magenta (high a*, low b*), sweet potato is brown (b* up, a* down)
    return np.array([(d["la"] - d["lb"]) / 10.0, min(d["elong"], 4.0)])


def regions(img):
    mask = foreground(img)
    ws = split_touching(mask, img)
    out = []
    for l in np.unique(ws):
        if l == 0:
            continue
        rm = ((ws == l) * 255).astype(np.uint8)
        if rm.sum() / 255 < 0.002 * rm.size:
            continue
        out.append(describe(img, rm))
    return out, mask, ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--names", default="onion,sweet potato",
                    help="two class names; the first is the ROUNDER one")
    ap.add_argument("--out", default="result.jpg")
    a = ap.parse_args()
    names = [n.strip() for n in a.names.split(",")]

    img = load(a.photo)
    regs, mask, ws = regions(img)
    if len(regs) < 2:
        sys.exit("Found fewer than 2 items - check the photo.")
    # DECIDE: two groups by colour + shape (k-means, no labels, no training set)
    F = np.array([feature_vec(d) for d in regs], np.float32)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    _, lab, cen = cv2.kmeans(F, 2, None, crit, 10, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    elong_mean = [np.mean([d["elong"] for d, l in zip(regs, lab) if l == k]) for k in (0, 1)]
    round_cluster = int(np.argmin(elong_mean))
    vis = img.copy()
    counts = {n: 0 for n in names}
    for d, l in zip(regs, lab):
        k = 0 if l == round_cluster else 1
        counts[names[k]] += 1
        col = (0, 200, 0) if k == 0 else (0, 140, 255)
        x, y, w, h = d["box"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, 3)
        cv2.drawContours(vis, d["allc"], -1, col, 2)
        cv2.putText(vis, f"{names[k]} {counts[names[k]]}", (x, max(22, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    cv2.imwrite(a.out, vis)
    print("Found:", ", ".join(f"{v} {k}" for k, v in counts.items()), f"(total {len(regs)})")


if __name__ == "__main__":
    main()
