import csv
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MIN_AREA = 100


def measure(mask, x=0, y=0):
    if cv2.countNonZero(mask) < MIN_AREA:
        return None
    pts = cv2.findNonZero(mask)
    (cx, cy), (w, h), a = cv2.minAreaRect(pts)
    if w < h:
        w, h = (h, w)
        a += 90
    if h <= 0:
        return None
    return (cx + x, cy + y, cv2.countNonZero(mask), w, h, a % 180)


def split(r):
    pad = cv2.copyMakeBorder(r, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    d = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
    d = cv2.GaussianBlur(d, (3, 3), 0)
    h, w = r.shape
    idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
    best = d.copy()
    parent = idx.copy()
    for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
        a = slice(max(0, -dy), min(h, h - dy))
        b = slice(max(0, -dx), min(w, w - dx))
        c = slice(max(0, dy), min(h, h + dy))
        e = slice(max(0, dx), min(w, w + dx))
        change = d[c, e] > best[a, b]
        best[a, b][change] = d[c, e][change]
        parent[a, b][change] = idx[c, e][change]
    flat = parent.ravel()
    while True:
        nxt = flat[flat]
        if np.array_equal(nxt, flat):
            break
        flat = nxt
    roots, inv = np.unique(flat[r.ravel() > 0], return_inverse=True)
    ids = np.full(h * w, -1, np.int32)
    ids[r.ravel() > 0] = inv
    ids = ids.reshape(h, w)
    peaks = d.ravel()[roots]
    n = len(roots)
    if n < 2:
        return [r]
    pairs = []
    saddles = []
    for dy, dx in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        a = slice(max(0, -dy), min(h, h - dy))
        b = slice(max(0, -dx), min(w, w - dx))
        c = slice(max(0, dy), min(h, h + dy))
        e = slice(max(0, dx), min(w, w + dx))
        u, v = (ids[a, b], ids[c, e])
        m = (u >= 0) & (v >= 0) & (u != v)
        if not m.any():
            continue
        p, q = (u[m], v[m])
        pairs.append(np.minimum(p, q).astype(np.int64) * n + np.maximum(p, q))
        saddles.append(np.minimum(d[a, b][m], d[c, e][m]))
    if pairs:
        keys = np.concatenate(pairs)
        vals = np.concatenate(saddles)
        order = np.argsort(keys)
        keys = keys[order]
        vals = vals[order]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        vals = np.maximum.reduceat(vals, starts)
        keys = keys[starts]
        uf = np.arange(n)
        yy, xx = np.nonzero(r)
        basin_ids = ids[yy, xx]
        order = np.argsort(basin_ids)
        pts = np.column_stack((xx[order], yy[order])).astype(np.int32)
        stops = np.r_[0, np.cumsum(np.bincount(basin_ids, minlength=n))]
        hulls = [cv2.convexHull(pts[stops[k]:stops[k + 1]]) for k in range(n)]
        areas = np.diff(stops).copy()

        def solidity(a, h):
            return min(1.0, a / max(1.0, cv2.contourArea(h) + cv2.arcLength(h, True) / 2 + 1))

        def find(i):
            while uf[i] != i:
                uf[i] = uf[uf[i]]
                i = uf[i]
            return i
        for j in np.argsort(-vals):
            u, v = (find(keys[j] // n), find(keys[j] % n))
            if u == v:
                continue
            hull = cv2.convexHull(np.concatenate((hulls[u], hulls[v])))
            join = solidity(areas[u] + areas[v], hull)
            before = min(solidity(areas[u], hulls[u]), solidity(areas[v], hulls[v]))
            if vals[j] >= 0.5 * min(peaks[u], peaks[v]) or join >= before:
                if peaks[u] < peaks[v]:
                    u, v = (v, u)
                uf[v] = u
                hulls[u] = hull
                areas[u] += areas[v]
        remap = np.array([find(k) for k in range(n)])
        ids[r > 0] = remap[ids[r > 0]]
    return [(ids == j).astype(np.uint8) for j in np.unique(ids[r > 0])]


def kernel(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def detect_particles(im):
    red = cv2.GaussianBlur(im[:, :, 2], (5, 5), 0)

    _, global_mask = cv2.threshold(
        red, 0, 255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )

    h, w = red.shape

    nh = math.ceil(h / 256)
    nw = math.ceil(w / 256)

    ty = np.linspace(0, h, nh + 1, dtype=int)
    tx = np.linspace(0, w, nw + 1, dtype=int)

    threshold_grid = np.empty((nh, nw), dtype=np.float32)

    for j in range(nh):
        for i in range(nw):
            tile = red[ty[j]:ty[j + 1], tx[i]:tx[i + 1]]

            threshold_grid[j, i], _ = cv2.threshold(
                tile, 0, 255,
                cv2.THRESH_BINARY | cv2.THRESH_OTSU
            )

    local = (
        red > cv2.resize(
            threshold_grid, (w, h),
            interpolation=cv2.INTER_LINEAR
        )
    ).astype(np.uint8) * 255

    candidates = []

    blackhat = cv2.morphologyEx(
        red, cv2.MORPH_BLACKHAT, kernel(15)
    )

    foreground = red[global_mask > 0]
    background = red[global_mask == 0]

    masks = [global_mask, local]

    if foreground.size and background.size:
        gap = (foreground.mean() - background.mean()) / 2

        cracks_removed = global_mask.copy()
        cracks_removed[blackhat > gap] = 0

        masks.append(cracks_removed)

    for m in masks:

        m = cv2.morphologyEx(
            m, cv2.MORPH_OPEN, kernel(7)
        )

        m = cv2.morphologyEx(
            m, cv2.MORPH_CLOSE, kernel(3)
        )

        n, l, s, _ = cv2.connectedComponentsWithStats(
            m, connectivity=8
        )

        for k, (x, y, w, h, a) in enumerate(s[1:], 1):

            if a < MIN_AREA:
                continue

            r = (
                l[y:y + h, x:x + w] == k
            ).astype(np.uint8)

            for p in split(r):

                if cv2.countNonZero(p) < MIN_AREA:
                    continue

                contours, _ = cv2.findContours(
                    p,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                for c in contours:

                    bx, by, bw, bh = cv2.boundingRect(c)

                    pad = 3

                    x0 = max(x + bx - pad, 0)
                    y0 = max(y + by - pad, 0)

                    x1 = min(
                        x + bx + bw + pad, red.shape[1]
                    )

                    y1 = min(
                        y + by + bh + pad, red.shape[0]
                    )

                    part = np.zeros(
                        (y1 - y0, x1 - x0),
                        np.uint8
                    )

                    c = c + np.array([x - x0, y - y0])

                    cv2.drawContours(
                        part,
                        [c.astype(np.int32)],
                        -1, 1, -1
                    )

                    row = measure(part, x0, y0)

                    if row is None:
                        continue

                    area = row[2]

                    hull = cv2.convexHull(c.astype(np.int32))

                    solidity = min(
                        1, area / max(1, cv2.contourArea(hull))
                    )

                    outer = cv2.dilate(
                        part, kernel(7)
                    ) - part

                    inner = part - cv2.erode(
                        part, kernel(5)
                    )

                    pix = red[y0:y1, x0:x1]

                    contrast = (
                        pix[inner > 0].mean()
                        - pix[outer > 0].mean()
                        if inner.any() and outer.any()
                        else 0
                    )

                    if contrast <= 0:
                        continue

                    fill = min(
                        1, area / (row[3] * row[4])
                    )

                    quality = (
                        contrast * solidity
                        * fill * math.sqrt(area)
                    )

                    candidates.append(
                        (quality, x0, y0, part, row)
                    )

    labels = np.zeros(red.shape, dtype=np.uint8)

    rows = []

    for score, x, y, p, row in sorted(
        candidates, key=lambda c: -c[0]
    ):

        h, w = p.shape

        reg = labels[y:y + h, x:x + w]

        if np.count_nonzero(reg[p > 0]) > row[2] / 4:
            continue

        reg[p > 0] = 1

        rows.append(row)

    return rows

def main():
    predictions = ROOT / "predictions"
    visualizations = ROOT / "visualizations"
    predictions.mkdir(exist_ok=True)
    visualizations.mkdir(exist_ok=True)

    for path in sorted((ROOT / "images").glob("*.jpg")):
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(str(path))

        rows = detect_particles(image)
        with open(predictions / (path.stem + ".csv"), "w",
                  newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "centroid_x", "centroid_y", "area_px",
                "major_axis_px", "minor_axis_px", "orientation_deg"
            ])
            writer.writerows(rows)

        result = image.copy()
        for cx, cy, area, major, minor, angle in rows:
            rect = ((cx, cy), (major, minor), angle)
            box = cv2.boxPoints(rect).astype(np.int32)
            cv2.polylines(result, [box], True, (0, 255, 0), 2)
        cv2.imwrite(str(visualizations / (path.stem + ".png")), result)
        print(path.name, "- broj cestica:", len(rows))


if __name__ == "__main__":
    main()
