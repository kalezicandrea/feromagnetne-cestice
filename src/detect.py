import cv2
import numpy as np
import csv
from pathlib import Path


def kernel(k):
    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (k, k)
    )


def clean(mask, opening):
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel(opening)
    )

    return cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel(3)
    )


def segment(img):
    red = cv2.medianBlur(img[:, :, 2], 5)
    green = cv2.medianBlur(img[:, :, 1], 5)

    t, _ = cv2.threshold(
        red, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    _, global_mask = cv2.threshold(
        red, int(0.95 * t), 255,
        cv2.THRESH_BINARY
    )

    masks = []

    for block, c, opening in [
        (51, 16, 7),
        (81, 8, 7),
        (121, 0, 5),
        (81, 0, 3),
        (31, 16, 7),
        (51, 8, 3)
    ]:
        local = cv2.adaptiveThreshold(
            green, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, block, c
        )

        mask = cv2.bitwise_and(global_mask, local)
        masks.append(clean(mask, opening))

    for k, threshold in [
        (15, 28), (25, 40), (11, 23)
    ]:
        closed = cv2.morphologyEx(
            red, cv2.MORPH_CLOSE, kernel(k)
        )

        cracks = cv2.subtract(closed, red)

        local = (
            cracks < threshold
        ).astype(np.uint8) * 255

        mask = cv2.bitwise_and(global_mask, local)
        masks.append(clean(mask, 7))

    masks.append(clean(global_mask, 7))

    return red, green, masks


def detect_particles(img):
    red, green, masks = segment(img)

    gray = (red.astype(np.float32) + green) / 2

    candidates = []

    for n, mask in enumerate(masks):

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            x, y, w, h = cv2.boundingRect(contour)

            if w * h < 100:
                continue

            x0 = max(0, x - 6)
            y0 = max(0, y - 6)

            x1 = min(img.shape[1], x + w + 6)
            y1 = min(img.shape[0], y + h + 6)

            part = np.zeros(
                (y1 - y0, x1 - x0),
                np.uint8
            )

            cv2.drawContours(
                part,
                [contour - [x0, y0]],
                -1, 1, -1
            )

            area = int(part.sum())

            if area < 100:
                continue

            rect = cv2.minAreaRect(contour)

            (cx, cy), (a, b), angle = rect

            if min(a, b) <= 0:
                continue

            inner = part - cv2.erode(
                part, kernel(5)
            )

            outer = cv2.dilate(
                part, kernel(7)
            ) - part

            pixels = gray[y0:y1, x0:x1]

            contrast = (
                pixels[inner > 0].mean()
                - pixels[outer > 0].mean()
                if inner.any() and outer.any()
                else 0
            )

            if contrast < 0:
                continue

            fill = min(1, area / (a * b))

            hull_area = cv2.contourArea(
                cv2.convexHull(contour)
            )

            solidity = min(
                1, area / max(1, hull_area)
            )

            score = (
                contrast / 50
                + (fill + solidity) / 2
                + 0.10 * np.log(
                    min(4000, max(100, area)) / 100
                )
                + 0.10 * (n == 1)
            )

            if b > a:
                angle += 90

            row = [
                cx, cy, area,
                max(a, b),
                min(a, b),
                angle % 180
            ]

            candidates.append(
                (score, x0, y0, part, row, rect)
            )

    occupied = np.zeros(
        img.shape[:2], np.uint8
    )

    rows = []
    result = img.copy()

    for score, x, y, part, row, rect in sorted(
        candidates,
        key=lambda item: item[0],
        reverse=True
    ):

        h, w = part.shape

        region = occupied[y:y+h, x:x+w]

        if (region * part).sum() > 0.12 * row[2]:
            continue

        region[part > 0] = 1

        rows.append(row)

        box = cv2.boxPoints(rect).astype(np.int32)

        cv2.polylines(
            result, [box],
            True, (0, 255, 0), 2
        )

    return rows, result


def main():
    Path('predictions').mkdir(exist_ok=True)
    Path('visualizations').mkdir(exist_ok=True)

    for path in sorted(Path('images').glob('*.jpg')):

        img = cv2.imread(str(path))

        if img is None:
            raise FileNotFoundError(str(path))

        rows, result = detect_particles(img)

        with open(
            Path('predictions') / (path.stem + '.csv'),
            'w', newline='', encoding='utf-8'
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                'centroid_x',
                'centroid_y',
                'area_px',
                'major_axis_px',
                'minor_axis_px',
                'orientation_deg'
            ])

            writer.writerows(rows)

        cv2.imwrite(
            str(Path('visualizations') /
                (path.stem + '.png')),
            result
        )

        print(path.name, '- broj cestica:', len(rows))


if __name__ == '__main__':
    main()