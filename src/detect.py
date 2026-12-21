import cv2
import numpy as np
import csv
from pathlib import Path


def segment(img):
    # Izdvajanje crvenog kanala
    red = img[:, :, 2]

    # Median filter
    filtered = cv2.medianBlur(red, 5)

    # Automatsko odredjivanje globalnog praga
    t, _ = cv2.threshold(
        filtered, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    _, mask = cv2.threshold(
        filtered, int(0.95 * t),
        255, cv2.THRESH_BINARY
    )

    # Strukturni elementi
    se_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7)
    )

    se_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    # Morfolosko otvaranje i zatvaranje
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, se_open
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, se_close
    )

    # Popunjavanje rupa unutar spoljasnjih kontura
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    filled = np.zeros_like(mask)

    cv2.drawContours(
        filled, contours, -1, 255, cv2.FILLED
    )

    return filled


def detect_particles(img, mask):
    # Izdvajanje povezanih komponenti
    n, labels, stats, centers = \
        cv2.connectedComponentsWithStats(mask)

    rows = []
    result = img.copy()

    for i in range(1, n):
        x, y, w, h, area = stats[i]

        # Eliminisanje premalih regiona
        if area < 100:
            continue

        # Izdvajanje pojedinacne komponente
        component = (
            labels[y:y+h, x:x+w] == i
        ).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            component,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contour = max(contours, key=cv2.contourArea)

        contour = contour + np.array(
            [x, y], dtype=np.int32
        )

        # Rotirani bounding box
        rect = cv2.minAreaRect(contour)

        (cx, cy), (a, b), angle = rect

        if min(a, b) <= 0:
            continue

        major = max(a, b)
        minor = min(a, b)

        # Ugao duze stranice pravougaonika
        if b > a:
            angle += 90

        angle %= 180

        # Podaci za CSV
        rows.append([
            cx, cy, int(area),
            major, minor, angle
        ])

        # Iscrtavanje pravougaonika
        box = cv2.boxPoints(rect).astype(np.int32)

        cv2.polylines(
            result, [box], True, (0, 255, 0), 2
        )

    return rows, result


def main():
    Path('predictions').mkdir(exist_ok=True)
    Path('visualizations').mkdir(exist_ok=True)

    # Obrada svih JPG slika
    for path in sorted(Path('images').glob('*.jpg')):

        img = cv2.imread(str(path))

        if img is None:
            raise FileNotFoundError(str(path))

        mask = segment(img)
        rows, result = detect_particles(img, mask)

        # Generisanje CSV fajla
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

        # Cuvanje slike sa detektovanim cesticama
        cv2.imwrite(
            str(Path('visualizations') /
                (path.stem + '.png')),
            result
        )

        print(path.name, '- broj cestica:', len(rows))


if __name__ == '__main__':
    main()