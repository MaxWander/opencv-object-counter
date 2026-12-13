"""Generate deterministic examples and compare detections with known counts."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from count_objects import annotate, colored_objects, dice_pips, write_image


PIP_LAYOUTS = {
    1: [(0, 0)],
    2: [(-1, -1), (1, 1)],
    3: [(-1, -1), (0, 0), (1, 1)],
    4: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
    5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
    6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)],
}


def die_image(count, tilt):
    image = np.full((300, 450, 3), (53, 46, 38), dtype=np.uint8)
    if tilt:
        shade = np.linspace(181, 244, 180, dtype=np.uint8)[None, :, None]
        image[62:242, 135:315] = shade
    else:
        image[62:242, 135:315] = (230, 238, 245)
    for x, y in PIP_LAYOUTS[count]:
        cv.circle(image, (225 + x * 53, 152 + y * 53), 11,
                  (24, 25, 32), cv.FILLED, cv.LINE_AA)
    if tilt:
        matrix = cv.getRotationMatrix2D((225, 152), tilt, 1)
        image = cv.warpAffine(image, matrix, (450, 300), borderValue=(53, 46, 38))
        rng = np.random.default_rng(42 + count)
        noise = rng.normal(0, 4, image.shape)
        image = np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)
    return image


def colored_scene(color, count):
    image = np.full((300, 450, 3), (57, 48, 40), dtype=np.uint8)
    targets = {"orange": (0, 139, 255), "red": (44, 35, 241),
               "green": (72, 196, 24), "blue": (244, 113, 28)}
    distractors = [(92, 83, "blue"), (360, 85, "green"), (352, 217, "red")]
    for x, y, other in distractors:
        shade = targets[other] if other != color else (160, 160, 160)
        cv.circle(image, (x, y), 19, shade, cv.FILLED, cv.LINE_AA)
    positions = [(180, 95), (258, 105), (164, 196), (250, 198), (87, 206)]
    for i, center in enumerate(positions[:count]):
        cv.circle(image, center, 15 + i, targets[color], cv.FILLED, cv.LINE_AA)
    for x, y in [(46, 141), (401, 57), (395, 161)]:
        cv.circle(image, (x, y), 2, targets[color], cv.FILLED)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = []
    for angle in (0, 17):
        for expected in PIP_LAYOUTS:
            image = die_image(expected, angle)
            contours = dice_pips(image)
            results.append(("dice", f"pips-{expected}-tilt-{angle}", expected, len(contours)))
            if expected == 5 and angle == 17:
                write_image(args.out / "dice-input.png", image)
                write_image(args.out / "dice-result.png", annotate(image, contours, "Dice pips"))

    for color, expected in [("orange", 4), ("red", 2), ("green", 3), ("blue", 5), ("orange", 0)]:
        image = colored_scene(color, expected)
        contours = colored_objects(image, color, 120)
        results.append(("color", f"{color}-{expected}", expected, len(contours)))
        if color == "orange" and expected == 4:
            write_image(args.out / "color-input.png", image)
            write_image(args.out / "color-result.png", annotate(image, contours, "Orange objects"))

    with (args.out / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("mode", "case", "expected", "detected"))
        writer.writerows(results)
    passed = sum(expected == detected for _, _, expected, detected in results)
    print(f"{passed}/{len(results)} synthetic cases matched")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
