"""Count visible dice pips or objects of a selected color in a still image."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


HSV_RANGES = {
    "orange": [(5, 25)],
    "red": [(0, 4), (170, 179)],
    "green": [(36, 90)],
    "blue": [(95, 135)],
}


def external_contours(mask):
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return contours


def dice_pips(image):
    """Find dark, compact contours inside the largest bright die face."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 0)
    _, bright = cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    faces = external_contours(bright)
    if not faces:
        raise ValueError("No bright die face found.")

    face = max(faces, key=cv.contourArea)
    area = cv.contourArea(face)
    if not 0.05 * gray.size <= area <= 0.90 * gray.size:
        raise ValueError("Expected one bright die face on a darker background.")

    face_mask = np.zeros_like(gray)
    cv.drawContours(face_mask, [face], -1, 255, cv.FILLED)
    _, _, width, height = cv.boundingRect(face)
    radius = max(1, round(0.025 * min(width, height)))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    interior = cv.erode(face_mask, kernel)
    _, dark = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)

    pips = []
    for contour in external_contours(cv.bitwise_and(dark, interior)):
        pip_area = cv.contourArea(contour)
        if not 0.002 * area <= pip_area <= 0.08 * area:
            continue
        length = cv.arcLength(contour, True)
        if length and 4 * np.pi * pip_area / length**2 >= 0.55:
            pips.append(contour)
    return pips


def colored_objects(image, color, min_area):
    """Count separated objects via an HSV mask and minimum contour area."""
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for low, high in HSV_RANGES[color]:
        band = cv.inRange(hsv, (low, 100, 65), (high, 255, 255))
        mask = cv.bitwise_or(mask, band)
    return [c for c in external_contours(mask) if cv.contourArea(c) >= min_area]


def annotate(image, contours, label):
    result = image.copy()
    thickness = max(1, round(min(image.shape[:2]) / 180))
    for contour in contours:
        cv.drawContours(result, [contour], -1, (232, 199, 31), thickness)
    caption = f"{label}  |  {len(contours)}"
    scale = min(0.82, image.shape[1] / 370)
    (width, height), baseline = cv.getTextSize(caption, cv.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv.rectangle(result, (0, 0), (width + 20, height + baseline + 14), (39, 31, 23), cv.FILLED)
    cv.putText(result, caption, (10, height + 6), cv.FONT_HERSHEY_SIMPLEX, scale,
               (255, 255, 255), 2, cv.LINE_AA)
    return result


def load_image(path):
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv.imdecode(raw, cv.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_image(path, image):
    suffix = path.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Output must have a .png, .jpg or .jpeg extension.")
    success, data = cv.imencode(suffix, image)
    if not success:
        raise ValueError(f"Cannot encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    dice = modes.add_parser("dice", help="Count dark pips on one light die face.")
    color = modes.add_parser("color", help="Count separated objects of one color.")
    for mode in (dice, color):
        mode.add_argument("image", type=Path)
        mode.add_argument("--out", type=Path, help="Save an annotated image.")
    color.add_argument("--color", choices=HSV_RANGES, default="orange")
    color.add_argument("--min-area", type=int, default=120, help="Minimum contour area in pixels².")
    args = parser.parse_args()

    if args.mode == "color" and args.min_area < 1:
        color.error("--min-area must be positive.")
    if args.out and args.out.resolve() == args.image.resolve():
        parser.error("--out must be different from the input image.")

    try:
        image = load_image(args.image)
        if args.mode == "dice":
            contours = dice_pips(image)
            label = "Dice pips"
        else:
            contours = colored_objects(image, args.color, args.min_area)
            label = f"{args.color.capitalize()} objects"
        if args.out:
            write_image(args.out, annotate(image, contours, label))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(len(contours))


if __name__ == "__main__":
    main()
