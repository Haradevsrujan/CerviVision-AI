
from PIL import ImageOps
import numpy as np


def assess_quality(image):

    image = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    width, height = image.size

    gray = np.asarray(
        image.convert("L").resize((224, 224)),
        dtype=np.float32
    )

    center = gray[1:-1, 1:-1]

    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4 * center
    )

    brightness = float(gray.mean())
    contrast = float(gray.std())

    blur_score = float(laplacian.var())

    dark_fraction = float((gray <= 10).mean())
    bright_fraction = float((gray >= 245).mean())

    reasons = []

    if min(width, height) < 128:
        reasons.append("Low image resolution")

    if contrast < 8:
        reasons.append("Blank or low contrast image")

    if brightness < 20 or dark_fraction > .90:
        reasons.append("Extremely dark image")

    if brightness > 240 or bright_fraction > .90:
        reasons.append("Extremely overexposed image")

    if blur_score < 8:
        reasons.append("Possible severe blur")

    return {
        "accepted": not reasons,
        "width": width,
        "height": height,
        "brightness": brightness,
        "contrast": contrast,
        "blur_score": blur_score,
        "reasons": reasons,
        "heuristic_only": True
    }
