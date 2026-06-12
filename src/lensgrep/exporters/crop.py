"""Smart crop: face in upper third, square output, never pads beyond image."""

from __future__ import annotations

import cv2
import numpy as np


def smart_crop(
    img: np.ndarray,
    bbox: tuple[int, int, int, int],
    target: int = 1024,
    margin: float = 2.5,
    rule_of_thirds: float = 0.18,
) -> np.ndarray:
    """Crop a `target`x`target` square around the face.

    margin: side-length multiplier of face width (best-effort — capped to the
    largest square the source image can supply).
    rule_of_thirds: how far below face center to place crop center
    (0=centered, 0.18=upper third).

    Never pads outside the source image. If the ideal square would extend past
    the edges, the side is capped to the smaller image dimension and the
    square is shifted *inward* to fit — the face may drift slightly from the
    rule-of-thirds position, but the output contains only real pixels. This
    avoids the BORDER_REPLICATE bands that earlier versions produced for
    close-ups or faces near the image edge.
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    fw = x2 - x1
    fh = y2 - y1
    fcx = (x1 + x2) / 2
    fcy = (y1 + y2) / 2

    desired = int(max(margin * fw, (margin + 0.7) * fh))
    side = max(1, min(desired, min(w, h)))

    cx = fcx
    cy = fcy + rule_of_thirds * side

    cx1 = cx - side / 2
    cy1 = cy - side / 2

    # Shift the square *inward* instead of padding when it would overflow.
    if cx1 < 0:
        cx1 = 0
    elif cx1 + side > w:
        cx1 = w - side
    if cy1 < 0:
        cy1 = 0
    elif cy1 + side > h:
        cy1 = h - side

    cx1_i = int(round(cx1))
    cy1_i = int(round(cy1))
    crop = img[cy1_i : cy1_i + side, cx1_i : cx1_i + side]
    if crop.shape[0] != target or crop.shape[1] != target:
        crop = cv2.resize(crop, (target, target), interpolation=cv2.INTER_AREA)
    return crop
