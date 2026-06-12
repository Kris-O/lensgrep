"""Smart crop: face in upper third, square output."""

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

    margin: side-length multiplier of face width.
    rule_of_thirds: how far below face center to place crop center (0=centered, 0.18=upper third).
    Pads with replicated borders if crop extends outside image.
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    fw = x2 - x1
    fh = y2 - y1
    fcx = (x1 + x2) / 2
    fcy = (y1 + y2) / 2
    side = int(max(margin * fw, (margin + 0.7) * fh))

    cx = fcx
    cy = fcy + rule_of_thirds * side

    cx1 = int(round(cx - side / 2))
    cy1 = int(round(cy - side / 2))
    cx2 = cx1 + side
    cy2 = cy1 + side

    pad_l = max(0, -cx1)
    pad_t = max(0, -cy1)
    pad_r = max(0, cx2 - w)
    pad_b = max(0, cy2 - h)
    if pad_l or pad_t or pad_r or pad_b:
        img = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        cx1 += pad_l
        cx2 += pad_l
        cy1 += pad_t
        cy2 += pad_t

    crop = img[cy1:cy2, cx1:cx2]
    if crop.shape[0] != target or crop.shape[1] != target:
        crop = cv2.resize(crop, (target, target), interpolation=cv2.INTER_AREA)
    return crop
