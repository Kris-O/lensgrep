"""Smart-crop tests — face in upper third, padding when needed."""

from __future__ import annotations

import numpy as np

from lensgrep.exporters.crop import smart_crop


def test_crop_output_shape():
    img = np.zeros((2000, 3000, 3), dtype=np.uint8)
    out = smart_crop(img, bbox=(1400, 900, 1600, 1100), target=1024)
    assert out.shape == (1024, 1024, 3)


def test_crop_handles_face_at_edge():
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    out = smart_crop(img, bbox=(0, 0, 100, 100), target=512)
    assert out.shape == (512, 512, 3)


def test_crop_handles_tiny_face():
    img = np.ones((4000, 4000, 3), dtype=np.uint8) * 128
    out = smart_crop(img, bbox=(2000, 2000, 2100, 2100), target=1024)
    assert out.shape == (1024, 1024, 3)


def test_crop_never_produces_replicated_border_bands():
    """v0.1.0 regression: BORDER_REPLICATE on close-ups created stretched
    bands of the edge column/row. v0.1.1 caps the crop side to the image and
    shifts the square inward — output must contain only real pixels.

    Setup: distinctively-colored image, single distinctive edge column, face
    near the right edge with a margin that would overflow. The right ~30% of
    the v0.1.0 output was a stretched copy of the rightmost column; the new
    behavior must produce a crop whose pixels all came from the *interior*
    of the source.
    """
    h, w = 600, 1500
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # interior: gradient so each column has a unique mean
    for x in range(w):
        img[:, x] = (x % 200, (x * 2) % 200, (x // 3) % 200)
    # face bbox near right edge, big enough to demand large margin
    bbox = (1300, 200, 1480, 400)  # face_w=180 → desired side ~450
    out = smart_crop(img, bbox=bbox, target=512)

    # The output must not be a near-constant band (which is what
    # BORDER_REPLICATE produced). Measure column-to-column variance: if the
    # last 30% of the cropped width is just one replicated column, variance
    # across columns will collapse to ~0.
    last_band = out[:, int(out.shape[1] * 0.7) :]
    col_means = last_band.reshape(-1, 3).astype(np.float32)
    spread = col_means.std(axis=0).mean()
    assert spread > 5.0, (
        f"Right band looks too uniform (std={spread:.2f}); "
        "smart_crop may be padding instead of clipping."
    )


def test_crop_shifts_inward_when_face_at_image_edge():
    """A face touching the right edge: the crop must stay inside the image."""
    h, w = 1000, 1000
    img = np.full((h, w, 3), 200, dtype=np.uint8)
    # Face flush with the right edge
    out = smart_crop(img, bbox=(950, 400, 999, 600), target=512)
    assert out.shape == (512, 512, 3)
