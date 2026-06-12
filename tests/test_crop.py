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
