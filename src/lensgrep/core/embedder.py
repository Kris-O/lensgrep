"""InsightFace wrapper — face detection + ArcFace embedding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from insightface.app import FaceAnalysis


@dataclass
class DetectedFace:
    bbox: tuple[int, int, int, int]
    det_score: float
    embedding: np.ndarray
    sharpness: float
    face_area: float
    face_w: int
    face_h: int
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    gender: int | None = None
    age: float | None = None


def _laplacian_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class Embedder:
    """Lazy-init wrapper around InsightFace buffalo_l.

    First call downloads ~280MB of models to ~/.insightface/models/buffalo_l/.
    """

    def __init__(self, model_name: str = "buffalo_l", det_size: int = 640, gpu: bool = True):
        self.model_name = model_name
        self.det_size = det_size
        self.gpu = gpu
        self._app: FaceAnalysis | None = None

    def _ensure(self) -> FaceAnalysis:
        if self._app is not None:
            return self._app
        from insightface.app import FaceAnalysis

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.gpu
            else ["CPUExecutionProvider"]
        )
        app = FaceAnalysis(name=self.model_name, providers=providers)
        app.prepare(ctx_id=0, det_size=(self.det_size, self.det_size))
        self._app = app
        return app

    def detect(self, img_bgr: np.ndarray, min_face_px: int = 40) -> list[DetectedFace]:
        """Run detection + embedding. Returns [] when the image legitimately
        has no detectable faces. Propagates exceptions (model init failure,
        provider error, etc.) so callers can distinguish "no faces here" from
        "the detector itself failed and we should NOT persist a face_count=0
        row that incremental scans would later skip forever."
        """
        h, w = img_bgr.shape[:2]
        raw_faces = self._ensure().get(img_bgr)
        if not raw_faces:
            return []
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        out: list[DetectedFace] = []
        for face in raw_faces:
            x1, y1, x2, y2 = (int(v) for v in face.bbox)
            fw, fh = x2 - x1, y2 - y1
            if fw < min_face_px or fh < min_face_px:
                continue
            y1c, y2c = max(0, y1), min(h, y2)
            x1c, x2c = max(0, x1), min(w, x2)
            patch = gray[y1c:y2c, x1c:x2c]
            sharp = _laplacian_var(patch) if patch.size else 0.0
            pose = getattr(face, "pose", None)
            out.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    det_score=float(face.det_score),
                    embedding=face.embedding.astype(np.float32),
                    sharpness=sharp,
                    face_area=(fw * fh) / (w * h),
                    face_w=fw,
                    face_h=fh,
                    yaw=float(pose[1]) if pose is not None else None,
                    pitch=float(pose[0]) if pose is not None else None,
                    roll=float(pose[2]) if pose is not None else None,
                    gender=int(face.gender) if hasattr(face, "gender") else None,
                    age=float(face.age) if hasattr(face, "age") else None,
                )
            )
        return out
