"""Refine tagged persons by comparing faces to a quality-picked anchor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Fine-grained bins concentrated in the ArcFace same-person decision zone
# (~0.4-0.8), recovered from the original refine_by_similarity.py. The whole
# point of the dry-run histogram is to help the operator pick a threshold, so
# resolution matters exactly where the keep/drop boundary lives.
_HISTOGRAM_EDGES = np.array(
    [-1.01, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.01],
    dtype=np.float32,
)
_HISTOGRAM_LABELS = (
    "<0.20",
    "0.20-0.30",
    "0.30-0.40",
    "0.40-0.45",
    "0.45-0.50",
    "0.50-0.55",
    "0.55-0.60",
    "0.60-0.65",
    "0.65-0.70",
    "0.70-0.75",
    "0.75-0.80",
    ">=0.80",
)


@dataclass(frozen=True)
class RefineFace:
    id: int
    embedding: np.ndarray
    det_score: float
    sharpness: float
    face_area: float


@dataclass(frozen=True)
class SimilarityBin:
    label: str
    count: int


@dataclass(frozen=True)
class RefineResult:
    anchor_face_id: int | None
    similarities: list[tuple[int, float]]
    histogram: list[SimilarityBin]
    kept: int
    dropped: int
    dropped_face_ids: tuple[int, ...]


def quality_score(det_score: float, sharpness: float, face_area: float) -> float:
    """Recovered refine quality formula used to select the anchor face."""
    return det_score * 0.4 + min(sharpness / 500.0, 1.0) * 0.4 + min(face_area / 0.08, 1.0) * 0.2


def _normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / (norms + 1e-9)


def _build_histogram(similarities: np.ndarray) -> list[SimilarityBin]:
    counts, _ = np.histogram(similarities, bins=_HISTOGRAM_EDGES)
    return [
        SimilarityBin(label=label, count=int(count))
        for label, count in zip(_HISTOGRAM_LABELS, counts, strict=True)
    ]


def plan_refine(faces: list[RefineFace], threshold: float) -> RefineResult:
    """Plan which tagged faces should be kept vs untagged."""
    if not faces:
        return RefineResult(
            anchor_face_id=None,
            similarities=[],
            histogram=_build_histogram(np.empty(0, dtype=np.float32)),
            kept=0,
            dropped=0,
            dropped_face_ids=(),
        )

    embs = np.stack([face.embedding for face in faces]).astype(np.float32)
    embs = _normalize_rows(embs)
    qualities = np.array(
        [quality_score(face.det_score, face.sharpness, face.face_area) for face in faces],
        dtype=np.float32,
    )

    anchor_idx = int(np.argmax(qualities))
    sims = np.clip(embs @ embs[anchor_idx], -1.0, 1.0)

    similarities = [(face.id, float(sim)) for face, sim in zip(faces, sims, strict=True)]
    dropped_face_ids = tuple(face_id for face_id, sim in similarities if sim < threshold)
    dropped = len(dropped_face_ids)

    return RefineResult(
        anchor_face_id=faces[anchor_idx].id,
        similarities=similarities,
        histogram=_build_histogram(sims),
        kept=len(faces) - dropped,
        dropped=dropped,
        dropped_face_ids=dropped_face_ids,
    )
