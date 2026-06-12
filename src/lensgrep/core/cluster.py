"""DBSCAN clustering of face embeddings."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN

from .db import Database


def normalize(embs: np.ndarray) -> np.ndarray:
    return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)


def cluster_all(
    db: Database,
    eps: float = 0.35,
    min_samples: int = 5,
) -> dict[int, int]:
    """Cluster all faces in DB by ArcFace cosine distance.

    Returns: {cluster_id: count}.  Cluster -1 = noise.
    Writes cluster_id back to faces table.
    """
    ids, embs = db.all_face_embeddings()
    if not ids:
        return {}
    embs = normalize(embs.astype(np.float32))
    db_clust = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine", n_jobs=-1)
    labels = db_clust.fit_predict(embs)

    counts: dict[int, int] = {}
    for lab in labels:
        counts[int(lab)] = counts.get(int(lab), 0) + 1

    with db.tx():
        db.set_cluster_ids(zip(ids, (int(x) for x in labels), strict=True))
        # Carry forward any existing person_id assignments to faces that just
        # joined a named cluster on this scan. Without this, an incremental
        # scan can index new photos of a tagged person but find/export/lora
        # won't see them until the user manually re-runs `lensgrep name`.
        db.propagate_persons_through_clusters()

    return counts
