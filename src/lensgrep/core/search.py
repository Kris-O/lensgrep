"""FAISS-based face similarity search."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .db import Database
from .paths import faiss_ids_path, faiss_path


class FaceIndex:
    """Wraps a FAISS index of L2-normalized 512-d face embeddings.

    Cosine similarity = inner product on normalized vectors.
    """

    def __init__(self):
        import faiss

        self.faiss = faiss
        self.index: faiss.Index | None = None
        self.face_ids: np.ndarray | None = None  # parallel to index rows

    def build(self, db: Database) -> int:
        ids, embs = db.all_face_embeddings()
        if not ids:
            return 0
        embs = embs.astype(np.float32)
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
        d = embs.shape[1]
        index = self.faiss.IndexFlatIP(d)
        index.add(embs)
        self.index = index
        self.face_ids = np.array(ids, dtype=np.int64)
        return len(ids)

    def save(self, path: Path | None = None, ids_path: Path | None = None) -> None:
        if self.index is None or self.face_ids is None:
            raise RuntimeError("Index not built")
        path = path or faiss_path()
        ids_path = ids_path or faiss_ids_path()
        self.faiss.write_index(self.index, str(path))
        self.face_ids.tofile(ids_path)

    def load(self, path: Path | None = None, ids_path: Path | None = None) -> None:
        path = path or faiss_path()
        ids_path = ids_path or faiss_ids_path()
        self.index = self.faiss.read_index(str(path))
        self.face_ids = np.fromfile(ids_path, dtype=np.int64)

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        """Return [(face_id, cosine_sim), ...] sorted by similarity desc."""
        if self.index is None or self.face_ids is None:
            raise RuntimeError("Index not built/loaded")
        q = query.astype(np.float32).reshape(1, -1)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        sims, idxs = self.index.search(q, k)
        out: list[tuple[int, float]] = []
        for i, s in zip(idxs[0], sims[0], strict=True):
            if i < 0:
                continue
            out.append((int(self.face_ids[i]), float(s)))
        return out
