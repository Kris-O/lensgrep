"""Coverage for FAISS-backed face search."""

from __future__ import annotations

import numpy as np
import pytest

from lensgrep.core.db import Database
from lensgrep.core.search import FaceIndex


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


def _vec(*entries: tuple[int, float]) -> np.ndarray:
    vec = np.zeros(512, dtype=np.float32)
    for idx, value in entries:
        vec[idx] = value
    return vec


def _insert_face(db: Database, image_path: str, embedding: np.ndarray) -> int:
    image_id = db.upsert_image(path=image_path, mtime=1.0, size=100)
    return db.insert_face(
        image_id=image_id,
        bbox=(0, 0, 10, 10),
        det_score=0.9,
        sharpness=100.0,
        face_area=0.01,
        embedding=embedding,
    )


def test_build_empty_db_is_a_safe_noop(db, tmp_path):
    index = FaceIndex()

    assert index.build(db) == 0

    fid = _insert_face(db, str(tmp_path / "after_empty.jpg"), _vec((0, 1.0)))
    assert index.build(db) == 1

    [(result_id, score)] = index.search(_vec((0, 1.0)), k=5)
    assert result_id == fid
    assert score == pytest.approx(1.0, abs=1e-6)


def test_search_returns_descending_cosine_scores_and_skips_padding(db, tmp_path):
    fid_exact = _insert_face(db, str(tmp_path / "exact.jpg"), _vec((0, 1.0)))
    fid_angled = _insert_face(db, str(tmp_path / "angled.jpg"), _vec((0, 1.0), (1, 1.0)))
    fid_ortho = _insert_face(db, str(tmp_path / "ortho.jpg"), _vec((1, 1.0)))

    index = FaceIndex()
    assert index.build(db) == 3

    results = index.search(_vec((0, 1.0)), k=10)

    assert [face_id for face_id, _ in results] == [fid_exact, fid_angled, fid_ortho]
    assert len(results) == 3
    assert all(face_id >= 0 for face_id, _ in results)
    sims = [score for _, score in results]
    assert sims == sorted(sims, reverse=True)
    assert sims[0] == pytest.approx(1.0, abs=1e-6)
    assert sims[1] == pytest.approx(1 / np.sqrt(2), abs=1e-6)
    assert sims[2] == pytest.approx(0.0, abs=1e-6)


def test_search_normalizes_parallel_vectors(db, tmp_path):
    fid = _insert_face(db, str(tmp_path / "parallel.jpg"), _vec((0, 3.0)))
    index = FaceIndex()
    index.build(db)

    [(result_id, score)] = index.search(_vec((0, 99.0)), k=1)

    assert result_id == fid
    assert score == pytest.approx(1.0, abs=1e-6)


def test_save_and_load_round_trip_search_results(db, tmp_path):
    _insert_face(db, str(tmp_path / "one.jpg"), _vec((0, 1.0), (1, 1.0)))
    _insert_face(db, str(tmp_path / "two.jpg"), _vec((1, 1.0)))
    _insert_face(db, str(tmp_path / "three.jpg"), _vec((2, 1.0)))

    index = FaceIndex()
    assert index.build(db) == 3
    before = index.search(_vec((0, 1.0), (1, 0.5)), k=3)
    expected_ids = index.face_ids.copy()

    faiss_path = tmp_path / "faces.faiss"
    ids_path = tmp_path / "faces.ids"
    index.save(faiss_path, ids_path)

    restored = FaceIndex()
    restored.load(faiss_path, ids_path)
    after = restored.search(_vec((0, 1.0), (1, 0.5)), k=3)

    assert restored.face_ids is not None
    assert restored.face_ids.tolist() == expected_ids.tolist()
    assert [face_id for face_id, _ in after] == [face_id for face_id, _ in before]
    np.testing.assert_allclose(
        [score for _, score in after],
        [score for _, score in before],
        atol=1e-6,
    )


def test_save_and_search_require_built_index(tmp_path):
    index = FaceIndex()

    with pytest.raises(RuntimeError, match="Index not built"):
        index.save(tmp_path / "faces.faiss", tmp_path / "faces.ids")

    with pytest.raises(RuntimeError, match="Index not built/loaded"):
        index.search(_vec((0, 1.0)), k=1)
