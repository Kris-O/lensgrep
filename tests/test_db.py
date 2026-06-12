"""Database smoke tests — no models needed, fast."""

from __future__ import annotations

import numpy as np
import pytest

from lensgrep.core.db import Database, blob_to_embedding, embedding_to_blob


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


def test_embedding_roundtrip():
    emb = np.random.randn(512).astype(np.float32)
    blob = embedding_to_blob(emb)
    back = blob_to_embedding(blob)
    assert back.shape == (512,)
    np.testing.assert_allclose(back, emb)


def test_upsert_image(db):
    iid = db.upsert_image(path="/tmp/x.jpg", mtime=123.0, size=1000, width=800, height=600)
    assert iid > 0

    iid2 = db.upsert_image(path="/tmp/x.jpg", mtime=124.0, size=1100)
    assert iid2 == iid  # same path → same id

    row = db.get_image_by_path("/tmp/x.jpg")
    assert row is not None
    assert row.mtime == 124.0
    assert row.width == 800  # COALESCE keeps old


def test_needs_rescan(db):
    db.upsert_image(path="/tmp/y.jpg", mtime=100.0, size=500)
    assert not db.needs_rescan("/tmp/y.jpg", 100.0)
    assert db.needs_rescan("/tmp/y.jpg", 101.0)
    assert db.needs_rescan("/tmp/never_seen.jpg", 50.0)


def test_insert_face_and_query(db):
    iid = db.upsert_image(path="/tmp/z.jpg", mtime=1.0, size=1)
    emb = np.random.randn(512).astype(np.float32)
    fid = db.insert_face(
        image_id=iid,
        bbox=(10, 20, 110, 120),
        det_score=0.95,
        sharpness=300.0,
        face_area=0.05,
        embedding=emb,
    )
    assert fid > 0

    ids, mat = db.all_face_embeddings()
    assert ids == [fid]
    assert mat.shape == (1, 512)
    np.testing.assert_allclose(mat[0], emb)


def test_persons(db):
    iid = db.upsert_image(path="/tmp/a.jpg", mtime=1.0, size=1)
    emb = np.random.randn(512).astype(np.float32)
    fid = db.insert_face(
        image_id=iid,
        bbox=(0, 0, 50, 50),
        det_score=0.9,
        sharpness=200.0,
        face_area=0.02,
        embedding=emb,
    )
    pid = db.upsert_person("Alice")
    db.assign_person_to_face(fid, pid)
    db.set_face_count(iid, 1)

    p = db.get_person("Alice")
    assert p is not None
    assert p.face_count == 1


def test_stats_empty(db):
    s = db.stats()
    assert s == {
        "images": 0,
        "images_with_faces": 0,
        "faces": 0,
        "persons": 0,
        "clusters": 0,
        "unassigned": 0,
        "hashed_images": 0,
    }
