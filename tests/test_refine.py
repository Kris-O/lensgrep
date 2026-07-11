"""Coverage for anchor-based person tag refinement."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from typer.testing import CliRunner

from lensgrep.cli import app
from lensgrep.core.db import Database
from lensgrep.core.refine import RefineFace, plan_refine

runner = CliRunner()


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


def _insert_person_face(
    db: Database,
    person_id: int,
    path: str,
    embedding: np.ndarray,
    *,
    det_score: float,
    sharpness: float,
    face_area: float,
    cluster_id: int | None = None,
) -> int:
    image_id = db.upsert_image(path=path, mtime=1.0, size=100)
    face_id = db.insert_face(
        image_id=image_id,
        bbox=(0, 0, 10, 10),
        det_score=det_score,
        sharpness=sharpness,
        face_area=face_area,
        embedding=embedding,
    )
    db.assign_person_to_face(face_id, person_id)
    if cluster_id is not None:
        db.conn.execute("UPDATE faces SET cluster_id=? WHERE id=?", (cluster_id, face_id))
    db.set_face_count(image_id, 1)
    return face_id


def _seed_refine_fixture(db: Database, tmp_path) -> tuple[int, dict[str, int]]:
    pid = db.upsert_person("Alice")
    face_ids = {
        "anchor": _insert_person_face(
            db,
            pid,
            str(tmp_path / "anchor.jpg"),
            _vec((0, 1.0), (1, 0.02)),
            det_score=0.98,
            sharpness=520.0,
            face_area=0.09,
            cluster_id=11,
        ),
        "near": _insert_person_face(
            db,
            pid,
            str(tmp_path / "near.jpg"),
            _vec((0, 1.0), (1, 0.04)),
            det_score=0.90,
            sharpness=350.0,
            face_area=0.07,
            cluster_id=11,
        ),
        "mid": _insert_person_face(
            db,
            pid,
            str(tmp_path / "mid.jpg"),
            _vec((0, 0.70), (1, float(np.sqrt(1.0 - 0.49)))),
            det_score=0.88,
            sharpness=280.0,
            face_area=0.05,
            cluster_id=22,
        ),
        "outlier": _insert_person_face(
            db,
            pid,
            str(tmp_path / "outlier.jpg"),
            _vec((1, 1.0)),
            det_score=0.85,
            sharpness=250.0,
            face_area=0.05,
            cluster_id=33,
        ),
        "opposite": _insert_person_face(
            db,
            pid,
            str(tmp_path / "opposite.jpg"),
            _vec((0, -1.0)),
            det_score=0.84,
            sharpness=220.0,
            face_area=0.04,
            cluster_id=44,
        ),
    }
    db.conn.commit()
    return pid, face_ids


def test_plan_refine_drops_only_clear_outliers_and_picks_best_quality_anchor():
    faces = [
        RefineFace(
            id=1,
            embedding=_vec((0, 1.0), (1, 0.02)),
            det_score=0.98,
            sharpness=520.0,
            face_area=0.09,
        ),
        RefineFace(
            id=2,
            embedding=_vec((0, 1.0), (1, 0.04)),
            det_score=0.92,
            sharpness=350.0,
            face_area=0.07,
        ),
        RefineFace(
            id=3,
            embedding=_vec((1, 1.0)),
            det_score=0.80,
            sharpness=200.0,
            face_area=0.05,
        ),
        RefineFace(
            id=4,
            embedding=_vec((0, -1.0)),
            det_score=0.78,
            sharpness=180.0,
            face_area=0.04,
        ),
    ]

    result = plan_refine(faces, threshold=0.55)

    assert result.anchor_face_id == 1
    assert result.kept == 2
    assert result.dropped == 2
    assert set(result.dropped_face_ids) == {3, 4}
    assert sum(bucket.count for bucket in result.histogram) == len(faces)


def test_plan_refine_handles_empty_and_single_face_people():
    empty = plan_refine([], threshold=0.55)
    assert empty.anchor_face_id is None
    assert empty.kept == 0
    assert empty.dropped_face_ids == ()

    single = plan_refine(
        [
            RefineFace(
                id=7,
                embedding=_vec((0, 1.0)),
                det_score=0.9,
                sharpness=300.0,
                face_area=0.05,
            )
        ],
        threshold=0.95,
    )
    assert single.anchor_face_id == 7
    assert single.kept == 1
    assert single.dropped == 0
    assert single.similarities == [(7, pytest.approx(1.0, abs=1e-6))]


def test_plan_refine_threshold_monotonicity():
    faces = [
        RefineFace(id=1, embedding=_vec((0, 1.0)), det_score=0.99, sharpness=500.0, face_area=0.08),
        RefineFace(
            id=2,
            embedding=_vec((0, 0.72), (1, float(np.sqrt(1.0 - 0.72**2)))),
            det_score=0.88,
            sharpness=250.0,
            face_area=0.05,
        ),
        RefineFace(id=3, embedding=_vec((1, 1.0)), det_score=0.85, sharpness=200.0, face_area=0.05),
    ]

    low = plan_refine(faces, threshold=0.55)
    high = plan_refine(faces, threshold=0.75)

    assert set(low.dropped_face_ids).issubset(set(high.dropped_face_ids))


def test_untag_faces_returns_count_and_nulls_exact_rows(db, tmp_path):
    alice_id, face_ids = _seed_refine_fixture(db, tmp_path)
    bob_id = db.upsert_person("Bob")
    bob_face = _insert_person_face(
        db,
        bob_id,
        str(tmp_path / "bob.jpg"),
        _vec((2, 1.0)),
        det_score=0.95,
        sharpness=420.0,
        face_area=0.06,
        cluster_id=55,
    )
    db.conn.commit()

    changed = db.untag_faces([face_ids["outlier"], face_ids["opposite"]])

    assert changed == 2
    rows = db.conn.execute(
        "SELECT id, person_id, cluster_id FROM faces WHERE id IN (?, ?, ?, ?)",
        (face_ids["anchor"], face_ids["outlier"], face_ids["opposite"], bob_face),
    ).fetchall()
    by_id = {cast(int, row[0]): row[1:] for row in rows}
    assert by_id[face_ids["anchor"]] == (alice_id, 11)
    assert by_id[face_ids["outlier"]] == (None, 33)
    assert by_id[face_ids["opposite"]] == (None, 44)
    assert by_id[bob_face] == (bob_id, 55)


def test_refine_cli_dry_run_writes_nothing(db, tmp_path, monkeypatch):
    _alice_id, face_ids = _seed_refine_fixture(db, tmp_path)
    monkeypatch.setattr("lensgrep.core.db.db_path", lambda: db.path)

    result = runner.invoke(app, ["refine", "Alice", "--threshold", "0.55"])

    assert result.exit_code == 0
    assert "Similarity to anchor" in result.output
    assert "would keep 3, drop 2 face(s)." in result.output
    assert "Read-only listing. Re-run with --apply to act." in result.output

    rows = db.conn.execute("SELECT id, person_id FROM faces ORDER BY id").fetchall()
    tagged = {row[0]: row[1] for row in rows}
    assert tagged[face_ids["anchor"]] is not None
    assert tagged[face_ids["outlier"]] is not None
    assert tagged[face_ids["opposite"]] is not None


def test_refine_cli_apply_untags_only_drop_set(db, tmp_path, monkeypatch):
    alice_id, face_ids = _seed_refine_fixture(db, tmp_path)
    monkeypatch.setattr("lensgrep.core.db.db_path", lambda: db.path)

    result = runner.invoke(app, ["refine", "Alice", "--threshold", "0.55", "--apply"])

    assert result.exit_code == 0
    assert "ok kept 3, dropped 2 face(s)" in result.output

    rows = db.conn.execute(
        "SELECT id, person_id, cluster_id FROM faces WHERE person_id IS NULL OR person_id=? ORDER BY id",
        (alice_id,),
    ).fetchall()
    by_id = {cast(int, row[0]): row[1:] for row in rows}
    assert by_id[face_ids["anchor"]] == (alice_id, 11)
    assert by_id[face_ids["near"]] == (alice_id, 11)
    assert by_id[face_ids["mid"]] == (alice_id, 22)
    assert by_id[face_ids["outlier"]] == (None, 33)
    assert by_id[face_ids["opposite"]] == (None, 44)


def test_refine_cli_errors_for_missing_person(db, monkeypatch):
    monkeypatch.setattr("lensgrep.core.db.db_path", lambda: db.path)

    result = runner.invoke(app, ["refine", "Nobody"])

    assert result.exit_code == 1
    assert "error no such person: Nobody" in result.output


def test_refine_cli_errors_when_person_has_no_tagged_faces(db, monkeypatch):
    db.upsert_person("Alice")
    db.conn.commit()
    monkeypatch.setattr("lensgrep.core.db.db_path", lambda: db.path)

    result = runner.invoke(app, ["refine", "Alice"])

    assert result.exit_code == 1
    assert "error no tagged faces for person: Alice" in result.output
