"""Coverage for person file export modes."""

from __future__ import annotations

import os

import numpy as np
import pytest

from lensgrep.core.db import Database
from lensgrep.exporters.files import export_person_files


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


def _insert_tagged_image(
    db: Database,
    person_id: int,
    path,
    *,
    det_score: float = 0.9,
    sharpness: float = 100.0,
) -> None:
    image_id = db.upsert_image(path=str(path), mtime=1.0, size=path.stat().st_size)
    face_id = db.insert_face(
        image_id=image_id,
        bbox=(0, 0, 10, 10),
        det_score=det_score,
        sharpness=sharpness,
        face_area=0.01,
        embedding=np.zeros(512, dtype=np.float32),
    )
    db.assign_person_to_face(face_id, person_id)
    db.set_face_count(image_id, 1)


def _seed_person_files(db: Database, tmp_path, count: int = 3):
    person_name = "Alice"
    person_id = db.upsert_person(person_name)
    paths = []
    for i in range(count):
        path = tmp_path / f"source_{i}.jpg"
        path.write_bytes(f"image-{i}".encode())
        _insert_tagged_image(
            db,
            person_id,
            path,
            det_score=0.7 + i * 0.1,
            sharpness=100.0 + i,
        )
        paths.append(path)
    db.conn.commit()
    return person_name, paths


def _symlinks_supported(tmp_path) -> bool:
    src = tmp_path / "_src"
    dst = tmp_path / "_dst"
    src.write_text("x")
    try:
        dst.symlink_to(src)
        dst.unlink()
        return True
    except OSError:
        return False


def _hardlinks_supported(tmp_path) -> bool:
    src = tmp_path / "_src_hard"
    dst = tmp_path / "_dst_hard"
    src.write_text("x")
    try:
        os.link(src, dst)
        dst.unlink()
        return True
    except OSError:
        return False


def test_export_person_files_copy_creates_independent_files(db, tmp_path):
    person_name, sources = _seed_person_files(db, tmp_path)
    out_dir = tmp_path / "copy_out"

    exported = export_person_files(db, person_name, out_dir, mode="copy")

    assert exported == len(sources)
    for src in sources:
        dst = out_dir / src.name
        assert dst.exists()
        assert not dst.is_symlink()
        assert dst.read_bytes() == src.read_bytes()

    copied = out_dir / sources[0].name
    copied.write_bytes(b"changed")
    assert sources[0].read_bytes() == b"image-0"


def test_export_person_files_symlink_points_back_to_source(db, tmp_path):
    if not _symlinks_supported(tmp_path):
        pytest.skip("Symlinks not supported on this platform/user")

    person_name, sources = _seed_person_files(db, tmp_path)
    out_dir = tmp_path / "symlink_out"

    exported = export_person_files(db, person_name, out_dir, mode="symlink")

    assert exported == len(sources)
    for src in sources:
        dst = out_dir / src.name
        assert dst.is_symlink()
        assert dst.resolve() == src.resolve()


def test_export_person_files_hardlink_points_back_to_source(db, tmp_path):
    if not _hardlinks_supported(tmp_path):
        pytest.skip("Hardlinks not supported on this platform/filesystem")

    person_name, sources = _seed_person_files(db, tmp_path)
    out_dir = tmp_path / "hardlink_out"

    exported = export_person_files(db, person_name, out_dir, mode="hardlink")

    assert exported == len(sources)
    for src in sources:
        dst = out_dir / src.name
        assert dst.exists()
        assert not dst.is_symlink()
        assert dst.samefile(src)


def test_export_person_files_limit_caps_output(db, tmp_path):
    person_name, _sources = _seed_person_files(db, tmp_path, count=3)
    out_dir = tmp_path / "limited_out"

    exported = export_person_files(db, person_name, out_dir, limit=2, mode="copy")

    assert exported == 2
    assert len(list(out_dir.glob("*.jpg"))) == 2


def test_export_person_files_skips_missing_source(db, tmp_path):
    person_name, sources = _seed_person_files(db, tmp_path, count=2)
    missing = sources[0]
    missing.rename(tmp_path / "renamed.jpg")
    out_dir = tmp_path / "missing_out"

    exported = export_person_files(db, person_name, out_dir, mode="copy")

    assert exported == 1
    assert not (out_dir / missing.name).exists()
    assert (out_dir / sources[1].name).exists()


def test_export_person_files_rejects_unknown_mode(db, tmp_path):
    person_name, _sources = _seed_person_files(db, tmp_path, count=1)

    with pytest.raises(ValueError, match="Unknown mode: mystery"):
        export_person_files(db, person_name, tmp_path / "unknown_mode", mode="mystery")
