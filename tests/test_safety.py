"""Safety regression tests for the P1/P2 issues Codex caught in v0.1.0 review."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from lensgrep.core.db import Database
from lensgrep.core.dedupe import DupeAction, ImageMember, execute_actions


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


def _insert_image(db, path, mtime=1.0, size=100):
    return db.upsert_image(path=str(path), mtime=mtime, size=size)


def _insert_face(db, image_id, person_id=None, cluster_id=None):
    fid = db.insert_face(
        image_id=image_id,
        bbox=(0, 0, 50, 50),
        det_score=0.9,
        sharpness=200.0,
        face_area=0.02,
        embedding=np.random.randn(512).astype(np.float32),
    )
    if cluster_id is not None:
        db.conn.execute("UPDATE faces SET cluster_id=? WHERE id=?", (cluster_id, fid))
    if person_id is not None:
        db.assign_person_to_face(fid, person_id)
    return fid


# ---------------------------------------------------------------------------
# P1: symlink mode must NOT delete the victim if symlink creation fails
# ---------------------------------------------------------------------------


def test_symlink_failure_leaves_victim_untouched(db, tmp_path):
    keeper = tmp_path / "keeper.jpg"
    victim = tmp_path / "victim.jpg"
    keeper.write_bytes(b"keeper data")
    victim.write_bytes(b"victim data")
    iid_k = _insert_image(db, keeper, size=11)
    iid_v = _insert_image(db, victim, size=11)
    db.conn.commit()

    act = DupeAction(
        keeper=ImageMember(
            id=iid_k, path=str(keeper), size=11, width=None, height=None, exif_date=None, mtime=1.0
        ),
        victims=[
            ImageMember(
                id=iid_v,
                path=str(victim),
                size=11,
                width=None,
                height=None,
                exif_date=None,
                mtime=1.0,
            )
        ],
    )

    # Simulate filesystem that refuses symlinks (e.g. Windows w/o admin, FAT32)
    with patch("pathlib.Path.symlink_to", side_effect=OSError("symlink not permitted")):
        removed, freed = execute_actions(db, [act], mode="symlink")

    assert removed == 0
    assert freed == 0
    assert victim.exists(), "Victim must NOT be deleted when symlink creation fails"
    assert victim.read_bytes() == b"victim data"
    # DB row still present
    assert db.get_image_by_path(str(victim)) is not None


def test_symlink_success_replaces_victim_atomically(db, tmp_path):
    if not _symlinks_supported(tmp_path):
        pytest.skip("Symlinks not supported on this platform/user")
    keeper = tmp_path / "keeper.jpg"
    victim = tmp_path / "victim.jpg"
    keeper.write_bytes(b"keeper data" * 100)
    victim.write_bytes(b"victim data")
    iid_k = _insert_image(db, keeper, size=keeper.stat().st_size)
    iid_v = _insert_image(db, victim, size=victim.stat().st_size)
    db.conn.commit()

    act = DupeAction(
        keeper=ImageMember(
            id=iid_k,
            path=str(keeper),
            size=keeper.stat().st_size,
            width=None,
            height=None,
            exif_date=None,
            mtime=1.0,
        ),
        victims=[
            ImageMember(
                id=iid_v,
                path=str(victim),
                size=victim.stat().st_size,
                width=None,
                height=None,
                exif_date=None,
                mtime=1.0,
            )
        ],
    )
    removed, freed = execute_actions(db, [act], mode="symlink")

    assert removed == 1
    assert victim.exists()  # now a symlink
    assert victim.is_symlink()
    assert victim.read_bytes() == keeper.read_bytes()  # follows the link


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


# ---------------------------------------------------------------------------
# P2: person_id propagation through clusters
# ---------------------------------------------------------------------------


def test_propagate_persons_carries_tag_to_new_cluster_members(db):
    img1 = _insert_image(db, "/photo1.jpg")
    img2 = _insert_image(db, "/photo2.jpg")
    img3 = _insert_image(db, "/photo3_new.jpg")
    pid = db.upsert_person("Mom")
    # Two old, tagged faces in cluster 5
    _insert_face(db, img1, person_id=pid, cluster_id=5)
    _insert_face(db, img2, person_id=pid, cluster_id=5)
    # One new, untagged face that landed in the same cluster after rescan
    new_face = _insert_face(db, img3, cluster_id=5)
    db.conn.commit()

    n = db.propagate_persons_through_clusters()
    assert n == 1

    cur = db.conn.execute("SELECT person_id FROM faces WHERE id=?", (new_face,))
    assert cur.fetchone()[0] == pid


def test_propagate_persons_skips_clusters_with_mixed_tags(db):
    """If a cluster genuinely contains two different person_ids (likely a
    tagging mistake), don't silently overwrite either — leave it alone."""
    img1 = _insert_image(db, "/a.jpg")
    img2 = _insert_image(db, "/b.jpg")
    img3 = _insert_image(db, "/c.jpg")
    p_mom = db.upsert_person("Mom")
    p_dad = db.upsert_person("Dad")
    _insert_face(db, img1, person_id=p_mom, cluster_id=7)
    _insert_face(db, img2, person_id=p_dad, cluster_id=7)  # uh-oh
    untagged = _insert_face(db, img3, cluster_id=7)
    db.conn.commit()

    db.propagate_persons_through_clusters()

    cur = db.conn.execute("SELECT person_id FROM faces WHERE id=?", (untagged,))
    assert cur.fetchone()[0] is None  # left alone


# ---------------------------------------------------------------------------
# P2: scanner stores absolute paths
# ---------------------------------------------------------------------------


def test_scanner_iter_yields_absolute_paths(tmp_path, monkeypatch):
    from lensgrep.core.scanner import iter_image_files

    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.jpg").write_bytes(b"y")

    # Pass a relative path: must still yield absolute results
    monkeypatch.chdir(tmp_path.parent)
    rel = tmp_path.relative_to(tmp_path.parent)
    results = list(iter_image_files([rel]))
    assert len(results) == 2
    for p in results:
        assert p.is_absolute()


# ---------------------------------------------------------------------------
# P2: rescan must overwrite hashes (not COALESCE old onto new content)
# ---------------------------------------------------------------------------


def test_rescan_overwrites_hash_columns(db):
    iid = db.upsert_image(
        path="/p.jpg",
        mtime=1.0,
        size=100,
        file_hash="aaaaaaaa",
        phash="ffffffffffffffff",
    )
    assert iid > 0
    db.conn.commit()
    # Rescan: same path, new mtime/size, NEW computed hash this time None
    # (e.g. read race). Stale hash MUST NOT be preserved.
    db.upsert_image(path="/p.jpg", mtime=2.0, size=200, file_hash=None, phash=None)
    db.conn.commit()

    cur = db.conn.execute("SELECT file_hash, phash FROM images WHERE id=?", (iid,))
    fh, ph = cur.fetchone()
    assert fh is None
    assert ph is None


# ---------------------------------------------------------------------------
# P3: exact_dupe_groups must handle pipe/newline-containing paths
# ---------------------------------------------------------------------------


def test_dupes_skip_group_when_keeper_missing(db, tmp_path):
    """If the keeper file was deleted/moved since scan, do NOT proceed —
    deleting victims would leave zero on-disk copies."""
    from lensgrep.core.dedupe import DupeAction, ImageMember, execute_actions

    keeper = tmp_path / "keeper_gone.jpg"  # NEVER created on disk
    victim = tmp_path / "victim.jpg"
    victim.write_bytes(b"victim data")
    iid_k = db.upsert_image(path=str(keeper), mtime=1.0, size=11)
    iid_v = db.upsert_image(path=str(victim), mtime=1.0, size=11)
    db.conn.commit()

    act = DupeAction(
        keeper=ImageMember(
            id=iid_k, path=str(keeper), size=11, width=None, height=None, exif_date=None, mtime=1.0
        ),
        victims=[
            ImageMember(
                id=iid_v,
                path=str(victim),
                size=11,
                width=None,
                height=None,
                exif_date=None,
                mtime=1.0,
            )
        ],
    )
    removed, freed = execute_actions(db, [act], mode="delete")
    assert removed == 0
    assert victim.exists(), "Victim must NOT be deleted when keeper is missing"


def test_rescan_preserves_person_assignment_via_embedding_remap(db):
    """Simulate a `--full` rescan: old face row is replaced with a fresh face
    insert. The person tag must follow when the new embedding matches."""
    from lensgrep.core.scanner import _remap_person_tags

    image_id = db.upsert_image(path="/photo.jpg", mtime=1.0, size=1)
    emb = np.random.randn(512).astype(np.float32)
    pid = db.upsert_person("Mom")
    # Old (deleted-by-rescan) face that was tagged
    old_tags = [(pid, emb)]
    # New face row from fresh detect — slightly different but same person
    new_fid = db.insert_face(
        image_id=image_id,
        bbox=(10, 10, 100, 100),
        det_score=0.9,
        sharpness=200.0,
        face_area=0.02,
        embedding=emb + 0.01 * np.random.randn(512).astype(np.float32),
    )
    new_face_ids = [(new_fid, emb + 0.01 * np.random.randn(512).astype(np.float32))]
    db.conn.commit()

    restored = _remap_person_tags(db, old_tags, new_face_ids, threshold=0.6)
    assert restored == 1

    cur = db.conn.execute("SELECT person_id FROM faces WHERE id=?", (new_fid,))
    assert cur.fetchone()[0] == pid


def test_find_returns_distinct_images_when_one_image_has_multiple_tagged_faces(db):
    """If a photo has two tagged faces of the same person, `find -n 1` must
    still return the IMAGE (not silently absorb the slot)."""
    img1 = _insert_image(db, "/group_shot.jpg")
    img2 = _insert_image(db, "/solo.jpg")
    pid = db.upsert_person("Krzysiek")
    # Two faces of Krzysiek on the same photo (e.g. a mirror, or a collage)
    _insert_face(db, img1, person_id=pid)
    _insert_face(db, img1, person_id=pid)
    _insert_face(db, img2, person_id=pid)
    db.conn.commit()

    rows = db.find_images_for_person(pid, limit=2)
    # Should return 2 DISTINCT images, not 2 face rows from img1
    paths = {r[1] for r in rows}
    assert paths == {"/group_shot.jpg", "/solo.jpg"}


def test_symlink_swap_does_not_clobber_existing_user_files(db, tmp_path):
    """If a real file happens to share the legacy tmp-link naming scheme, the
    symlink swap must NOT delete it."""
    if not _symlinks_supported(tmp_path):
        pytest.skip("Symlinks not supported on this platform/user")
    keeper = tmp_path / "keeper.jpg"
    victim = tmp_path / "victim.jpg"
    # Pre-existing user file at the old fixed-name temp path
    legacy_collision = tmp_path / "victim.jpg.lensgrep_tmp_link"
    keeper.write_bytes(b"K")
    victim.write_bytes(b"V")
    legacy_collision.write_bytes(b"USER DATA")
    iid_k = _insert_image(db, keeper, size=1)
    iid_v = _insert_image(db, victim, size=1)
    db.conn.commit()

    act = DupeAction(
        keeper=ImageMember(
            id=iid_k, path=str(keeper), size=1, width=None, height=None, exif_date=None, mtime=1.0
        ),
        victims=[
            ImageMember(
                id=iid_v,
                path=str(victim),
                size=1,
                width=None,
                height=None,
                exif_date=None,
                mtime=1.0,
            )
        ],
    )
    execute_actions(db, [act], mode="symlink")
    # The collision file must still exist with its original content
    assert legacy_collision.exists()
    assert legacy_collision.read_bytes() == b"USER DATA"


def test_lora_export_refuses_to_clobber_foreign_dir(db, tmp_path):
    """If --out-dir already has user files (not lensgrep output), abort
    rather than wipe them."""
    from lensgrep.exporters.lora import build_lora_dataset

    user_photo = tmp_path / "vacation.jpg"
    user_photo.write_bytes(b"important photo")
    pid = db.upsert_person("Mom")
    # Insert a tagged face so the export gets past the empty-candidate check
    img = _insert_image(db, "/source.jpg")
    _insert_face(db, img, person_id=pid)
    db.conn.commit()

    with pytest.raises(FileExistsError):
        build_lora_dataset(db, "Mom", tmp_path, size=5, resolution=256)

    assert user_photo.exists()
    assert user_photo.read_bytes() == b"important photo"


def test_name_command_overwrites_existing_cluster_tag(db):
    """`lensgrep name 3 Alice` after `lensgrep name 3 Mom` must move all faces."""
    img1 = _insert_image(db, "/a.jpg")
    img2 = _insert_image(db, "/b.jpg")
    p_mom = db.upsert_person("Mom")
    p_alice = db.upsert_person("Alice")
    _insert_face(db, img1, person_id=p_mom, cluster_id=3)
    _insert_face(db, img2, person_id=p_mom, cluster_id=3)
    db.conn.commit()

    n = db.assign_person_to_cluster(3, p_alice)
    assert n == 2

    cur = db.conn.execute("SELECT DISTINCT person_id FROM faces WHERE cluster_id=3")
    assert {r[0] for r in cur} == {p_alice}


def test_lora_export_handles_missing_source(tmp_path):
    """A stale DB row pointing at a moved/deleted file must not abort the
    whole LoRA export — _read_image_unicode returns None and caller skips."""
    from lensgrep.exporters.lora import _read_image_unicode

    missing = tmp_path / "never_existed.jpg"
    result = _read_image_unicode(str(missing))
    assert result is None


def test_exact_dupe_groups_handles_pipe_and_newline_in_paths(db):
    weird1 = "/folder | pipe / a.jpg"
    weird2 = "/folder\nnewline\nb.jpg"
    normal = "/folder/normal.jpg"
    db.upsert_image(path=weird1, mtime=1.0, size=100, file_hash="deadbeef")
    db.upsert_image(path=weird2, mtime=2.0, size=100, file_hash="deadbeef")
    db.upsert_image(path=normal, mtime=3.0, size=100, file_hash="otherhash")
    db.conn.commit()

    groups = db.exact_dupe_groups()
    assert len(groups) == 1
    paths = {row[1] for row in groups[0]}
    assert paths == {weird1, weird2}
