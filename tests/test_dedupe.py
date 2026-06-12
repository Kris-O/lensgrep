"""Dedupe smoke tests — exact + near + resolve strategies."""

from __future__ import annotations

import pytest

from lensgrep.core.db import Database
from lensgrep.core.dedupe import (
    ImageMember,
    find_exact_duplicates,
    find_near_duplicates,
    hamming_distance,
    pick_keeper,
    plan_actions,
)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


def _insert(db, path, mtime, size, file_hash=None, phash=None, width=None, height=None):
    return db.upsert_image(
        path=path,
        mtime=mtime,
        size=size,
        width=width,
        height=height,
        file_hash=file_hash,
        phash=phash,
    )


def test_hamming_distance_basic():
    assert hamming_distance("ff", "ff") == 0
    assert hamming_distance("00", "ff") == 8
    assert hamming_distance("0f", "ff") == 4


def test_exact_dupes_finds_matching_hashes(db):
    _insert(db, "/a/x.jpg", 1.0, 1000, file_hash="aaaa", width=800, height=600)
    _insert(db, "/b/x.jpg", 2.0, 1000, file_hash="aaaa", width=800, height=600)
    _insert(db, "/c/y.jpg", 3.0, 500, file_hash="bbbb")
    db.conn.commit()

    groups = find_exact_duplicates(db)
    assert len(groups) == 1
    assert len(groups[0]) == 2
    assert {m.path for m in groups[0]} == {"/a/x.jpg", "/b/x.jpg"}


def test_exact_dupes_ignores_singletons(db):
    _insert(db, "/a/x.jpg", 1.0, 1000, file_hash="aaaa")
    _insert(db, "/c/y.jpg", 3.0, 500, file_hash="bbbb")
    db.conn.commit()
    assert find_exact_duplicates(db) == []


def test_near_dupes_groups_by_phash(db):
    # Two pHashes one bit apart, one totally different
    _insert(db, "/a/big.jpg", 1.0, 5000, phash="0000000000000000", width=4000, height=3000)
    _insert(db, "/a/small.jpg", 2.0, 1000, phash="0000000000000001", width=800, height=600)
    _insert(db, "/b/other.jpg", 3.0, 1000, phash="ffffffffffffffff")
    db.conn.commit()

    groups = find_near_duplicates(db, threshold=5)
    assert len(groups) == 1
    assert {m.path for m in groups[0]} == {"/a/big.jpg", "/a/small.jpg"}


def test_pick_keeper_largest():
    a = ImageMember(id=1, path="/a", size=1000, width=4000, height=3000, exif_date=None, mtime=1.0)
    b = ImageMember(id=2, path="/b", size=1000, width=800, height=600, exif_date=None, mtime=2.0)
    assert pick_keeper([a, b], "largest").id == 1


def test_pick_keeper_oldest_by_exif():
    a = ImageMember(
        id=1,
        path="/a",
        size=1000,
        width=800,
        height=600,
        exif_date="2024:01:01 10:00:00",
        mtime=100.0,
    )
    b = ImageMember(
        id=2,
        path="/b",
        size=1000,
        width=800,
        height=600,
        exif_date="2020:01:01 10:00:00",
        mtime=200.0,
    )
    assert pick_keeper([a, b], "oldest").id == 2


def test_pick_keeper_shortest_path():
    a = ImageMember(
        id=1, path="/a/long/path/to/photo.jpg", size=1, width=1, height=1, exif_date=None, mtime=1.0
    )
    b = ImageMember(id=2, path="/photo.jpg", size=1, width=1, height=1, exif_date=None, mtime=2.0)
    assert pick_keeper([a, b], "shortest-path").id == 2


def test_plan_actions_drops_far_victims_when_threshold_set():
    """A-B-C union-find chain where A↔C distance > threshold — C must NOT be
    deleted just because B brings them into the same component."""
    a = ImageMember(
        id=1,
        path="/a",
        size=100,
        width=4000,
        height=3000,
        exif_date=None,
        mtime=1.0,
        phash="0000000000000000",
    )
    b = ImageMember(
        id=2,
        path="/b",
        size=200,
        width=800,
        height=600,
        exif_date=None,
        mtime=2.0,
        phash="0000000000000003",
    )  # 2 bits from A
    c = ImageMember(
        id=3,
        path="/c",
        size=300,
        width=400,
        height=300,
        exif_date=None,
        mtime=3.0,
        phash="000000000000000f",
    )  # 4 bits from A
    # With threshold=2, only B is a true near-dupe of keeper A; C is too far.
    [act] = plan_actions([[a, b, c]], strategy="largest", max_keeper_distance=2)
    assert act.keeper.id == 1
    assert {v.id for v in act.victims} == {2}


def test_bk_tree_path_finds_groups_at_scale():
    """Above the BRUTE_FORCE_LIMIT cutoff, dedupe switches to BK-tree.
    Two identical pHashes hidden in a sea of random ones must still group."""
    import random

    from lensgrep.core.dedupe import _build_groups_brute

    random.seed(42)
    n = 5000  # above _BRUTE_FORCE_LIMIT=4096
    members: list[ImageMember] = []
    for i in range(n):
        h = format(random.getrandbits(64), "016x")
        members.append(
            ImageMember(
                id=i + 1,
                path=f"/p{i}.jpg",
                size=1,
                width=None,
                height=None,
                exif_date=None,
                mtime=float(i),
                phash=h,
            )
        )
    # Force a known near-duplicate pair
    members[100].phash = "ffffffffffffffff"
    members[200].phash = "ffffffffffffffff"
    members[300].phash = "fffffffffffffff0"  # 4 bits away

    groups = _build_groups_brute(members, threshold=5)
    found = [g for g in groups if any(m.id in {101, 201, 301} for m in g)]
    assert any(len(g) >= 2 for g in found)


def test_plan_actions_excludes_keeper_from_victims():
    a = ImageMember(id=1, path="/a", size=100, width=4000, height=3000, exif_date=None, mtime=1.0)
    b = ImageMember(id=2, path="/b", size=200, width=800, height=600, exif_date=None, mtime=2.0)
    c = ImageMember(id=3, path="/c", size=300, width=400, height=300, exif_date=None, mtime=3.0)
    [act] = plan_actions([[a, b, c]], strategy="largest")
    assert act.keeper.id == 1
    assert {v.id for v in act.victims} == {2, 3}
    assert act.bytes_freed == 500
