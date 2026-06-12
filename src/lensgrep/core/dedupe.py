"""Duplicate detection: exact (SHA-256) + near (perceptual hash + Hamming distance).

We keep the implementation dependency-free beyond what `scanner.py` already pulls
in (imagehash for pHash, sqlite for storage). For sets large enough to make
brute-force O(n^2) comparison painful (~100 k images) we use a BK-tree.
"""

from __future__ import annotations

import contextlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from .db import Database


@dataclass
class ImageMember:
    id: int
    path: str
    size: int
    width: int | None
    height: int | None
    exif_date: str | None
    mtime: float
    phash: str | None = None

    @property
    def resolution(self) -> int:
        return (self.width or 0) * (self.height or 0)


def _hex_to_int(h: str) -> int:
    return int(h, 16)


def hamming_distance(a: str, b: str) -> int:
    """Hamming distance between two hex-encoded perceptual hashes (same length)."""
    return (_hex_to_int(a) ^ _hex_to_int(b)).bit_count()


# ---------------------------------------------------------------------------
# Exact dupes
# ---------------------------------------------------------------------------


def find_exact_duplicates(db: Database) -> list[list[ImageMember]]:
    """Bit-identical files (matching SHA-256). Each returned group has 2+ members."""
    raw_groups = db.exact_dupe_groups()
    groups: list[list[ImageMember]] = []
    for raw in raw_groups:
        members = [
            ImageMember(
                id=r[0], path=r[1], size=r[2], width=r[3], height=r[4], exif_date=r[5], mtime=r[6]
            )
            for r in raw
        ]
        groups.append(members)
    return groups


# ---------------------------------------------------------------------------
# Near dupes (perceptual)
# ---------------------------------------------------------------------------


class _BKNode:
    __slots__ = ("idx", "h", "children")

    def __init__(self, idx: int, h: int):
        self.idx = idx
        self.h = h
        self.children: dict[int, _BKNode] = {}


def _bk_insert(root: _BKNode | None, idx: int, h: int) -> _BKNode:
    if root is None:
        return _BKNode(idx, h)
    node = root
    while True:
        d = (node.h ^ h).bit_count()
        child = node.children.get(d)
        if child is None:
            node.children[d] = _BKNode(idx, h)
            return root
        node = child


def _bk_query(root: _BKNode, h: int, threshold: int) -> list[int]:
    """Return indexes of all stored hashes within Hamming distance <= threshold."""
    out: list[int] = []
    stack = [root]
    while stack:
        node = stack.pop()
        d = (node.h ^ h).bit_count()
        if d <= threshold:
            out.append(node.idx)
        # Triangle inequality on Hamming: children at distance in [d-T, d+T]
        lo, hi = d - threshold, d + threshold
        for cd, child in node.children.items():
            if lo <= cd <= hi:
                stack.append(child)
    return out


_BRUTE_FORCE_LIMIT = 4096  # below this, plain double loop is faster than BK-tree


def _build_groups_brute(images: list[ImageMember], threshold: int) -> list[list[ImageMember]]:
    """Hamming-distance grouping. Uses a BK-tree above ~4k items, double loop
    below (overhead of the tree dominates for small inputs).
    """
    n = len(images)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    hashes_int = [_hex_to_int(im.phash) for im in images]  # type: ignore[arg-type]

    if n <= _BRUTE_FORCE_LIMIT:
        for i in range(n):
            hi = hashes_int[i]
            for j in range(i + 1, n):
                if (hi ^ hashes_int[j]).bit_count() <= threshold:
                    union(i, j)
    else:
        # BK-tree: O(n log n) expected for small thresholds (5..10 typical).
        root: _BKNode | None = None
        for i, h in enumerate(hashes_int):
            if root is None:
                root = _BKNode(i, h)
                continue
            for j in _bk_query(root, h, threshold):
                union(i, j)
            root = _bk_insert(root, i, h)

    by_root: dict[int, list[ImageMember]] = {}
    for i, im in enumerate(images):
        by_root.setdefault(find(i), []).append(im)
    return [g for g in by_root.values() if len(g) > 1]


def find_near_duplicates(
    db: Database,
    threshold: int = 5,
    skip_exact: bool = True,
) -> list[list[ImageMember]]:
    """Perceptually-similar images (pHash Hamming distance <= threshold).

    threshold: 0 = identical pixels at small thumbnail level, 5 = typical
    near-dupe (resized / re-saved JPEG / minor edit), 10 = same scene from
    similar angle. We default to 5 which balances recall and precision.
    """
    rows = db.all_images_with_phash()
    members = [
        ImageMember(
            id=r[0],
            path=r[1],
            size=r[2],
            width=r[3],
            height=r[4],
            exif_date=r[5],
            mtime=r[6],
            phash=r[7],
        )
        for r in rows
    ]
    members = [m for m in members if m.phash]
    if skip_exact:
        # collapse identical phash first — they'd dominate output otherwise
        by_ph: dict[str, list[ImageMember]] = {}
        for m in members:
            by_ph.setdefault(m.phash, []).append(m)  # type: ignore[arg-type]
        # remaining list keeps one representative per phash bucket; groups built
        # later merge the buckets that are within `threshold`
        reps = [bucket[0] for bucket in by_ph.values()]
        rep_groups = _build_groups_brute(reps, threshold)
        # re-expand: each rep stands for its full bucket
        out: list[list[ImageMember]] = []
        for g in rep_groups:
            expanded: list[ImageMember] = []
            for rep in g:
                expanded.extend(by_ph[rep.phash])  # type: ignore[index]
            if len(expanded) > 1:
                out.append(expanded)
        # also surface buckets that have >1 even if no neighbor matched
        for bucket in by_ph.values():
            if len(bucket) > 1 and not any(bucket[0].id == m.id for g in out for m in g):
                out.append(bucket)
        return out
    return _build_groups_brute(members, threshold)


# ---------------------------------------------------------------------------
# Resolve — pick keeper, mark rest as victims
# ---------------------------------------------------------------------------

KEEP_STRATEGIES = ("largest", "oldest", "newest", "shortest-path")


def pick_keeper(group: list[ImageMember], strategy: str = "largest") -> ImageMember:
    """Choose which member to keep; the rest are candidates for deletion."""
    if not group:
        raise ValueError("Empty group")
    if strategy == "largest":
        # highest pixel count, ties broken by file size (preserve quality)
        return max(group, key=lambda m: (m.resolution, m.size))
    if strategy == "oldest":
        # earliest EXIF date if present, else earliest mtime
        return min(group, key=lambda m: (m.exif_date or "9999", m.mtime))
    if strategy == "newest":
        return max(group, key=lambda m: (m.exif_date or "0000", m.mtime))
    if strategy == "shortest-path":
        # often the canonical / non-backup copy lives in the shortest path
        return min(group, key=lambda m: len(m.path))
    raise ValueError(f"Unknown strategy: {strategy}. Try: {KEEP_STRATEGIES}")


@dataclass
class DupeAction:
    keeper: ImageMember
    victims: list[ImageMember]

    @property
    def bytes_freed(self) -> int:
        return sum(v.size for v in self.victims)


def plan_actions(
    groups: list[list[ImageMember]],
    strategy: str = "largest",
    max_keeper_distance: int | None = None,
) -> list[DupeAction]:
    """Pick a keeper per group; mark the rest as victims.

    With perceptual grouping, Union-Find can chain A-B-C where A and C are
    farther apart than the configured threshold. To avoid deleting C when the
    keeper is A, pass `max_keeper_distance` (the same threshold) — victims
    whose pHash distance from the keeper exceeds it are skipped (they can be
    reconsidered in their own group on the next run).
    """
    actions: list[DupeAction] = []
    for g in groups:
        keeper = pick_keeper(g, strategy)
        victims: list[ImageMember] = []
        for m in g:
            if m.id == keeper.id:
                continue
            if (
                max_keeper_distance is not None
                and keeper.phash
                and m.phash
                and hamming_distance(keeper.phash, m.phash) > max_keeper_distance
            ):
                continue
            victims.append(m)
        if victims:
            actions.append(DupeAction(keeper=keeper, victims=victims))
    return actions


def _unique_temp_sibling(target: Path, suffix: str) -> Path:
    """Return a sibling path guaranteed not to exist (UUID + PID)."""
    while True:
        candidate = target.with_name(
            f"{target.name}.lensgrep.{os.getpid()}.{uuid.uuid4().hex}.{suffix}"
        )
        if not candidate.exists() and not candidate.is_symlink():
            return candidate


def _atomic_symlink_swap(victim: Path, keeper: Path) -> bool:
    """Replace `victim` with a symlink to `keeper` without ever leaving the
    user file-less. Pattern: stage symlink at unique tmp, rename victim to
    unique backup (atomic), rename tmp into victim's place (atomic), delete
    backup. If any step fails, the victim is restored from backup before
    returning False. Returns True iff the swap completed.
    """
    tmp_link = _unique_temp_sibling(victim, "tmplink")
    try:
        tmp_link.symlink_to(keeper)
    except OSError:
        return False  # symlinks not supported / permitted — victim untouched

    backup = _unique_temp_sibling(victim, "bak")
    try:
        victim.rename(backup)  # atomic on POSIX & NTFS
    except OSError:
        tmp_link.unlink()
        return False

    try:
        tmp_link.rename(victim)  # atomic
    except OSError:
        # Roll back: restore victim from backup, drop the staged link.
        with contextlib.suppress(OSError):
            backup.rename(victim)
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        return False

    # Swap succeeded — best effort to delete backup. A leaked .bak file is
    # ugly but not a data-loss bug.
    with contextlib.suppress(OSError):
        backup.unlink()
    return True


def execute_actions(
    db: Database,
    actions: list[DupeAction],
    mode: str = "list",  # "list" | "delete" | "symlink"
) -> tuple[int, int]:
    """Apply planned actions. Returns (victims_removed, bytes_freed).

    - list: no-op (caller will print).
    - delete: rm victim file + DB row.
    - symlink: replace victim with a symlink to keeper — symlink is created
      FIRST to a temp path; only if that succeeds do we remove the original
      and atomically replace it. If symlink creation fails (e.g. Windows
      without admin/Developer Mode, FAT32, etc.), the victim file is left
      untouched.
    """
    if mode == "list":
        return 0, 0
    if mode not in {"delete", "symlink"}:
        raise ValueError(f"Unknown mode: {mode}")
    removed = 0
    freed = 0
    for act in actions:
        keeper_path = Path(act.keeper.path)
        # If the keeper was moved/deleted since the last scan, do NOT process
        # this group — `delete` would leave zero on-disk copies, `symlink`
        # would point at a missing target. Skip and let the user rescan.
        if not keeper_path.exists():
            continue
        for v in act.victims:
            vp = Path(v.path)
            if not vp.exists():
                # victim missing on disk — sweep the orphan DB row
                with db.tx():
                    db.delete_image_by_id(v.id)
                continue
            try:
                if mode == "delete":
                    vp.unlink()
                else:  # symlink
                    if not _atomic_symlink_swap(vp, keeper_path):
                        # Either symlink unsupported, or staging path
                        # collided, or atomic swap couldn't complete. The
                        # victim file is guaranteed untouched. Move on.
                        continue
                with db.tx():
                    db.delete_image_by_id(v.id)
                removed += 1
                freed += v.size
            except OSError:
                continue
    return removed, freed
