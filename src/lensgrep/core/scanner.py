"""Recursive folder scanner — detects faces, stores in DB, incremental by mtime."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import ExifTags, Image
from tqdm import tqdm

from .db import Database
from .embedder import Embedder

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
DEFAULT_MAX_SIDE = 2400
HASH_BUF = 1 << 20  # 1 MB chunks for SHA-256 streaming


@dataclass
class ScanStats:
    scanned: int = 0
    skipped: int = 0
    new_or_changed: int = 0
    faces_added: int = 0
    failures: int = 0


def _read_image(path: Path) -> np.ndarray | None:
    """OpenCV doesn't handle Unicode paths on Windows. Use np.fromfile."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def _sha256_file(path: Path) -> str | None:
    """Streaming SHA-256 — handles GB-sized files."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(HASH_BUF):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _remap_person_tags(
    db: Database,
    old_tags: list[tuple[int, np.ndarray]],
    new_face_ids: list[tuple[int, np.ndarray]],
    threshold: float = 0.6,
) -> int:
    """Greedy nearest-neighbor remap of person_id onto fresh face rows.

    Each old tag is matched to at most one new face — the highest cosine
    similarity above `threshold` wins. A tagged person whose previous embedding
    has no good match is dropped (face genuinely gone from the photo).
    Returns the number of person_id assignments restored.
    """
    if not old_tags or not new_face_ids:
        return 0
    old_embs = np.stack([e for _, e in old_tags])
    new_embs = np.stack([e for _, e in new_face_ids])
    # cosine similarity matrix [old, new]
    old_n = old_embs / (np.linalg.norm(old_embs, axis=1, keepdims=True) + 1e-9)
    new_n = new_embs / (np.linalg.norm(new_embs, axis=1, keepdims=True) + 1e-9)
    sims = old_n @ new_n.T

    used_new: set[int] = set()
    restored = 0
    # Process highest similarity first so unambiguous matches lock in
    pairs = [(sims[i, j], i, j) for i in range(len(old_tags)) for j in range(len(new_face_ids))]
    pairs.sort(reverse=True)
    matched_old: set[int] = set()
    for sim, i, j in pairs:
        if sim < threshold:
            break
        if i in matched_old or j in used_new:
            continue
        matched_old.add(i)
        used_new.add(j)
        person_id = old_tags[i][0]
        face_id = new_face_ids[j][0]
        db.assign_person_to_face(face_id, person_id)
        restored += 1
    return restored


def _phash_from_bgr(img_bgr: np.ndarray) -> str | None:
    """Perceptual hash from an already-decoded BGR image. Returns 16-char hex (64-bit)."""
    try:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        return str(imagehash.phash(pil))
    except Exception:
        return None


def _read_exif_date(path: Path) -> str | None:
    try:
        img = Image.open(path)
        exif = img._getexif() if hasattr(img, "_getexif") else None
        if not exif:
            return None
        tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        d = tags.get("DateTimeOriginal") or tags.get("DateTime")
        return str(d) if d else None
    except Exception:
        return None


def iter_image_files(roots: Iterable[Path]) -> Iterator[Path]:
    """Yield absolute paths — DB rows must survive being read from any cwd."""
    for root in roots:
        rp = Path(root).resolve()
        if not rp.exists():
            continue
        if rp.is_file():
            if rp.suffix.lower() in IMG_EXTS:
                yield rp
            continue
        for p in rp.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p


class Scanner:
    def __init__(
        self,
        db: Database,
        embedder: Embedder,
        max_side: int = DEFAULT_MAX_SIDE,
        min_side: int = 400,
        show_progress: bool = True,
    ):
        self.db = db
        self.embedder = embedder
        self.max_side = max_side
        self.min_side = min_side
        self.show_progress = show_progress

    def scan(
        self,
        roots: Iterable[Path | str],
        incremental: bool = True,
    ) -> ScanStats:
        roots_p = [Path(r) for r in roots]
        files = list(iter_image_files(roots_p))
        stats = ScanStats()

        pbar = tqdm(files, desc="scan", disable=not self.show_progress)
        for path in pbar:
            try:
                st = path.stat()
            except OSError:
                stats.failures += 1
                continue

            path_str = str(path)
            mtime = st.st_mtime

            if incremental and not self.db.needs_rescan(path_str, mtime):
                stats.skipped += 1
                continue

            img = _read_image(path)
            if img is None:
                stats.failures += 1
                continue
            h, w = img.shape[:2]
            if min(h, w) < self.min_side:
                # If we'd already indexed this path at a usable size, the file
                # has shrunk (overwritten with a thumbnail, decoder regression,
                # etc.). Drop the stale row — its faces/hashes no longer match.
                existing = self.db.get_image_by_path(path_str)
                if existing is not None:
                    with self.db.tx():
                        self.db.delete_image_by_id(existing.id)
                stats.skipped += 1
                continue

            orig_w, orig_h = w, h
            scale = 1.0
            if max(h, w) > self.max_side:
                scale = self.max_side / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)))
                h, w = img.shape[:2]

            try:
                faces = self.embedder.detect(img)
            except Exception as e:  # noqa: BLE001 — must not silently mis-index on detector failure
                tqdm.write(f"!! detector failed on {path}: {e}")
                stats.failures += 1
                continue
            file_hash = _sha256_file(path)
            phash = _phash_from_bgr(img)

            with self.db.tx():
                image_id = self.db.upsert_image(
                    path=path_str,
                    mtime=mtime,
                    size=st.st_size,
                    width=orig_w,
                    height=orig_h,
                    exif_date=_read_exif_date(path),
                    file_hash=file_hash,
                    phash=phash,
                )
                # Snapshot existing person assignments BEFORE wiping faces.
                # Without this, a `--full` rescan (or any rescan triggered by
                # an mtime bump) silently strips every name the user has set.
                old_tags = self.db.snapshot_tagged_faces_for_image(image_id)
                self.db.delete_faces_for_image(image_id)
                new_face_ids: list[tuple[int, np.ndarray]] = []
                for f in faces:
                    bbox = f.bbox if scale == 1.0 else tuple(int(v / scale) for v in f.bbox)
                    fid = self.db.insert_face(
                        image_id=image_id,
                        bbox=bbox,  # type: ignore[arg-type]
                        det_score=f.det_score,
                        sharpness=f.sharpness,
                        face_area=f.face_area,
                        embedding=f.embedding,
                        yaw=f.yaw,
                        pitch=f.pitch,
                        roll=f.roll,
                        gender=f.gender,
                        age=f.age,
                    )
                    new_face_ids.append((fid, f.embedding))
                # Restore tags by nearest-neighbor match (cosine similarity).
                # Tight threshold: the SAME face on the SAME image at slightly
                # different bbox should still be ArcFace-identical.
                if old_tags and new_face_ids:
                    _remap_person_tags(self.db, old_tags, new_face_ids, threshold=0.6)
                self.db.set_face_count(image_id, len(faces))

            stats.scanned += 1
            stats.new_or_changed += 1
            stats.faces_added += len(faces)
            pbar.set_postfix(
                {"new": stats.new_or_changed, "faces": stats.faces_added}, refresh=False
            )

        return stats
