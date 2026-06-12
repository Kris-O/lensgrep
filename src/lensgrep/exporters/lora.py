"""LoRA dataset builder — diversity selection + crop + captions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ..core.db import Database, blob_to_embedding
from .crop import smart_crop

# Re-runs only touch files whose names look like our own output, so pointing
# `lensgrep lora` at an arbitrary photo folder by mistake cannot wipe the
# user's source images.
_LENSGREP_OUTPUT_NAME = re.compile(r"^\d{3}_(?:closeup|portrait|half_body|full_body)\.(?:jpg|txt)$")


def _kind_from_face_area(area: float) -> str:
    if area >= 0.08:
        return "closeup"
    if area >= 0.025:
        return "portrait"
    if area >= 0.008:
        return "half_body"
    return "full_body"


def _kind_phrase(kind: str) -> str:
    return {
        "closeup": "closeup portrait",
        "portrait": "portrait shot",
        "half_body": "half body shot",
        "full_body": "full body shot",
    }.get(kind, "portrait shot")


def _pose_phrase(yaw: float | None) -> str | None:
    if yaw is None:
        return None
    a = abs(yaw)
    if a < 15:
        return "frontal view"
    if a < 40:
        return "three quarter view"
    return "profile view"


def _quality_score(
    det_score: float, sharpness: float, face_area: float, yaw: float | None
) -> float:
    sharp = min(sharpness / 500.0, 1.0)
    size = min(face_area / 0.08, 1.0)
    base = 0.45 * sharp + 0.35 * size + 0.20 * det_score
    if yaw is not None and abs(yaw) > 60:
        base *= 0.6
    return base


def _farthest_point_sampling(
    embs: np.ndarray, k: int, scores: np.ndarray, quality_weight: float = 0.3
) -> list[int]:
    """Greedy diverse selection: maximize min-distance to already-picked + quality bonus."""
    n = len(embs)
    if k >= n:
        return list(range(n))
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
    selected = [int(np.argmax(scores))]
    min_dist = 1 - embs @ embs[selected[0]]
    for _ in range(k - 1):
        combined = min_dist + quality_weight * scores
        for i in selected:
            combined[i] = -1
        nxt = int(np.argmax(combined))
        selected.append(nxt)
        new_d = 1 - embs @ embs[nxt]
        min_dist = np.minimum(min_dist, new_d)
    return selected


@dataclass
class LoraCandidate:
    face_id: int
    image_path: str
    bbox: tuple[int, int, int, int]
    det_score: float
    sharpness: float
    face_area: float
    yaw: float | None
    embedding: np.ndarray
    quality: float
    kind: str


def _load_candidates_for_person(db: Database, person_id: int) -> list[LoraCandidate]:
    cur = db.conn.execute(
        """SELECT f.id, i.path, f.x1, f.y1, f.x2, f.y2,
                  f.det_score, f.sharpness, f.face_area, f.yaw, f.embedding
           FROM faces f JOIN images i ON f.image_id = i.id
           WHERE f.person_id = ?""",
        (person_id,),
    )
    out: list[LoraCandidate] = []
    for row in cur:
        fid, path, x1, y1, x2, y2, det, sharp, area, yaw, emb_blob = row
        emb = blob_to_embedding(emb_blob)
        q = _quality_score(det, sharp, area, yaw)
        kind = _kind_from_face_area(area)
        out.append(
            LoraCandidate(
                face_id=fid,
                image_path=path,
                bbox=(x1, y1, x2, y2),
                det_score=det,
                sharpness=sharp,
                face_area=area,
                yaw=yaw,
                embedding=emb,
                quality=q,
                kind=kind,
            )
        )
    return out


def _read_image_unicode(path: str) -> np.ndarray | None:
    """Return None for any unreadable source — moved, deleted, permission denied.

    Without this, a single stale DB row aborts the whole `lensgrep lora` run
    with FileNotFoundError on `np.fromfile`.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_image_unicode(path: Path, img: np.ndarray, quality: int = 95) -> bool:
    ext = path.suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def build_lora_dataset(
    db: Database,
    person_name: str,
    out_dir: Path,
    *,
    size: int = 50,
    resolution: int = 1024,
    token: str | None = None,
    captions: str = "template",
    min_sharpness: float = 50.0,
    min_face_area: float = 0.005,
    min_det_score: float = 0.6,
) -> int:
    """Build a Flux/SDXL LoRA dataset from a tagged person.

    Returns: number of images written.
    """
    person = db.get_person(person_name)
    if person is None:
        raise ValueError(f"Person not found: {person_name}. Run `lensgrep name` first.")

    cands = _load_candidates_for_person(db, person.id)
    if not cands:
        raise ValueError(f"No faces assigned to {person_name}.")

    # quality gate
    cands = [
        c
        for c in cands
        if c.sharpness >= min_sharpness
        and c.face_area >= min_face_area
        and c.det_score >= min_det_score
    ]
    if not cands:
        raise ValueError("All candidates filtered out by quality gates. Lower thresholds?")

    # dedup per image (best face per file)
    by_path: dict[str, LoraCandidate] = {}
    for c in cands:
        prev = by_path.get(c.image_path)
        if prev is None or c.quality > prev.quality:
            by_path[c.image_path] = c
    cands = list(by_path.values())

    # diversity + kind balance bonus
    kind_counts: dict[str, int] = {}
    for c in cands:
        kind_counts[c.kind] = kind_counts.get(c.kind, 0) + 1
    max_kc = max(kind_counts.values())

    quality_arr = np.array([c.quality for c in cands])
    rarity = np.array([max_kc / kind_counts[c.kind] for c in cands])
    rarity = rarity / rarity.max()
    combined = quality_arr + 0.25 * rarity

    embs = np.stack([c.embedding for c in cands])
    pick = _farthest_point_sampling(embs, size, combined)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Refuse to clobber a directory that looks like a photo library by mistake.
    # We only delete files that match our own output naming convention.
    foreign = [
        f
        for f in out_dir.iterdir()
        if f.is_file()
        and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".txt"}
        and not _LENSGREP_OUTPUT_NAME.match(f.name)
    ]
    if foreign:
        raise FileExistsError(
            f"{out_dir} contains files lensgrep does not own "
            f"(e.g. {foreign[0].name}). Point --out-dir at an empty folder."
        )
    for f in list(out_dir.glob("*.jpg")) + list(out_dir.glob("*.txt")):
        if _LENSGREP_OUTPUT_NAME.match(f.name):
            f.unlink()

    tok = token or person.name.lower().replace(" ", "_")

    written = 0
    for rank, idx in enumerate(tqdm(pick, desc="lora"), 1):
        c = cands[idx]
        img = _read_image_unicode(c.image_path)
        if img is None:
            continue
        try:
            crop = smart_crop(img, c.bbox, target=resolution)
        except Exception:
            continue
        name = f"{rank:03d}_{c.kind}.jpg"
        if not _write_image_unicode(out_dir / name, crop):
            continue
        # caption
        if captions != "none":
            parts = [tok, "person", _kind_phrase(c.kind)]
            pp = _pose_phrase(c.yaw)
            if pp:
                parts.append(pp)
            (out_dir / f"{rank:03d}_{c.kind}.txt").write_text(", ".join(parts), encoding="utf-8")
        written += 1
    return written
