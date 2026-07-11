"""SQLite storage: images, faces, persons."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import db_path
from .refine import RefineFace

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    path        TEXT NOT NULL UNIQUE,
    mtime       REAL NOT NULL,
    size        INTEGER NOT NULL,
    width       INTEGER,
    height      INTEGER,
    exif_date   TEXT,
    scanned_at  REAL NOT NULL DEFAULT (strftime('%s','now')),
    face_count  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_images_path  ON images(path);
CREATE INDEX IF NOT EXISTS idx_images_mtime ON images(mtime);

CREATE TABLE IF NOT EXISTS persons (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    note        TEXT,
    created_at  REAL NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS faces (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id     INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    person_id    INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    cluster_id   INTEGER,
    x1           INTEGER NOT NULL,
    y1           INTEGER NOT NULL,
    x2           INTEGER NOT NULL,
    y2           INTEGER NOT NULL,
    det_score    REAL NOT NULL,
    sharpness    REAL NOT NULL,
    face_area    REAL NOT NULL,
    yaw          REAL,
    pitch        REAL,
    roll         REAL,
    gender       INTEGER,
    age          REAL,
    embedding    BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_faces_image   ON faces(image_id);
CREATE INDEX IF NOT EXISTS idx_faces_person  ON faces(person_id);
CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def embedding_to_blob(emb: np.ndarray) -> bytes:
    """Serialize 512-dim float32 vector to BLOB."""
    arr = np.ascontiguousarray(emb, dtype=np.float32)
    return arr.tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


@dataclass
class ImageRow:
    id: int
    path: str
    mtime: float
    size: int
    width: int | None
    height: int | None
    exif_date: str | None
    face_count: int


@dataclass
class FaceRow:
    id: int
    image_id: int
    person_id: int | None
    cluster_id: int | None
    bbox: tuple[int, int, int, int]
    det_score: float
    sharpness: float
    face_area: float
    embedding: np.ndarray


@dataclass
class PersonRow:
    id: int
    name: str
    note: str | None
    face_count: int = 0


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    """Idempotent ALTER TABLE ADD COLUMN — runs migrations forward-only."""
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def _run_migrations(conn: sqlite3.Connection) -> None:
    _ensure_column(conn, "images", "file_hash", "TEXT")  # SHA-256 hex
    _ensure_column(conn, "images", "phash", "TEXT")  # perceptual hash hex (64-bit)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_images_file_hash ON images(file_hash)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_images_phash     ON images(phash)")


class Database:
    def __init__(self, path: Path | None = None):
        self.path = path or db_path()
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        _run_migrations(self.conn)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # ---------- images ----------

    def upsert_image(
        self,
        path: str,
        mtime: float,
        size: int,
        width: int | None = None,
        height: int | None = None,
        exif_date: str | None = None,
        file_hash: str | None = None,
        phash: str | None = None,
    ) -> int:
        # Hashes must be overwritten — never COALESCE'd. On rescan, the file
        # contents may have changed but if the new hash computation fails
        # (None), keeping the OLD hash would let `dupes` make destructive
        # decisions based on stale metadata. We accept losing a hash over
        # acting on a wrong one.
        cur = self.conn.execute(
            """INSERT INTO images(path, mtime, size, width, height, exif_date,
                                  face_count, file_hash, phash)
               VALUES (?,?,?,?,?,?,0,?,?)
               ON CONFLICT(path) DO UPDATE SET
                   mtime=excluded.mtime,
                   size=excluded.size,
                   width=COALESCE(excluded.width, images.width),
                   height=COALESCE(excluded.height, images.height),
                   exif_date=COALESCE(excluded.exif_date, images.exif_date),
                   file_hash=excluded.file_hash,
                   phash=excluded.phash
               RETURNING id""",
            (path, mtime, size, width, height, exif_date, file_hash, phash),
        )
        row = cur.fetchone()
        return int(row[0])

    def get_image_by_path(self, path: str) -> ImageRow | None:
        cur = self.conn.execute(
            "SELECT id,path,mtime,size,width,height,exif_date,face_count FROM images WHERE path=?",
            (path,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return ImageRow(*row)

    def needs_rescan(self, path: str, mtime: float) -> bool:
        existing = self.get_image_by_path(path)
        if existing is None:
            return True
        return existing.mtime != mtime

    def delete_faces_for_image(self, image_id: int) -> None:
        self.conn.execute("DELETE FROM faces WHERE image_id=?", (image_id,))

    def snapshot_tagged_faces_for_image(self, image_id: int) -> list[tuple[int, np.ndarray]]:
        """Return [(person_id, embedding)] for every TAGGED face on this image.

        Used by Scanner before delete_faces_for_image during a rescan, so the
        person assignments can be remapped onto the freshly-detected faces by
        nearest-neighbor matching. Without this, a `--full` rescan blanks out
        every name the user has manually assigned.
        """
        cur = self.conn.execute(
            "SELECT person_id, embedding FROM faces WHERE image_id=? AND person_id IS NOT NULL",
            (image_id,),
        )
        return [(int(pid), blob_to_embedding(blob)) for pid, blob in cur]

    def set_face_count(self, image_id: int, n: int) -> None:
        self.conn.execute("UPDATE images SET face_count=? WHERE id=?", (n, image_id))

    # ---------- faces ----------

    def insert_face(
        self,
        image_id: int,
        bbox: tuple[int, int, int, int],
        det_score: float,
        sharpness: float,
        face_area: float,
        embedding: np.ndarray,
        yaw: float | None = None,
        pitch: float | None = None,
        roll: float | None = None,
        gender: int | None = None,
        age: float | None = None,
    ) -> int:
        x1, y1, x2, y2 = bbox
        cur = self.conn.execute(
            """INSERT INTO faces
               (image_id, x1, y1, x2, y2, det_score, sharpness, face_area,
                yaw, pitch, roll, gender, age, embedding)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                image_id,
                x1,
                y1,
                x2,
                y2,
                det_score,
                sharpness,
                face_area,
                yaw,
                pitch,
                roll,
                gender,
                age,
                embedding_to_blob(embedding),
            ),
        )
        return int(cur.lastrowid)

    def all_face_embeddings(self) -> tuple[list[int], np.ndarray]:
        """Return (face_ids, NxD matrix of embeddings) for clustering/FAISS."""
        cur = self.conn.execute("SELECT id, embedding FROM faces")
        ids = []
        embs = []
        for fid, blob in cur:
            ids.append(int(fid))
            embs.append(blob_to_embedding(blob))
        if not embs:
            return [], np.empty((0, 512), dtype=np.float32)
        return ids, np.stack(embs)

    def set_cluster_ids(self, mapping: Iterable[tuple[int, int]]) -> None:
        self.conn.executemany(
            "UPDATE faces SET cluster_id=? WHERE id=?", [(c, f) for f, c in mapping]
        )

    def assign_person_to_cluster(self, cluster_id: int, person_id: int) -> int:
        """Tag every face in a cluster with `person_id`, OVERWRITING any prior
        tags. The CLI surfaces this as an explicit user choice — re-running
        `lensgrep name 3 Alice` after a typo'd `lensgrep name 3 Mom` must
        actually move the faces, not silently no-op them.
        """
        cur = self.conn.execute(
            "UPDATE faces SET person_id=? WHERE cluster_id=?",
            (person_id, cluster_id),
        )
        return cur.rowcount

    def propagate_persons_through_clusters(self) -> int:
        """Spread an existing person_id to every face in the same cluster.

        Called after re-clustering an incremental scan: a freshly-detected
        face that lands in an already-named cluster otherwise stays
        person_id=NULL and is invisible to find/export/lora until the user
        re-runs `lensgrep name`.

        Returns the number of face rows updated.
        """
        # Build mapping (cluster_id -> person_id) where the cluster has at
        # least one tagged member. If a cluster ends up containing two
        # different persons (rare but possible after a tagging mistake) we
        # leave it alone — refuse to silently overwrite a human decision.
        cur = self.conn.execute(
            """SELECT cluster_id, COUNT(DISTINCT person_id) AS n_persons,
                      MIN(person_id) AS person_id
               FROM faces
               WHERE person_id IS NOT NULL
                 AND cluster_id IS NOT NULL
                 AND cluster_id >= 0
               GROUP BY cluster_id
               HAVING n_persons = 1"""
        )
        mapping = [(int(person_id), int(cluster_id)) for cluster_id, _, person_id in cur]
        total = 0
        for person_id, cluster_id in mapping:
            cur2 = self.conn.execute(
                """UPDATE faces
                   SET person_id = ?
                   WHERE cluster_id = ?
                     AND person_id IS NULL""",
                (person_id, cluster_id),
            )
            total += cur2.rowcount
        return total

    def assign_person_to_face(self, face_id: int, person_id: int) -> None:
        self.conn.execute("UPDATE faces SET person_id=? WHERE id=?", (person_id, face_id))

    def faces_for_person(self, person_id: int) -> list[RefineFace]:
        """Return tagged faces for a person with the inputs needed by `refine`."""
        cur = self.conn.execute(
            """SELECT id, embedding, det_score, sharpness, face_area
               FROM faces
               WHERE person_id = ?
               ORDER BY id""",
            (person_id,),
        )
        return [
            RefineFace(
                id=int(fid),
                embedding=blob_to_embedding(blob),
                det_score=float(det),
                sharpness=float(sharp),
                face_area=float(area),
            )
            for fid, blob, det, sharp, area in cur
        ]

    def untag_faces(self, face_ids: Iterable[int]) -> int:
        """Clear person_id on the given faces and return the number of rows changed."""
        ids = [int(face_id) for face_id in face_ids]
        if not ids:
            return 0

        updated = 0
        with self.tx():
            for face_id in ids:
                cur = self.conn.execute("UPDATE faces SET person_id=NULL WHERE id=?", (face_id,))
                updated += cur.rowcount
        return updated

    # ---------- persons ----------

    def upsert_person(self, name: str, note: str | None = None) -> int:
        cur = self.conn.execute(
            """INSERT INTO persons(name, note) VALUES (?,?)
               ON CONFLICT(name) DO UPDATE SET note=COALESCE(excluded.note, persons.note)
               RETURNING id""",
            (name, note),
        )
        return int(cur.fetchone()[0])

    def get_person(self, name: str) -> PersonRow | None:
        cur = self.conn.execute(
            """SELECT p.id, p.name, p.note,
                      (SELECT COUNT(*) FROM faces f WHERE f.person_id=p.id) as fc
               FROM persons p WHERE p.name=?""",
            (name,),
        )
        row = cur.fetchone()
        return PersonRow(*row) if row else None

    def list_persons(self) -> list[PersonRow]:
        cur = self.conn.execute(
            """SELECT p.id, p.name, p.note,
                      (SELECT COUNT(*) FROM faces f WHERE f.person_id=p.id) as fc
               FROM persons p
               ORDER BY fc DESC, p.name"""
        )
        return [PersonRow(*r) for r in cur]

    # ---------- queries ----------

    def cluster_summary(self, min_size: int = 5) -> list[tuple[int, int, int | None, str | None]]:
        """Return [(cluster_id, face_count, person_id, person_name), ...] sorted by size desc."""
        cur = self.conn.execute(
            """SELECT cluster_id, n, pid,
                      (SELECT name FROM persons WHERE id = pid)
               FROM (
                   SELECT f.cluster_id AS cluster_id,
                          COUNT(*) AS n,
                          MAX(f.person_id) AS pid
                   FROM faces f
                   WHERE f.cluster_id IS NOT NULL AND f.cluster_id >= 0
                   GROUP BY f.cluster_id
                   HAVING n >= ?
               )
               ORDER BY n DESC""",
            (min_size,),
        )
        return list(cur)

    def find_images_for_person(
        self, person_id: int, limit: int = 200
    ) -> list[tuple[int, str, float, float]]:
        """Return (face_id, image_path, det_score, sharpness) for given person,
        best image first.

        Pick the highest-quality face per image BEFORE limiting — otherwise a
        photo with two tagged faces fills two LIMIT slots, and the user asking
        for 50 pictures may only see 30 distinct ones.
        """
        cur = self.conn.execute(
            """WITH ranked AS (
                   SELECT f.id, f.image_id, f.det_score, f.sharpness,
                          (f.det_score * 0.4 + MIN(f.sharpness/500.0, 1.0) * 0.6) AS q,
                          ROW_NUMBER() OVER (
                              PARTITION BY f.image_id
                              ORDER BY (f.det_score * 0.4 + MIN(f.sharpness/500.0, 1.0) * 0.6) DESC, f.id
                          ) AS rn
                   FROM faces f
                   WHERE f.person_id = ?
               )
               SELECT r.id, i.path, r.det_score, r.sharpness
               FROM ranked r JOIN images i ON r.image_id = i.id
               WHERE r.rn = 1
               ORDER BY r.q DESC
               LIMIT ?""",
            (person_id, limit),
        )
        return list(cur)

    def stats(self) -> dict:
        c = self.conn.execute
        return {
            "images": c("SELECT COUNT(*) FROM images").fetchone()[0],
            "images_with_faces": c("SELECT COUNT(*) FROM images WHERE face_count > 0").fetchone()[
                0
            ],
            "faces": c("SELECT COUNT(*) FROM faces").fetchone()[0],
            "persons": c("SELECT COUNT(*) FROM persons").fetchone()[0],
            "clusters": c(
                "SELECT COUNT(DISTINCT cluster_id) FROM faces WHERE cluster_id IS NOT NULL AND cluster_id >= 0"
            ).fetchone()[0],
            "unassigned": c("SELECT COUNT(*) FROM faces WHERE person_id IS NULL").fetchone()[0],
            "hashed_images": c("SELECT COUNT(*) FROM images WHERE phash IS NOT NULL").fetchone()[0],
        }

    # ---------- dedupe ----------

    def all_images_with_phash(
        self,
    ) -> list[tuple[int, str, int, int | None, int | None, str | None, float, str | None]]:
        """Return (id, path, size, width, height, exif_date, mtime, phash) for images that have a phash."""
        cur = self.conn.execute(
            """SELECT id, path, size, width, height, exif_date, mtime, phash
               FROM images
               WHERE phash IS NOT NULL"""
        )
        return list(cur)

    def exact_dupe_groups(
        self,
    ) -> list[list[tuple[int, str, int, int | None, int | None, str | None, float]]]:
        """Return groups of bit-identical images (same SHA-256). Each group has 2+ rows.

        Uses a row-per-image query and groups in Python — earlier versions
        packed each row into a delimited string via GROUP_CONCAT, which
        misparsed POSIX paths containing `|` or newlines.
        """
        cur = self.conn.execute(
            """SELECT file_hash, id, path, size, width, height, exif_date, mtime
               FROM images
               WHERE file_hash IS NOT NULL
                 AND file_hash IN (
                     SELECT file_hash FROM images
                     WHERE file_hash IS NOT NULL
                     GROUP BY file_hash
                     HAVING COUNT(*) > 1
                 )
               ORDER BY file_hash, id"""
        )
        groups_by_hash: dict[str, list[tuple]] = {}
        for file_hash, iid, path, size, width, height, exif_date, mtime in cur:
            groups_by_hash.setdefault(file_hash, []).append(
                (int(iid), path, int(size), width, height, exif_date, float(mtime))
            )
        groups = list(groups_by_hash.values())
        return groups

    def delete_image_by_id(self, image_id: int) -> None:
        self.conn.execute("DELETE FROM images WHERE id=?", (image_id,))
