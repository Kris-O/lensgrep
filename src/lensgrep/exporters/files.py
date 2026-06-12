"""File exporter: copy/symlink photos of a tagged person to a folder."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..core.db import Database


def export_person_files(
    db: Database,
    person_name: str,
    out_dir: Path,
    *,
    limit: int = 1000,
    mode: str = "copy",  # "copy" | "symlink" | "hardlink"
) -> int:
    person = db.get_person(person_name)
    if person is None:
        raise ValueError(f"Person not found: {person_name}.")
    rows = db.find_images_for_person(person.id, limit=limit)
    if not rows:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    n = 0
    for _fid, path, _det, _sharp in rows:
        if path in seen:
            continue
        seen.add(path)
        src = Path(path)
        if not src.exists():
            continue
        dst = out_dir / src.name
        # avoid name collisions
        i = 1
        while dst.exists():
            dst = out_dir / f"{src.stem}_{i}{src.suffix}"
            i += 1
        try:
            if mode == "copy":
                shutil.copy2(src, dst)
            elif mode == "symlink":
                os.symlink(src, dst)
            elif mode == "hardlink":
                os.link(src, dst)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            n += 1
        except OSError:
            continue
    return n
