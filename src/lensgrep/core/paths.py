"""Standard user paths via platformdirs."""

from __future__ import annotations

from pathlib import Path

from platformdirs import user_data_dir

APP_NAME = "lensgrep"
APP_AUTHOR = "lensgrep"


def data_dir() -> Path:
    """Cross-platform: %APPDATA%\\lensgrep on Win, ~/.local/share/lensgrep on Linux, etc."""
    p = Path(user_data_dir(APP_NAME, APP_AUTHOR))
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_path() -> Path:
    return data_dir() / "lensgrep.db"


def faiss_path() -> Path:
    return data_dir() / "faces.faiss"


def faiss_ids_path() -> Path:
    return data_dir() / "faces.faiss.ids"
