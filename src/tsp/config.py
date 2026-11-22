"""Path configuration. Every path comes from the environment with a loud default."""

from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("HOME", "/home/michael"))

BLENDER_BIN = Path(
    os.environ.get("BLENDER_BIN", str(HOME / ".local/share/blender/blender"))
)

PROJECT_ROOT = Path(
    os.environ.get("TSP_ROOT", str(Path(__file__).resolve().parents[2]))
)

DATA_DIR = Path(os.environ.get("TSP_DATA", str(PROJECT_ROOT / "data")))
OUT_DIR = Path(os.environ.get("TSP_OUT", str(PROJECT_ROOT / "out")))


def ensure_dirs() -> None:
    for d in (DATA_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def check() -> dict:
    return {
        "blender": {"path": str(BLENDER_BIN), "exists": BLENDER_BIN.exists()},
        "project_root": str(PROJECT_ROOT),
        "data_dir": str(DATA_DIR),
        "out_dir": str(OUT_DIR),
    }
