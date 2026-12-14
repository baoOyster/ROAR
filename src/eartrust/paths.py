"""Data paths: single source of truth.

Data is not in git. The root is taken from the ``EARTRUST_DATA`` environment
variable (default: ``<repo>/data``) so the same code runs on Windows dev,
a GPU box (Colab/lab), and a Raspberry Pi 4B without changes.

    export EARTRUST_DATA=/mnt/datasets/ear     # Linux / RPi
    set   EARTRUST_DATA=E:\\datasets\\ear        # Windows
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_EARVN1 = "raw/earvn1"
RAW_VGGFACE_EAR = "raw/vggface_ear"
RAW_AWE_SEG = "raw/awe_seg"
RAW_RPI_CAPTURE = "raw/rpi_capture"
INTERIM = "interim"
PROCESSED = "processed"
ANNOTATIONS = "annotations"


def data_root() -> Path:
    """Data root. Does not create directories - only returns the path."""
    env = os.environ.get("EARTRUST_DATA")
    root = Path(env).expanduser() if env else PROJECT_ROOT / "data"
    return root.resolve()


def data_path(*parts: str) -> Path:
    """Join a relative path onto the data root."""
    return data_root().joinpath(*parts)


def manifests_dir() -> Path:
    """Immutable splits - live in git, not in data/."""
    return PROJECT_ROOT / "manifests"


def results_dir() -> Path:
    return PROJECT_ROOT / "results"
