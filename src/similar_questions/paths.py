"""Project paths.

Paths are resolved relative to the repository root, so the package must be
installed in editable mode (the default for ``uv sync``).
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
PAIRS_FILE = DATA_DIR / "title-title-pair.parquet"
UNIQUE_TITLES_FILE = DATA_DIR / "unique-titles.parquet"
DATASET_FILE = DATA_DIR / "dataset.parquet"
