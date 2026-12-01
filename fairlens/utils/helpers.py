from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def safe_float(value: Any, default: float = 0.0) -> float:
    """Convert a value to float or return a fallback."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def create_download_ready_df(data: dict[str, Any]) -> pd.DataFrame:
    """Convert a dictionary to a DataFrame for CSV export."""
    return pd.DataFrame(data)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
