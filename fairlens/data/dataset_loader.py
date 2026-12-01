from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd


def generate_synthetic_dataset(n: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic binary classification dataset with a known bias pattern."""
    rng = np.random.default_rng(random_state)
    ages = rng.integers(18, 65, size=n)
    education = rng.integers(1, 6, size=n)
    hours = rng.integers(20, 60, size=n)
    sex = rng.choice(["Male", "Female"], size=n, p=[0.52, 0.48])

    sex_indicator = np.where(sex == "Female", 0, 1)
    latent_score = (
        0.03 * ages
        + 0.2 * education
        + 0.04 * hours
        - 0.8 * sex_indicator
        + rng.normal(0, 1.2, size=n)
    )
    target = (latent_score > np.median(latent_score)).astype(int)

    dataset = pd.DataFrame(
        {
            "age": ages,
            "education_level": education,
            "hours_per_week": hours,
            "occupation": rng.choice(["Professional", "Service", "Sales", "Labor"], size=n),
            "sex": sex,
            "marital_status": rng.choice(["Single", "Married", "Divorced"], size=n),
            "income_high": target,
        }
    )
    dataset["income_high"] = dataset["income_high"].astype(int)
    dataset["sex"] = dataset["sex"].astype(str)
    return dataset


def load_dataset(file_or_path: Optional[os_path_like] = None, sample_name: str = "synthetic") -> pd.DataFrame:
    """Load an uploaded CSV, the real cleaned Adult dataset, or a synthetic sample."""
    if file_or_path is not None:
        path = Path(file_or_path)
        if path.exists():
            return pd.read_csv(path)
        if hasattr(file_or_path, "read"):
            return pd.read_csv(file_or_path)
        raise FileNotFoundError(f"Dataset not found: {file_or_path}")

    if sample_name == "adult":
        adult_path = Path(__file__).resolve().parents[2] / "adult_income_cleaned.csv"
        if not adult_path.exists():
            raise FileNotFoundError(
                f"The cleaned Adult Income dataset is missing: {adult_path}"
            )
        return pd.read_csv(adult_path)
    return generate_synthetic_dataset(n=1800, random_state=42)


def dataset_preview(df: pd.DataFrame, max_rows: int = 10) -> pd.DataFrame:
    """Return a preview of the dataset."""
    return df.head(max_rows).copy()


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return summary metadata for a dataset."""
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "column_names": list(df.columns),
    }


os_path_like = Any
