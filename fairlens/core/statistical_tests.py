from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def two_proportion_z_test(y_true: pd.Series, y_pred: pd.Series, protected: pd.Series, privileged_group: str, unprivileged_group: str) -> dict[str, Any]:
    """Compute a two-proportion z-test for selection-rate differences across protected groups."""
    priv_mask = protected.astype(str) == privileged_group
    unpriv_mask = protected.astype(str) == unprivileged_group

    priv_pred = y_pred[priv_mask].to_numpy()
    unpriv_pred = y_pred[unpriv_mask].to_numpy()
    if len(priv_pred) == 0 or len(unpriv_pred) == 0:
        return {"result": "insufficient_samples", "p_value": None, "z_score": None, "message": "Insufficient samples in at least one protected group."}

    p1 = float(np.mean(priv_pred == 1))
    p2 = float(np.mean(unpriv_pred == 1))
    n1 = len(priv_pred)
    n2 = len(unpriv_pred)

    if n1 < 5 or n2 < 5:
        return {"result": "insufficient_samples", "p_value": None, "z_score": None, "message": "Sample size is too small for a stable z-test."}

    pooled = (n1 * p1 + n2 * p2) / (n1 + n2)
    if pooled in (0, 1):
        return {"result": "degenerate", "p_value": None, "z_score": None, "message": "Selection rates are degenerate; z-test cannot be computed."}
    expected_counts = (pooled * n1, (1 - pooled) * n1, pooled * n2, (1 - pooled) * n2)
    if any(expected < 5 for expected in expected_counts):
        return {
            "result": "insufficient_samples",
            "p_value": None,
            "z_score": None,
            "message": "Expected successes or failures are below 5 in at least one group; the normal approximation is unreliable.",
        }

    se = np.sqrt(pooled * (1 - pooled) * ((1 / n1) + (1 / n2)))
    z_score = (p1 - p2) / se if se > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    return {
        "result": "ok",
        "p_value": float(p_value),
        "z_score": float(z_score),
        "message": "Comparison of selection rates between privileged and unprivileged groups.",
    }
