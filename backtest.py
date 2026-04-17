"""Rolling-origin backtest harness and forecast metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error


def compute_metrics(
    y_true,
    mean,
    lo,
    hi,
    train_season_diffs=None,
) -> dict:
    """Compute forecast accuracy metrics.

    Args:
        y_true: actuals over the forecast horizon (array-like, length h).
        mean: point forecast (array-like, length h).
        lo: lower bound of 80% PI (array-like, length h).
        hi: upper bound of 80% PI (array-like, length h).
        train_season_diffs: lag-7 differences of the training series, used to
            scale MASE. Pass None to skip MASE.

    Returns:
        dict with mape, smape, mase, pinball_10, pinball_50, pinball_90, coverage80.
    """
    y_true = np.asarray(y_true, dtype=float)
    mean = np.asarray(mean, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)

    mape = float(mean_absolute_percentage_error(y_true, mean))
    smape = float(
        np.mean(2.0 * np.abs(y_true - mean) / (np.abs(y_true) + np.abs(mean)))
    )

    if train_season_diffs is not None and len(train_season_diffs) > 0:
        mae_naive = float(np.mean(np.abs(train_season_diffs)))
        mase = float(np.mean(np.abs(y_true - mean)) / mae_naive) if mae_naive > 0 else float("nan")
    else:
        mase = float("nan")

    def _pinball(y, q_pred, q):
        diff = y - q_pred
        return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))

    pinball_10 = _pinball(y_true, lo, 0.1)
    pinball_50 = _pinball(y_true, mean, 0.5)
    pinball_90 = _pinball(y_true, hi, 0.9)

    coverage80 = float(np.mean((y_true >= lo) & (y_true <= hi)))

    return {
        "mape": mape,
        "smape": smape,
        "mase": mase,
        "pinball_10": pinball_10,
        "pinball_50": pinball_50,
        "pinball_90": pinball_90,
        "coverage80": coverage80,
    }
