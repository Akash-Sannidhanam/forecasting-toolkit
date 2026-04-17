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


class RollingOriginBacktest:
    """Rolling-origin (expanding window) cross-validation for forecasters.

    Each fold trains on y[:initial_train + f*horizon] and tests on the next
    `horizon` observations. Returns a tidy long-form DataFrame.
    """

    def __init__(self, y: pd.Series, folds: int = 5, horizon: int = 28):
        self.y = y
        self.folds = folds
        self.horizon = horizon
        self.initial_train = len(y) - folds * horizon
        if self.initial_train < 365:
            raise ValueError(
                f"Need at least 365 days of training data; "
                f"got {self.initial_train} with folds={folds}, horizon={horizon}."
            )

    def run(self, model_factory, model_name: str) -> pd.DataFrame:
        """Run all folds for a model.

        Args:
            model_factory: a zero-arg callable returning a fresh model instance.
            model_name: label for the `model` column in the output.

        Returns:
            DataFrame with columns [model, fold, horizon_step, date, y_true, y_pred, lo, hi].
        """
        rows = []
        for f in range(self.folds):
            train_end = self.initial_train + f * self.horizon
            test_start = train_end
            test_end = test_start + self.horizon

            y_train = self.y.iloc[:train_end]
            y_test = self.y.iloc[test_start:test_end]

            model = model_factory()
            model.fit(y_train)
            mean, lo, hi = model.predict(self.horizon)

            for i, (date, y_t) in enumerate(y_test.items()):
                rows.append({
                    "model": model_name,
                    "fold": f,
                    "horizon_step": i,
                    "date": date,
                    "y_true": float(y_t),
                    "y_pred": float(mean[i]),
                    "lo": float(lo[i]),
                    "hi": float(hi[i]),
                })
        return pd.DataFrame(rows)

    def season_diffs(self, fold: int, season: int = 7) -> np.ndarray:
        """Lag-`season` differences of the training window for fold `fold`.

        Used by callers to compute MASE scaling.
        """
        train_end = self.initial_train + fold * self.horizon
        vals = self.y.iloc[:train_end].values.astype(float)
        return vals[season:] - vals[:-season]
