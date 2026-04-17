"""Forecasting models with a uniform fit/predict API.

Each model exposes:
    .fit(y: pd.Series) -> self
    .predict(h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]  # (mean, lo, hi)

Intervals are 80% prediction intervals (q=0.1 to q=0.9).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalNaive:
    """Forecast by repeating the last observed `season` values.

    Intervals use the empirical 10th/90th percentiles of in-sample one-step
    seasonal-naive residuals — a honest baseline for 80% prediction intervals.
    """

    def __init__(self, season: int = 7):
        self.season = season

    def fit(self, y: pd.Series) -> "SeasonalNaive":
        self.y_ = y.copy()
        # In-sample one-step seasonal-naive residuals.
        resid = y.iloc[self.season:].values - y.iloc[:-self.season].values
        self._lo_offset = float(np.percentile(resid, 10))
        self._hi_offset = float(np.percentile(resid, 90))
        return self

    def predict(self, h: int):
        last = self.y_.iloc[-self.season:].values
        reps = int(np.ceil(h / self.season))
        mean = np.tile(last, reps)[:h].astype(float)
        lo = mean + self._lo_offset
        hi = mean + self._hi_offset
        return mean, lo, hi
