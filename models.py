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


class StateSpaceForecaster:
    """statsmodels UnobservedComponents — local linear trend + weekly + Fourier annual.

    If the full model fails to fit (convergence issues on short samples), we
    fall back to a simpler spec: local linear trend + weekly only. The fallback
    is logged so the caller knows.
    """

    def __init__(self, use_annual: bool = True, annual_harmonics: int = 6):
        self.use_annual = use_annual
        self.annual_harmonics = annual_harmonics
        self.used_fallback_ = False

    def _base_kwargs(self) -> dict:
        # Local level (stochastic intercept, fixed slope at 0) rather than LLT —
        # keeps the model flexible to slow drift without extrapolating a trend
        # slope over the forecast horizon, which biased point forecasts high.
        return {"level": "local level", "seasonal": 7}

    def fit(self, y: pd.Series) -> "StateSpaceForecaster":
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        self.y_ = y.copy()
        kwargs = self._base_kwargs()
        if self.use_annual:
            kwargs["freq_seasonal"] = [
                {"period": 365.25, "harmonics": self.annual_harmonics}
            ]
            # Deterministic annual cycle: fit Fourier coefficients once, don't let
            # them drift year-over-year. Prevents the annual component from soaking
            # up the low-frequency trend and projecting it forward.
            kwargs["stochastic_freq_seasonal"] = [False]

        try:
            model = UnobservedComponents(y.values.astype(float), **kwargs)
            self.res_ = model.fit(disp=False, maxiter=200)
        except Exception as exc:
            if self.use_annual:
                print(
                    f"[StateSpace] annual Fourier fit failed ({exc}); "
                    "falling back to weekly-only"
                )
                self.used_fallback_ = True
                fallback_kwargs = self._base_kwargs()
                model = UnobservedComponents(y.values.astype(float), **fallback_kwargs)
                self.res_ = model.fit(disp=False, maxiter=200)
            else:
                raise
        return self

    def predict(self, h: int):
        fc = self.res_.get_forecast(h)
        mean = np.asarray(fc.predicted_mean, dtype=float)
        ci = np.asarray(fc.conf_int(alpha=0.2), dtype=float)  # 80% PI
        lo = ci[:, 0]
        hi = ci[:, 1]
        return mean, lo, hi
