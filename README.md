# forecasting-toolkit

> Production forecasting on real data. State-space models, rolling-origin backtesting, and the method-selection trade-offs for when to reach for what.

This repo grew out of a pattern I kept running into as a Data Scientist — someone asks what next month's demand (orders, usage, traffic, revenue) is going to look like, and the honest answer is that a single-number forecast hides more than it reveals. You need intervals so leadership can size reserves against uncertainty, you need a decomposition so you can explain what's moving (trend, seasonality, shocks), and you need a backtest that didn't peek at the test window so the accuracy number you quote actually means something. State-space models sit at the intersection of those three needs, and this repo is the place I work through them the same way I learned A/B testing and causal inference — by running the analysis end to end on real data rather than reading about it.

It starts with a **local level + weekly + Fourier-annual** state-space model fit on three years of NYC yellow-taxi daily pickups (2022-01-01 → 2024-12-31), backtested against a seasonal naive baseline with rolling-origin cross-validation. The point of the demo isn't the MAPE number — it's the muscle of looking at a single-number forecast and asking *"what's the interval, what's the decomposition, and how did this model do when it didn't know the answer?"*

---

## Methods

| Method | Status | Use when |
|---|---|---|
| **State-space (local level + weekly + Fourier annual)** | ✅ Implemented (`models.py`) | You need a transparent level/seasonality decomposition with honest intervals |
| **Seasonal Naive baseline** | ✅ Implemented (`models.py`) | You need an honest floor — any model that doesn't beat SNaive isn't worth deploying |
| **Rolling-origin backtest (5 folds × 28-day horizon, expanding window)** | ✅ Implemented (`backtest.py`) | You're comparing forecasters and need a single train/test split to not be the whole story |
| **Hierarchical reconciliation (top-down / bottom-up / MinT)** | 🛠 Planned | You forecast at multiple aggregation levels and need the totals to add up |
| **Bayesian Structural Time Series (BSTS)** | 🛠 Planned | You want to feed in regressors (price changes, launches) and separate their signal from the trend |
| **Gradient-boosted trees (LightGBM)** | 🛠 Planned | Large panel of related series, lagged features, non-linear interactions |

---

## Quickstart

```bash
git clone https://github.com/Akash-Sannidhanam/forecasting-toolkit
cd forecasting-toolkit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

The first run downloads 36 months of NYC TLC yellow-taxi parquet files and caches a daily-aggregated series to `data/daily_taxi.parquet` (~20 KB). Subsequent runs use the cache.

Outputs land in `outputs/`:
- `backtest_metrics.csv` — every forecast point for every model × fold
- `backtest_per_fold.csv` — metrics aggregated per (model, fold)
- `backtest_summary.csv` — per-model averages across 5 folds
- `forecast_vs_actual.png` — last fold, both models, state-space PI shaded
- `fold_mape.png` — per-fold MAPE, grouped bar

---

## The NYC taxi example

The series is daily pickup counts of yellow taxis in NYC from the start of 2022 through the end of 2024 — roughly 1,096 observations. Three signals sit on top of each other:

- **A strong weekly rhythm.** Fridays and Saturdays are the weekly peak, Mondays and Tuesdays the trough. That's the dominant source of variation in the daily series and the reason SeasonalNaive is a real baseline rather than a straw man.
- **An annual cycle.** Summer tourism lifts demand, holiday weeks compress it. It's a smooth, multi-harmonic shape that a dummy-variable seasonality would blow up the parameter count on — Fourier terms (sine/cosine pairs at fractions of the year) capture it with twelve parameters (six sines + six cosines).
- **A slowly drifting level.** NYC trip volume has shifted over the window as ride-share behavior, tourism, and return-to-office patterns have evolved. A deterministic global mean would miss that; a stochastic *level* (a Kalman-filtered intercept that can drift) handles it without committing to a slope that the model then extrapolates forward over the forecast horizon — which matters on a 28-day horizon where a trend-driven projection can run off well ahead of the actual data.

Put those three together — local level + weekly seasonal + Fourier annual — and you get a model that decomposes the series into interpretable components: a filtered drifting level, a fixed day-of-week effect, and a slowly-varying annual curve. The Kalman filter runs forward through the data producing these components, and the intervals around the forecast come out of the same recursion rather than a bootstrap hack.

What I take away from the demo isn't the specific MAPE number. It's that when leadership asks *"what does next month look like?"* a single-number answer is a narrower answer than the situation warrants. The useful answer is: *"here's the mean, here's the 80% interval, and here's what's driving the shape."*

---

## When to use which method

| Data shape | Method | Why |
|---|---|---|
| One series, smooth level + seasonal, want interpretable components and honest intervals | **State-space (UnobservedComponents)** | Transparent decomposition, principled intervals from the Kalman recursion, handles drift via a stochastic level |
| One series, you know the ARIMA(p,d,q) signature from the ACF/PACF and you trust the stationarity story | **ARIMA / SARIMAX** | Older but well-understood; SARIMAX adds regressors; less interpretable than state-space for non-specialist audiences |
| Many related series + holidays, events, and you want a quick pipeline-ready model | **Prophet** | Opinionated, batteries-included, easy to onboard non-experts; less flexible when the series doesn't fit its priors |
| Large panel of related series with lagged features and cross-effects | **Gradient-boosted trees (LightGBM / CatBoost)** | Scales to thousands of series, soaks up non-linear interactions, but no native probabilistic forecasts (quantile loss helps) |
| Multi-level hierarchy (SKU → category → region), totals must add up | **Hierarchical reconciliation (MinT, top-down, bottom-up)** | Forecasts each level independently then reconciles; MinT produces coherent forecasts that minimize reconciliation error |
| Causal question on time-series (intervention effect, pricing change) | **BSTS / CausalImpact** | Models the counterfactual counterfactually; separates the intervention signal from the underlying trend/seasonal |
| Real A/B test is feasible | **A/B test, then a forecasting model on the residual** | Always preferred when possible; observational methods on a time-series are second-best by design |
