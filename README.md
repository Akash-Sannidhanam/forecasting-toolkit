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
