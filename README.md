# forecasting-toolkit

> Production forecasting on real data. State-space models, rolling-origin backtesting, and the method-selection trade-offs for when to reach for what.

## TL;DR

- **Data:** 3 years of NYC yellow-taxi daily pickups (1,096 observations, 2022-01 → 2024-12), streamed from the TLC parquet files and cached locally on first run.
- **Finding:** A state-space model (local level + weekly + Fourier annual) ties a seasonal-naive baseline on MAPE (~15%) but wins on every other axis — lower MASE (1.53 vs 1.61), lower sMAPE, and 80% prediction intervals that cover 87% empirically vs 59% for the baseline. The value of the sophisticated model isn't a point-accuracy win; it's calibrated uncertainty you can budget against.
- **Reproduce:** `git clone && pip install -r requirements.txt && python run.py` — full end-to-end run in under 2 minutes on the cached series, ~10 minutes from a cold start.

---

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

---

## What state-space actually does

The structural form is:

```
y_t  = μ_t + γ_t + s_t + ε_t              (observation)
μ_t  = μ_{t-1} + η_t                      (level, stochastic)
γ_t  = -Σ γ_{t-j} + ω_t,  j=1..6          (weekly seasonal, stochastic)
s_t  = Σ [a_k cos(2πkt/365.25) + b_k sin(2πkt/365.25)],  k=1..6   (Fourier annual, fixed)
```

`μ_t` is the filtered level — the underlying demand level after seasonality is removed. It's allowed to drift, but no slope is carried forward, which means the forecast doesn't run off on a trend the model can't actually see continuing. `γ_t` absorbs day-of-week — it sums to approximately zero over seven days and is allowed to slowly evolve so the mid-week vs. weekend gap can shift over years. `s_t` is the six-harmonic Fourier representation of annual seasonality — twelve parameters (six sines + six cosines) instead of 365 one-hot dummies, and its coefficients are fit once across the whole training window rather than being allowed to drift year-over-year, which prevents the annual component from soaking up low-frequency level changes.

The Kalman filter runs forward through the data computing the posterior for `μ_t` at each step given everything seen so far. Forecasts for `h` steps ahead come from iterating the state equations forward and integrating the observation equation — no bootstrapping, no hack. The 80% prediction interval is the 10th and 90th percentiles of that propagated forecast distribution.

The piece that matters in practice is that **every component is inspectable**. You can plot the filtered level on its own, see where the weekly pattern tightened or loosened, and look at the annual cycle as a separate curve. That decomposition is what makes state-space useful in finance and operations contexts — it's not just a number, it's an argument about what's driving the number.

---

## Backtesting is the metric, not the model

Most forecasting pitches stop at "here's our MAPE on the holdout." That's a lie by omission, because a single train/test split on a time-series gives you exactly one shot at a moving target — if that one test window happened to be unusually easy or unusually hard, your reported accuracy doesn't generalize.

Rolling-origin cross-validation fixes this. Instead of one split, we refit the model five times, each time training on all data through time *t* and forecasting the next 28 days, for five values of *t* marching forward. The reported accuracy is the average across folds. Variance across folds is a first-class signal too: a model whose MAPE swings from 6% to 33% fold-over-fold is different from one that stays near 14%, even if the averages are the same — and the per-fold bar chart in `outputs/fold_mape.png` is what exposes that.

This repo ships five metrics because each one is telling you something different:

- **MAPE** is the metric a Finance audience expects. Interpret in percent; sensitive to near-zero actuals.
- **sMAPE** is symmetric — it doesn't asymmetrically punish under-forecasts the way raw MAPE does. Useful when forecasts can be high or low with similar cost.
- **MASE** scales errors by the in-sample mean absolute error of a seasonal naive. MASE < 1 means your model beats naive on average — an honest, scale-free comparison.
- **Pinball loss at q=0.1, 0.5, 0.9** measures the quantile forecast, not just the point. A model with a low median pinball but high q=0.1 pinball is over-confident on the downside.
- **80% PI coverage** is the calibration check: does the nominal 80% interval actually contain the actual 80% of the time? If it's consistently around 60%, your intervals are too narrow and leadership is under-budgeting for variance.

MAPE alone hides four of these stories. Backtesting with all five is what moves a forecast from "a number on a slide" to "an object leadership can reason about."

---

## Results

Backtest: 5-fold rolling-origin, 28-day horizon, expanding training window (956 → 1,068 days).

| Model | MAPE ↓ | sMAPE ↓ | MASE ↓ | Pinball (median) ↓ | 80% PI coverage |
|---|---|---|---|---|---|
| SeasonalNaive | **14.06%** | **14.46%** | **1.607** | **8,210** | **58.6%** |
| StateSpace | **14.98%** | **13.61%** | **1.534** | **7,827** | **87.1%** |

(Values are averages across 5 folds. Regenerate with `python run.py`.)

The two models are a **wash on MAPE**: SeasonalNaive's 14.06% and StateSpace's 14.98% are indistinguishable given the per-fold variance (see `fold_mape.png` — StateSpace wins folds 1-3 and loses the holiday-adjacent folds 4-5). On every *other* metric the state-space model is better: lower sMAPE, lower MASE, lower median pinball, and 80% PI coverage much closer to the nominal 80% (SNaive's empirical intervals cover only 58.6% — they're consistently too narrow).

This is the honest picture of what a state-space model buys you on a single well-behaved series: the point forecast is *at best* equivalent to a well-chosen naive baseline, but you gain calibrated intervals, a decomposition you can point at in a review, and metrics that stay interpretable under the full quantile regime. On a portfolio of hundreds of series with weaker weekly structure, or with regressors, or with a hierarchy that has to reconcile, the gap opens up further — which is where the Roadmap picks up.

**Last fold — both models, StateSpace 80% PI shaded:**

![Forecast vs actual, last fold](outputs/forecast_vs_actual.png)

**Per-fold MAPE:**

![Per-fold MAPE](outputs/fold_mape.png)

---

## Roadmap

- [x] State-space: local level + weekly + Fourier annual
- [x] Seasonal Naive baseline
- [x] Rolling-origin backtest with MAPE, sMAPE, MASE, pinball loss, and PI coverage
- [ ] Hierarchical reconciliation (MinT, top-down, bottom-up) on zone → borough → city aggregation
- [ ] Bayesian Structural Time Series (BSTS) with regressors for events / holidays
- [ ] Gradient-boosted trees (LightGBM) as a non-parametric baseline on lagged features
- [ ] Prophet comparison with a short note on where its priors help and where they hurt
- [ ] Calibration diagnostics beyond 80% coverage (reliability diagrams, PIT histograms)

---

## References

- Durbin, J. & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- Harvey, A. C. (1990). *Forecasting, Structural Time Series Models and the Kalman Filter.* Cambridge University Press.
- Hyndman, R. J. & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
- Seabold, S. & Perktold, J. (2010). *statsmodels: Econometric and statistical modeling with python.* SciPy Proceedings.
- Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019). *Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization.* Journal of the American Statistical Association.
- Scott, S. L. & Varian, H. R. (2014). *Predicting the present with Bayesian structural time series.* International Journal of Mathematical Modelling and Numerical Optimisation.
- NYC Taxi & Limousine Commission. *Trip Record Data.* <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
