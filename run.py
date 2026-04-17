"""End-to-end pipeline: load data, backtest, write metrics and plots.

Run: python run.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import RollingOriginBacktest, compute_metrics
from data_loader import load_daily_taxi
from models import SeasonalNaive, StateSpaceForecaster

OUTPUTS = Path(__file__).parent / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)


def backtest_all(y: pd.Series, bt: RollingOriginBacktest) -> pd.DataFrame:
    results = []
    model_specs = [
        ("SeasonalNaive", lambda: SeasonalNaive(season=7)),
        ("StateSpace", lambda: StateSpaceForecaster(use_annual=True, annual_harmonics=6)),
    ]
    for name, factory in model_specs:
        print(f"\nBacktesting {name}...")
        df = bt.run(factory, name)
        results.append(df)
    return pd.concat(results, ignore_index=True)


def summarize(all_df: pd.DataFrame, bt: RollingOriginBacktest) -> pd.DataFrame:
    """Aggregate metrics per (model, fold), then average across folds."""
    per_fold = []
    for name in all_df["model"].unique():
        sub = all_df[all_df["model"] == name]
        for fold in sorted(sub["fold"].unique()):
            f = sub[sub["fold"] == fold]
            season_diffs = bt.season_diffs(fold=int(fold), season=7)
            m = compute_metrics(
                f["y_true"].values,
                f["y_pred"].values,
                f["lo"].values,
                f["hi"].values,
                train_season_diffs=season_diffs,
            )
            m.update({"model": name, "fold": int(fold)})
            per_fold.append(m)

    per_fold_df = pd.DataFrame(per_fold)
    summary = (
        per_fold_df.drop(columns=["fold"])
        .groupby("model")
        .mean(numeric_only=True)
        .reset_index()
    )
    return per_fold_df, summary


def main():
    print("Loading NYC TLC yellow-taxi daily pickups 2022-01-01 -> 2024-12-31...")
    y = load_daily_taxi("2022-01-01", "2024-12-31")
    print(f"Loaded {len(y)} daily observations.")

    bt = RollingOriginBacktest(y, folds=5, horizon=28)
    all_df = backtest_all(y, bt)
    all_df.to_csv(OUTPUTS / "backtest_metrics.csv", index=False)

    per_fold_df, summary = summarize(all_df, bt)
    per_fold_df.to_csv(OUTPUTS / "backtest_per_fold.csv", index=False)
    summary.to_csv(OUTPUTS / "backtest_summary.csv", index=False)

    print("\n=== Per-model average across 5 folds ===")
    print(summary.to_string(index=False))

    plot_forecast_vs_actual(y, all_df, bt, OUTPUTS / "forecast_vs_actual.png")
    plot_fold_mape(per_fold_df, OUTPUTS / "fold_mape.png")

    print(f"\nOutputs written to {OUTPUTS}")


def plot_forecast_vs_actual(y: pd.Series, all_df: pd.DataFrame, bt: RollingOriginBacktest, out_path: Path):
    """Last-fold actual vs both models' forecasts, with state-space PI shading."""
    last_fold = bt.folds - 1
    train_end = bt.initial_train + last_fold * bt.horizon
    tail_start = max(0, train_end - 56)  # 8-week training tail for context

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(
        y.index[tail_start:train_end],
        y.iloc[tail_start:train_end].values,
        color="#444",
        linewidth=1.2,
        label="Training tail",
    )

    last_df = all_df[all_df["fold"] == last_fold].copy()
    last_df["date"] = pd.to_datetime(last_df["date"])

    snv = last_df[last_df["model"] == "SeasonalNaive"].sort_values("date")
    ss = last_df[last_df["model"] == "StateSpace"].sort_values("date")

    ax.plot(snv["date"], snv["y_true"], color="black", linewidth=1.4, label="Actual (test)")
    ax.plot(
        snv["date"],
        snv["y_pred"],
        color="#888",
        linestyle="--",
        linewidth=1.4,
        label="SeasonalNaive forecast",
    )
    ax.plot(
        ss["date"],
        ss["y_pred"],
        color="tab:blue",
        linewidth=1.6,
        label="StateSpace forecast",
    )
    ax.fill_between(
        ss["date"],
        ss["lo"],
        ss["hi"],
        alpha=0.18,
        color="tab:blue",
        label="StateSpace 80% PI",
    )

    ax.set_title(f"NYC taxi daily pickups — last fold ({last_fold + 1}/{bt.folds})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Trips")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fold_mape(per_fold_df: pd.DataFrame, out_path: Path):
    """Grouped bar: per-fold MAPE for each model."""
    fig, ax = plt.subplots(figsize=(8, 5))
    folds = sorted(per_fold_df["fold"].unique())
    x = np.arange(len(folds))
    width = 0.35

    snv = (
        per_fold_df[per_fold_df["model"] == "SeasonalNaive"]
        .sort_values("fold")["mape"].values
    )
    ss = (
        per_fold_df[per_fold_df["model"] == "StateSpace"]
        .sort_values("fold")["mape"].values
    )

    ax.bar(x - width / 2, snv, width, label="SeasonalNaive", color="#888")
    ax.bar(x + width / 2, ss, width, label="StateSpace", color="tab:blue")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {int(f) + 1}" for f in folds])
    ax.set_ylabel("MAPE")
    ax.set_title("Per-fold MAPE — StateSpace vs SeasonalNaive")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
