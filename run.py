"""End-to-end pipeline: load data, backtest, write metrics and plots.

Run: python run.py
"""
from __future__ import annotations

from pathlib import Path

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

    print(f"\nOutputs written to {OUTPUTS}")


if __name__ == "__main__":
    main()
