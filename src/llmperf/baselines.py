"""Baselines: predict the performance of unmeasured configurations of a new input.

For each test input and budget k, a model sees the k measured configurations of that input and
predicts the configurations outside the largest budget (the same evaluation set for every k, so that
comparisons are paired). Learners are fitted on log performance.

    uv run python -m llmperf.baselines [--systems x264 gcc]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from llmperf.data import ROOT, SYSTEMS, load


def evaluation_sets(budgets: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per test input, the configurations measured under the largest budget (excluded from evaluation)."""
    largest = budgets[budgets["k"] == budgets["k"].max()]
    return {name: g["config"].to_numpy() for name, g in largest.groupby("input")}


def predict_all(configs, measures, budgets, target: str) -> pd.DataFrame:
    X = pd.get_dummies(configs, dtype=float)
    train = measures[measures["role"] == "train"]
    # Mean log performance of each configuration over the training inputs: a transferable profile.
    profile = np.log(train.pivot(index="config", columns="input", values=target)).mean(axis=1)
    test = measures[measures["role"] == "test"].set_index(["input", "config"])[target]
    measured_largest = evaluation_sets(budgets)
    rows = []
    for (name, k), g in budgets.groupby(["input", "k"]):
        seen = g["config"].to_numpy()
        unseen = np.setdiff1d(configs.index.to_numpy(), measured_largest[name])
        y_seen = np.log(test.loc[name].loc[seen].to_numpy())
        preds = {"mean": np.full(len(unseen), y_seen.mean()),
                 "profile_shift": profile.loc[unseen].to_numpy() + (y_seen - profile.loc[seen].to_numpy()).mean()}
        b, a = np.polyfit(profile.loc[seen].to_numpy(), y_seen, 1)
        preds["profile_linear"] = a + b * profile.loc[unseen].to_numpy()
        # Copy of the most similar measured configuration (Hamming distance over the options;
        # ties averaged), the control for an LLM that retrieves rather than regresses.
        hamming = (configs.loc[unseen].to_numpy()[:, None, :] != configs.loc[seen].to_numpy()[None, :, :]).sum(-1)
        nearest = hamming == hamming.min(axis=1, keepdims=True)
        preds["nearest"] = (nearest * y_seen).sum(axis=1) / nearest.sum(axis=1)
        preds["ridge"] = Ridge(alpha=1.0).fit(X.loc[seen], y_seen).predict(X.loc[unseen])
        preds["rf"] = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1) \
            .fit(X.loc[seen], y_seen).predict(X.loc[unseen])
        y_true = test.loc[name].loc[unseen].to_numpy()
        for method, p in preds.items():
            rows.append(pd.DataFrame({"input": name, "k": k, "target": target, "method": method,
                                      "config": unseen, "y": y_true, "pred": np.exp(p)}))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    args = p.parse_args()
    for name in args.systems:
        configs, measures, budgets = load(name)
        pred = pd.concat([predict_all(configs, measures, budgets, t) for t in SYSTEMS[name].targets],
                         ignore_index=True)
        out = ROOT / "results" / name / "baselines"
        out.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(out / "predictions.parquet")
        ape = (pred["pred"] - pred["y"]).abs() / pred["y"] * 100
        mape = pred.assign(ape=ape).groupby(["target", "method", "k", "input"])["ape"].mean().rename("mape")
        mape.reset_index().to_csv(out / "mape_per_input.csv", index=False)
        table = mape.groupby(["target", "method", "k"]).mean().unstack("k").round(1)
        table.to_csv(out / "summary.csv")
        print(f"== {name}\n{table}")


if __name__ == "__main__":
    main()
