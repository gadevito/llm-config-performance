"""Learners that use historical measurements as well as the k measurements of the new input.

The transfer baseline maps the mean log performance of each configuration over the training inputs (its
profile) linearly to the new input. Here a random forest and TabPFN receive the same profile as an extra
feature next to the one-hot options and are fitted on the k measurements, so that the methods with
historical data can be compared with conventional learners that draw on the same historical inputs.
Predictions go to results/<system>/baselines/history.parquet (methods rf_history and tabpfn_history).

    uv run python -m llmperf.history_learners
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from llmperf.baselines import evaluation_sets
from llmperf.data import MAIN, ROOT, SYSTEMS, load


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=MAIN)
    args = p.parse_args()
    key = ROOT / "tabpfn.txt"
    if "TABPFN_TOKEN" not in os.environ and key.exists():
        os.environ["TABPFN_TOKEN"] = key.read_text().strip()
    from tabpfn import TabPFNRegressor

    for name in args.systems:
        configs, measures, budgets = load(name)
        X = pd.get_dummies(configs, dtype=float)
        train = measures[measures["role"] == "train"]
        test = measures[measures["role"] == "test"].set_index(["input", "config"])
        held_out = evaluation_sets(budgets)
        rows = []
        for target in SYSTEMS[name].targets:
            profile = np.log(train.pivot(index="config", columns="input", values=target)).mean(axis=1)
            F = X.assign(profile=profile.loc[X.index].to_numpy())
            for (inp, k), g in budgets.groupby(["input", "k"]):
                seen = g["config"].to_numpy()
                unseen = np.setdiff1d(configs.index.to_numpy(), held_out[inp])
                y = np.log(test.loc[inp].loc[seen, target].to_numpy())
                preds = {
                    "rf_history": RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
                    .fit(F.loc[seen], y).predict(F.loc[unseen]),
                    "tabpfn_history": TabPFNRegressor(device="cpu", random_state=0)
                    .fit(F.loc[seen].to_numpy(), y).predict(F.loc[unseen].to_numpy()),
                }
                truth = test.loc[inp].loc[unseen, target].to_numpy()
                for method, pr in preds.items():
                    rows.append(pd.DataFrame({"input": inp, "k": k, "target": target, "method": method,
                                              "config": unseen, "y": truth, "pred": np.exp(pr)}))
            print(f"{name} {target} done", flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(ROOT / "results" / name / "baselines" / "history.parquet")


if __name__ == "__main__":
    main()
