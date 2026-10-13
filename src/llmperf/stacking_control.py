"""Control for stacking: the transfer baseline combined with a conventional learner instead of the LLM.

The same procedure as the stacking of Qwen3.8-27B is applied to TabPFN and to the random forest: their
predictions on the calibration inputs (the same rows as the LLM calibration run, fitted on the same k
measured configurations of each calibration input) give one weight per measure and budget, which is then
applied unchanged to the test inputs. For each dataset, measure and budget, one Holm family compares each
control stacking with the transfer baseline and the LLM stacking with each control stacking.
The direction of each contrast is also computed with the median MAPE over inputs and the mean absolute log
ratio. Results go to results/paper/stacking_control*.csv.

    uv run python -m llmperf.stacking_control
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from llmperf.compare import bootstrap, holm, per_input
from llmperf.data import ROOT, SYSTEMS, load
from llmperf.llm import calibration_budgets
from llmperf.paper_tables import DATASETS, OUT, calibration_predictions, calibration_weights, rq4_frame, stack
from llmperf.sensitivity import log_error

CONTROLS = ("tabpfn", "rf")
PAIRS = [("stack_tabpfn", "profile_linear"), ("stack_rf", "profile_linear"),
         ("stack", "stack_tabpfn"), ("stack", "stack_rf")]


def control_predictions(system: str, rows: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """TabPFN and random-forest predictions on calibration rows, by default those answered by the LLM."""
    from tabpfn import TabPFNRegressor

    configs, measures, _ = load(system)
    budgets = calibration_budgets(SYSTEMS[system], measures, configs, 10)
    X = pd.get_dummies(configs, dtype=float)
    train = measures[measures["role"] == "train"].set_index(["input", "config"])
    if rows is None:
        rows = calibration_predictions(system)
        rows = rows[rows["pred"].notna() & (rows["pred"] > 0)]  # the rows used for the LLM weights
    out = {c: [] for c in CONTROLS}
    for (inp, k, target), g in rows.groupby(["input", "k", "target"]):
        seen = budgets[(budgets["input"] == inp) & (budgets["k"] == k)]["config"].to_numpy()
        y = np.log(train.loc[inp].loc[seen, target].to_numpy())
        cfg = g["config"].to_numpy()
        models = {"tabpfn": TabPFNRegressor(device="cpu", random_state=0),
                  "rf": RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)}
        for name, model in models.items():
            pred = np.exp(model.fit(X.loc[seen].to_numpy(), y).predict(X.loc[cfg].to_numpy()))
            out[name].append(g[["input", "k", "target", "config"]].assign(pred=pred))
    return {c: pd.concat(v, ignore_index=True) for c, v in out.items()}


def main() -> None:
    key = ROOT / "tabpfn.txt"
    if "TABPFN_TOKEN" not in os.environ and key.exists():
        os.environ["TABPFN_TOKEN"] = key.read_text().strip()
    rows, weights, means, metrics = [], [], [], []
    for system in DATASETS:
        preds = control_predictions(system)
        d = rq4_frame(system)
        for c in CONTROLS:
            w = calibration_weights(system, predictions=preds[c])
            d[f"stack_{c}"] = stack(d, w, llm=c)
            weights += [{"system": system, "control": c, "target": t, "k": k, "w": v} for (t, k), v in w.items()]
        methods = ["profile_linear", "stack"] + [f"stack_{c}" for c in CONTROLS]
        mape, _ = per_input(d, methods)
        means.append(mape.groupby(["target", "k"]).mean().assign(system=system).reset_index())
        loge = log_error(d, methods)
        for (target, k), g in mape.groupby(["target", "k"]):
            lg = loge.loc[(target, k)]
            for a, b in PAIRS:
                metrics.append({"system": system, "target": target, "k": k, "method": a, "reference": b,
                                "mean": (g[a] - g[b]).mean(), "median": g[a].median() - g[b].median(),
                                "logerr": (lg[a] - lg[b]).mean()})
        for (target, k), g in mape.groupby(["target", "k"]):
            block = []
            for a, b in PAIRS:
                x = (g[a] - g[b]).dropna().to_numpy()
                lo, hi, p = bootstrap(x)
                block.append({"system": system, "target": target, "k": k, "method": a, "reference": b,
                              "diff": x.mean(), "lo": lo, "hi": hi, "p": p, "n": len(x)})
            block = pd.DataFrame(block)
            block["p_holm"] = holm(block["p"].to_numpy())
            rows.append(block)
        print(f"{system} done", flush=True)
    contrasts = pd.concat(rows, ignore_index=True)
    contrasts.round(4).to_csv(OUT / "stacking_control.csv", index=False)
    pd.DataFrame(weights).round(4).to_csv(OUT / "stacking_control_weights.csv", index=False)
    pd.concat(means).round(3).to_csv(OUT / "stacking_control_mape.csv", index=False)
    metrics = pd.DataFrame(metrics)
    metrics.round(4).to_csv(OUT / "stacking_control_metrics.csv", index=False)
    sig = contrasts["p_holm"] < 0.05
    for (a, b), g in contrasts.groupby(["method", "reference"], sort=False):
        s = sig[g.index]
        print(f"{a} vs {b}: lower in {int((s & (g['diff'] < 0)).sum())}, higher in {int((s & (g['diff'] > 0)).sum())}"
              f" of {len(g)} (point estimates lower in {int((g['diff'] < 0).sum())})")


if __name__ == "__main__":
    main()
