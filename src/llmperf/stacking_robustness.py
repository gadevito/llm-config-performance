"""Robustness of the stacking control (llmperf.stacking_control) and fine-tuning against the control stackings.

1. All-query: unparseable, zero or negative answers of the LLM replaced by the geometric mean of the k
   measurements, on the calibration inputs (weights of the LLM and of the controls refitted on the same rows)
   and on the test inputs; the control family is recomputed and its decisions compared.
2. Leave one input out on GCC and x264 (ICPE): each significant contrast of the control family recomputed
   without each test input, Holm family included; the weights are unchanged (fitted on calibration inputs).
3. Further draws of the measured configurations (llmperf.data --draws): the control family recomputed on each
   draw with the weights of the original calibration.
4. The within-system fine-tuned model against the transfer baseline stacked with TabPFN and with the random
   forest, in a separate Holm family per dataset, measure and budget.
Results go to results/paper/stacking_robustness_*.csv.

    uv run python -m llmperf.stacking_robustness
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from llmperf.compare import bootstrap, holm, per_input
from llmperf.data import DRAWS, ROOT, SYSTEMS, load
from llmperf.llm import calibration_budgets
from llmperf.paper_tables import DATASETS, OUT, calibration_predictions, calibration_weights, rq4_frame, stack
from llmperf.stacking_control import CONTROLS, PAIRS, control_predictions

FT_PAIRS = [("ft_within", "stack_tabpfn"), ("ft_within", "stack_rf")]
KEY = ["system", "target", "k", "method", "reference"]


def family(mape: pd.DataFrame, pairs: list[tuple[str, str]], meta: dict) -> pd.DataFrame:
    """Paired contrasts with Holm adjustment within each (target, budget)."""
    rows = []
    for (target, k), g in mape.groupby(["target", "k"]):
        block = []
        for a, b in pairs:
            x = (g[a] - g[b]).dropna().to_numpy()
            lo, hi, p = bootstrap(x)
            block.append({**meta, "target": target, "k": k, "method": a, "reference": b, "diff": x.mean(),
                          "lo": lo, "hi": hi, "p": p, "n": len(x)})
        block = pd.DataFrame(block)
        block["p_holm"] = holm(block["p"].to_numpy())
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def decision(c: pd.DataFrame) -> np.ndarray:
    return np.where(c["p_holm"] < 0.05, np.sign(c["diff"]), 0)


def fallback_rows(system: str) -> pd.DataFrame:
    """Calibration answers of the LLM with unparseable, zero or negative ones replaced by the geometric mean."""
    configs, measures, _ = load(system)
    budgets = calibration_budgets(SYSTEMS[system], measures, configs, 10)
    train = measures[measures["role"] == "train"].set_index(["input", "config"])
    rows = calibration_predictions(system)
    bad = ~(rows["pred"] > 0)
    for i in rows.index[bad]:
        r = rows.loc[i]
        seen = budgets[(budgets["input"] == r["input"]) & (budgets["k"] == r["k"])]["config"].to_numpy()
        rows.loc[i, "pred"] = float(np.exp(np.log(train.loc[r["input"]].loc[seen, r["target"]]).mean()))
    print(f"{system}: {int(bad.sum())} calibration answers replaced", flush=True)
    return rows


def with_controls(d: pd.DataFrame, weights: dict[str, dict]) -> pd.DataFrame:
    for c in CONTROLS:
        d[f"stack_{c}"] = stack(d, weights[c], llm=c)
    return d


def main() -> None:
    key = ROOT / "tabpfn.txt"
    if "TABPFN_TOKEN" not in os.environ and key.exists():
        os.environ["TABPFN_TOKEN"] = key.read_text().strip()
    methods = ["profile_linear", "stack", "ft_within"] + [f"stack_{c}" for c in CONTROLS]
    base, allq, draws, ft, loio = [], [], [], [], []
    for system in DATASETS:
        preds = control_predictions(system)
        weights = {c: calibration_weights(system, predictions=preds[c]) for c in CONTROLS}
        d = with_controls(rq4_frame(system), weights)
        mape, _ = per_input(d, methods)
        original = family(mape, PAIRS, {"system": system})
        base.append(original)
        ft.append(family(mape, FT_PAIRS, {"system": system}))

        # 1. all-query, with the LLM weights refitted on the same calibration rows as the controls
        rows = fallback_rows(system)
        preds_all = control_predictions(system, rows[["input", "k", "target", "config", "pred"]])
        w_all = {c: calibration_weights(system, predictions=preds_all[c]) for c in CONTROLS}
        da = rq4_frame(system, fallback=True)
        da["stack"] = stack(da, calibration_weights(system, predictions=rows))
        da = with_controls(da, w_all)
        allq.append(family(per_input(da, methods)[0], PAIRS, {"system": system}))

        # 2. leave one input out on the datasets with the fewest test inputs
        if system in ("gcc", "x264_icpe"):
            sig = original[original["p_holm"] < 0.05]
            for inp in mape.index.get_level_values("input").unique():
                c = family(mape.drop(index=inp, level="input"), PAIRS, {"system": system, "dropped": inp})
                loio.append(sig[KEY + ["diff"]].merge(c, on=KEY, suffixes=("", "_drop")))

        # 3. further draws, with the weights of the original calibration
        for k_draw in DRAWS:
            name = f"{system}_draw{k_draw}"
            dd = with_controls(rq4_frame(name), weights)
            draws.append(family(per_input(dd, methods)[0], PAIRS, {"system": system, "draw": k_draw}))
        print(f"{system} done", flush=True)

    base, allq, ft = pd.concat(base), pd.concat(allq), pd.concat(ft)
    m = base.merge(allq, on=KEY, suffixes=("", "_all"))
    m["decision"] = decision(m)
    m["decision_all"] = np.where(m["p_holm_all"] < 0.05, np.sign(m["diff_all"]), 0)
    m.round(4).to_csv(OUT / "stacking_robustness_all_query.csv", index=False)
    print(f"all-query: {int((m['decision'] != m['decision_all']).sum())} of {len(m)} decisions change, "
          f"{int((np.sign(m['diff']) != np.sign(m['diff_all'])).sum())} directions change")

    lo = pd.concat(loio, ignore_index=True)
    lo["same"] = np.sign(lo["diff_drop"]) == np.sign(lo["diff"])
    lo["still"] = lo["p_holm"] < 0.05
    agg = lo.groupby(KEY).agg(diff=("diff", "first"), sign_kept=("same", "all"), sig_kept=("still", "all")).reset_index()
    agg.to_csv(OUT / "stacking_robustness_loio.csv", index=False)
    print(f"leave one input out: {len(agg)} significant contrasts, direction kept in {int(agg['sign_kept'].sum())}, "
          f"significance kept in {int(agg['sig_kept'].sum())}")

    dr = pd.concat(draws)
    dr.round(4).to_csv(OUT / "stacking_robustness_draws.csv", index=False)
    for (a, b, w), g in dr.assign(budget=np.where(dr["k"] == 5, "k=5", "k>=20")).groupby(
            ["method", "reference", "draw"], sort=False):
        s = g["p_holm"] < 0.05
        by = g.assign(low=s & (g["diff"] < 0), high=s & (g["diff"] > 0)).groupby(np.where(g["k"] == 5, "k=5", "k>=20"))
        print(f"draw {w} {a} vs {b}: " + ", ".join(f"{i} lower {int(x['low'].sum())} higher {int(x['high'].sum())}"
                                                    for i, x in by))
    o = base.assign(budget=np.where(base["k"] == 5, "k=5", "k>=20"))
    for (a, b), g in o.groupby(["method", "reference"], sort=False):
        s = g["p_holm"] < 0.05
        by = g.assign(low=s & (g["diff"] < 0), high=s & (g["diff"] > 0)).groupby("budget")
        print(f"original {a} vs {b}: " + ", ".join(f"{i} lower {int(x['low'].sum())} higher {int(x['high'].sum())}"
                                                    for i, x in by))

    ft.round(4).to_csv(OUT / "stacking_robustness_ft.csv", index=False)
    for (a, b), g in ft.groupby(["method", "reference"], sort=False):
        s = g["p_holm"] < 0.05
        by = g.assign(low=s & (g["diff"] < 0), high=s & (g["diff"] > 0)).groupby(np.where(g["k"] == 5, "k=5", "k>=20"))
        print(f"{a} vs {b}: " + ", ".join(f"{i} lower {int(x['low'].sum())} higher {int(x['high'].sum())}" for i, x in by))


if __name__ == "__main__":
    main()
