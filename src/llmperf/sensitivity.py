"""Sensitivity of the main conclusions to failure handling, to the error summary and to single inputs.

1. Full coverage: every run with unparseable answers replaced by the mean baseline (the geometric mean of the
   k measurements), with the contrasts of Table 3 (named and anonymised runs against TabPFN) recomputed.
2. Error summary: the best method of each group, and the sign of the difference between Qwen3.8-27B and the
   best baseline, by mean MAPE, by median MAPE and by mean absolute log ratio (insensitive to small values).
3. Leave one input out on GCC and x264 (ICPE): every significant contrast of Qwen3.8-27B and of the methods
   with historical data recomputed without each test input in turn, Holm family included.
4. The nameless and anonymised variants against TabPFN with five measurements.
5. Spearman correlations of Qwen3.8-27B and TabPFN on the inputs where both are defined.
6. All-query analysis: every contrast of the paper (all models, variants and historical methods) recomputed with
   unparseable or non-positive answers replaced by the mean baseline, with its Holm family.
7. Error summary of the principal historical comparisons: direction of stacking against transfer and of the
   within-system fine-tuned model against Qwen3.8-27B and TabPFN+H by mean MAPE, median MAPE and log ratio.
8. Non-positive answers of every run.
9. Study-wide Holm: all 153 comparisons of the named Qwen3.8-27B with the baselines that use only the new
   measurements corrected jointly, with raw p-values of zero also replaced by 2/10,000, the smallest positive
   value of the bootstrap p-value.
Results go to results/paper/sensitivity_*.csv; name steps to run only some of them.

    uv run python -m llmperf.sensitivity
    uv run python -m llmperf.sensitivity all_query rq4_metrics nonpositive
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from llmperf.compare import BASELINES, bootstrap, holm, merged, per_input
from llmperf.data import ROOT
from llmperf.paper_tables import DATASETS, HISTORY, MODELS, OUT, evaluate, rq4, rq4_frame

LEFT = ["nearest", "ridge", "rf", "deepperf", "tabpfn"]


def log_error(d: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Mean absolute log ratio between prediction and measurement per (target, k, input)."""
    e = np.log(d[methods].astype(float).where(d[methods] > 0)).sub(np.log(d["y"]), axis=0).abs()
    return e.assign(target=d["target"], k=d["k"], input=d["input"]).groupby(["target", "k", "input"]).mean()


def full_coverage() -> pd.DataFrame:
    rows = []
    for system in DATASETS:
        for model in MODELS:
            for run in (model, f"{model}_anon"):
                if not (ROOT / "results" / system / "llm" / "cache" / f"{run}.jsonl").exists():
                    continue
                d, _ = merged(system, [run], keep_missing=True)
                if run not in d:
                    continue
                d[run] = d[run].fillna(d["mean"])
                mape, _ = per_input(d, [run, "tabpfn"])
                for (target, k), g in mape.groupby(["target", "k"]):
                    x = (g[run] - g["tabpfn"]).dropna().to_numpy()
                    _, _, p = bootstrap(x)
                    rows.append({"system": system, "run": run, "target": target, "k": k,
                                 "mape": g[run].mean(), "diff_tabpfn": x.mean(), "p": p})
    return pd.DataFrame(rows)


def summaries() -> pd.DataFrame:
    rows = []
    for system in DATASETS:
        d, _ = merged(system, ["qwen3.8-27b"])
        methods = ["qwen3.8-27b"] + [b for b in LEFT if b in d.columns]
        mape, _ = per_input(d, methods)
        loge = log_error(d, methods)
        h, _ = rq4(system)
        hist = [m for m in HISTORY if m in h.columns]
        for (target, k), g in mape.groupby(["target", "k"]):
            lg = loge.loc[(target, k)]
            hg = h.loc[(target, k)][hist]
            base = g[LEFT[:]].mean().dropna()
            row = {"system": system, "target": target, "k": k}
            for name, agg, src in (("mean", "mean", g), ("median", "median", g), ("logerr", "mean", lg)):
                b = src[base.index].agg(agg)
                row[f"llm_minus_best_{name}"] = src["qwen3.8-27b"].agg(agg) - b.min()
            for name, agg in (("mean", "mean"), ("median", "median")):
                row[f"best_history_{name}"] = hg.agg(agg).idxmin()
            rows.append(row)
    return pd.DataFrame(rows)


def contrast_rows(per: pd.DataFrame, families: dict[str, list[tuple[str, str]]], meta: dict) -> list[dict]:
    """Paired contrasts (a minus b) with Holm adjustment within each family of each (target, budget)."""
    rows = []
    for (target, k), g in per.groupby(["target", "k"]):
        for pairs in families.values():
            block = []
            for a, b in pairs:
                if a not in g or b not in g:
                    continue
                x = (g[a] - g[b]).dropna().to_numpy()
                if len(x) == 0:
                    continue
                _, _, p = bootstrap(x)
                block.append({**meta, "target": target, "k": k, "method": a, "reference": b,
                              "diff": x.mean(), "p": p})
            if block:
                block = pd.DataFrame(block)
                block["p_holm"] = holm(block["p"].to_numpy())
                rows += block.to_dict("records")
    return rows


def leave_one_input_out() -> pd.DataFrame:
    """Significant contrasts of Qwen3.8-27B (RQ1, RQ2) and of the historical methods (RQ4) on GCC and x264
    (ICPE), recomputed without each test input in turn."""
    out = []
    for system in ("gcc", "x264_icpe"):
        mape, _, _ = evaluate(system, "qwen3.8-27b")
        model = "qwen3.8-27b"
        named = {"named": [(c, model) for c in mape if c.startswith(f"{model}_")]
                 + [(model, b) for b in BASELINES if b in mape and b not in ("rf_history", "tabpfn_history")]}
        h, _ = rq4(system)
        history = ["profile_linear", "rf_history", "tabpfn_history"]
        fam4 = {"ft_within": [("ft_within", r) for r in ["qwen3.5-2b", "qwen3.8-27b", "tabpfn"] + history],
                "ft_loso": [("ft_loso", r) for r in ["qwen3.5-2b", "qwen3.8-27b", "ft_within", "tabpfn"] + history],
                "stack": [("stack", r) for r in ["qwen3.8-27b"] + history]}
        for per, fam, tag in ((mape, named, "rq1_rq2"), (h, fam4, "rq4")):
            full = pd.DataFrame(contrast_rows(per, fam, {"system": system, "set": tag}))
            inputs = per.index.get_level_values("input").unique()
            drops = pd.concat([pd.DataFrame(contrast_rows(per.drop(index=i, level="input"), fam,
                                                          {"system": system, "set": tag})) for i in inputs])
            key = ["system", "set", "target", "k", "method", "reference"]
            m = full[full["p_holm"] < 0.05].merge(drops, on=key, suffixes=("", "_drop"))
            agg = m.groupby(key).apply(lambda g: pd.Series({
                "diff": g["diff"].iloc[0], "sign_kept": bool((np.sign(g["diff_drop"]) == np.sign(g["diff"])).all()),
                "sig_kept": int((g["p_holm_drop"] < 0.05).sum()), "drops": len(g)}), include_groups=False)
            out.append(agg.reset_index())
            print(f"{system} {tag} done", flush=True)
    return pd.concat(out, ignore_index=True)


def nameless_vs_tabpfn() -> pd.DataFrame:
    rows = []
    for system in DATASETS:
        mape, _, _ = evaluate(system, "qwen3.8-27b")
        for run in ("qwen3.8-27b", "qwen3.8-27b_nameless", "qwen3.8-27b_anon"):
            if run not in mape:
                continue
            for (target, k), g in mape.groupby(["target", "k"]):
                if k != 5:
                    continue
                x = (g[run] - g["tabpfn"]).dropna().to_numpy()
                if len(x):
                    lo, hi, p = bootstrap(x)
                    rows.append({"system": system, "target": target, "run": run, "diff": x.mean(),
                                 "lo": lo, "hi": hi, "p": p})
    return pd.DataFrame(rows)


def spearman_paired() -> pd.DataFrame:
    rows = []
    for system in DATASETS:
        d, _ = merged(system, ["qwen3.8-27b"])
        _, spear = per_input(d, ["qwen3.8-27b", "tabpfn"])
        for (target, k), g in spear.groupby(["target", "k"]):
            both = g.dropna()
            rows.append({"system": system, "target": target, "k": k, "inputs": len(g), "paired": len(both),
                         "rho_llm": both["qwen3.8-27b"].mean(), "rho_tabpfn": both["tabpfn"].mean(),
                         "rho_llm_all": g["qwen3.8-27b"].mean(), "rho_tabpfn_all": g["tabpfn"].mean()})
    return pd.DataFrame(rows)


def all_query() -> pd.DataFrame:
    key = ["system", "model", "target", "k", "method", "reference"]
    original = pd.read_csv(OUT / "contrasts.csv")
    original4 = pd.read_csv(OUT / "rq4_contrasts.csv").assign(model="history")
    rows, rows4 = [], []
    for system in DATASETS:
        for model in MODELS:
            rows.append(evaluate(system, model, fallback=True)[2])
        rows4.append(rq4(system, fallback=True)[1].assign(model="history"))
        print(f"{system} all-query done", flush=True)
    new = pd.concat(rows + rows4, ignore_index=True)
    m = pd.concat([original, original4]).merge(new, on=key, suffixes=("", "_all"))

    def decision(diff: pd.Series, p: pd.Series) -> pd.Series:
        return np.where(p < 0.05, np.sign(diff), 0)

    m["decision"] = decision(m["diff"], m["p_holm"])
    m["decision_all"] = decision(m["diff_all"], m["p_holm_all"])
    m["sign_same"] = np.sign(m["diff"]) == np.sign(m["diff_all"])
    return m[key + ["diff", "p_holm", "diff_all", "p_holm_all", "decision", "decision_all", "sign_same"]]


def rq4_metrics() -> pd.DataFrame:
    pairs = [("stack", "profile_linear"), ("ft_within", "qwen3.8-27b"), ("ft_within", "tabpfn_history"),
             ("ft_loso", "qwen3.5-2b")]
    rows = []
    for system in DATASETS:
        d = rq4_frame(system)
        methods = sorted({m for p in pairs for m in p} & set(d.columns))
        mape, _ = per_input(d, methods)
        loge = log_error(d, methods)
        for (target, k), g in mape.groupby(["target", "k"]):
            lg = loge.loc[(target, k)]
            for a, b in pairs:
                rows.append({"system": system, "target": target, "k": k, "method": a, "reference": b,
                             "mean": (g[a] - g[b]).mean(), "median": g[a].median() - g[b].median(),
                             "logerr": (lg[a] - lg[b]).mean()})
    out = pd.DataFrame(rows)
    out["agree"] = (np.sign(out["mean"]) == np.sign(out["median"])) & (np.sign(out["mean"]) == np.sign(out["logerr"]))
    return out


def nonpositive() -> pd.DataFrame:
    rows = []
    for system in DATASETS:
        d, runs = merged(system, keep_missing=True)
        for r in runs:
            rows.append({"system": system, "run": r, "answers": int(d[r].notna().sum()),
                         "nonpositive": int((d[r] <= 0).sum())})
    return pd.DataFrame(rows)


def study_wide() -> pd.DataFrame:
    c = pd.read_csv(OUT / "contrasts.csv")
    c = c[(c["model"] == "qwen3.8-27b") & (c["method"] == "qwen3.8-27b")
          & c["reference"].isin(["mean", "nearest", "ridge", "rf", "deepperf", "tabpfn"])].copy()
    c["p_holm_study"] = holm(c["p"].to_numpy())
    c["p_holm_study_conservative"] = holm(np.maximum(c["p"].to_numpy(), 2 / 10_000))
    cells = c.groupby(["system", "target", "k"]).apply(
        lambda g: bool(((g["diff"] < 0) & (g["p_holm_study_conservative"] < 0.05)).all()), include_groups=False)
    print(f"{len(c)} comparisons; better than every baseline under study-wide Holm in {int(cells.sum())} cells: "
          f"{list(cells[cells].index)}")
    return c[["system", "target", "k", "reference", "diff", "p", "p_holm", "p_holm_study", "p_holm_study_conservative"]]


def main() -> None:
    steps = {"full_coverage": full_coverage, "summaries": summaries, "nameless": nameless_vs_tabpfn,
             "spearman": spearman_paired, "loio": leave_one_input_out, "all_query": all_query,
             "rq4_metrics": rq4_metrics, "nonpositive": nonpositive, "study_wide": study_wide}
    chosen = [a for a in sys.argv[1:] if a in steps] or list(steps)
    for name in chosen:
        f = steps[name]
        f().round(4).to_csv(OUT / f"sensitivity_{name}.csv", index=False)
        print(f"{name} written", flush=True)


if __name__ == "__main__":
    main()
