"""Compare LLM runs with the baselines on exactly the same (input, budget, target, configuration) rows.

Reads the LLM response caches, so it also works while a run is in progress (rows are those answered
by the named runs; a variant missing on some rows is compared only where it exists). DeepPerf is defined only for budgets of at least 20 configurations. Per input,
the error is the mean absolute percentage error (MAPE) and the ranking quality is the Spearman
correlation between predicted and measured performance. Differences are paired by input, with
percentile bootstrap intervals and Holm-adjusted two-sided p-values within each (target, budget).

    uv run python -m llmperf.compare --system x264 [--runs qwen3.8-27b qwen3.8-27b_anon] [--save]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from llmperf.data import ROOT, SYSTEMS
from llmperf.llm import parse

KEYS = ["input", "k", "target", "config"]
BASELINES = ["tabpfn", "deepperf", "rf", "ridge", "nearest", "profile_linear", "mean", "rf_history", "tabpfn_history"]


def merged(system: str, only: list[str] | None = None, keep_missing: bool = False,
           fallback: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Baselines and LLM runs on the same rows; rows without an answer of a named run are dropped unless
    ``keep_missing``, which keeps them with a missing prediction, or ``fallback``, which replaces every
    unparseable or non-positive answer of a run by the mean baseline (the geometric mean of the k
    measurements) on the configurations that the run was asked about (all-query analysis)."""
    out = ROOT / "results" / system
    base = pd.read_parquet(out / "baselines" / "predictions.parquet")
    for extra in ("tabpfn", "deepperf", "history"):
        f = out / "baselines" / f"{extra}.parquet"
        if f.exists():
            base = pd.concat([base, pd.read_parquet(f)], ignore_index=True)
    d = base.pivot_table(index=KEYS, columns="method", values="pred").reset_index()
    d = d.merge(base[KEYS + ["y"]].drop_duplicates(KEYS), on=KEYS)
    runs = []
    for f in sorted((out / "llm" / "cache").glob("*.jsonl")):
        if (only and f.stem not in only) or "_retry" in f.stem:
            continue
        llm = pd.DataFrame([json.loads(line) for line in f.read_text().splitlines()]).drop_duplicates(KEYS)
        # Unparseable answers re-asked with more tokens: take the last number of the longer answer.
        for r in sorted(f.parent.glob(f"{f.stem}_retry*.jsonl")):
            redo = pd.DataFrame([json.loads(line) for line in r.read_text().splitlines()]).drop_duplicates("key")
            redo = redo[redo.get("finish_reason", pd.Series(dtype=str)) == "stop"]  # completed answers only
            again = dict(redo.set_index("key")["response"].map(lambda t: parse(t, last=True)))
            first = llm["response"].map(parse)
            llm["response"] = [str(again[k]) if pd.isna(v) and again.get(k) is not None else t
                               for k, v, t in zip(llm["key"], first, llm["response"])]
        scale = llm["target"].map({t: tg.scale for t, tg in SYSTEMS[system].targets.items()})
        if f.stem.endswith("_rescaled"):  # predictions are on the rescaled scale of each input
            from llmperf.llm import rescale_factor
            scale = scale / llm["input"].map(rescale_factor)
        llm[f.stem] = llm["response"].map(parse) * scale
        d = d.merge(llm[KEYS + [f.stem]], on=KEYS, how="left")
        if fallback:
            asked = d[KEYS].merge(llm[KEYS].assign(asked=True), on=KEYS, how="left")["asked"].notna().to_numpy()
            bad = asked & ~(d[f.stem] > 0).to_numpy()
            d.loc[bad, f.stem] = d.loc[bad, "mean"]
        runs.append(f.stem)
    # Keep the evaluated configurations of each input (as in llm.py) answered by the main (named) runs;
    # variants may cover only some budgets.
    from llmperf.baselines import evaluation_sets
    from llmperf.data import load
    from llmperf.llm import eval_subset
    configs, _, budgets = load(system)
    held_out = evaluation_sets(budgets)
    keep = {(i, c) for i in d["input"].unique()
            for c in eval_subset(i, np.setdiff1d(configs.index.to_numpy(), held_out[i]), 50)}
    d = d[[(i, c) in keep for i, c in zip(d["input"], d["config"])]]
    main = [r for r in runs if "_" not in r] or runs
    return (d if keep_missing else d.dropna(subset=main)).reset_index(drop=True), runs


def per_input(d: pd.DataFrame, methods: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MAPE and Spearman correlation per (target, k, input) and method."""
    ape = d[methods].sub(d["y"], axis=0).abs().div(d["y"], axis=0) * 100
    keys = d[["target", "k", "input"]]
    # A method counts for an input only if it answered every evaluated configuration of that input.
    complete = ape.notna().groupby([keys["target"], keys["k"], keys["input"]]).all()
    mape = ape.assign(**{c: keys[c] for c in keys}).groupby(["target", "k", "input"]).mean().where(complete)

    def rho(g: pd.DataFrame) -> pd.Series:
        return pd.Series({m: spearmanr(g[m], g["y"]).statistic if g[m].notna().all() else np.nan for m in methods})

    spear = d.groupby(["target", "k", "input"])[methods + ["y"]].apply(rho)
    return mape, spear


def bootstrap(x: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Percentile interval of the mean and two-sided bootstrap p-value for a zero mean."""
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float(p)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def contrasts(per: pd.DataFrame, runs: list[str]) -> pd.DataFrame:
    """Paired contrasts of each named LLM run against its variants, its repetition and the baselines."""
    rows = []
    for r in [r for r in runs if "_" not in r]:
        pairs = [(f"{r}_{v}", r) for v in ("anon", "nameless", "misleading", "rescaled", "reordered", "rep1") if f"{r}_{v}" in runs]
        pairs += [(r, b) for b in BASELINES if b in per.columns]
        for (target, k), g in per.groupby(["target", "k"]):
            block = []
            for a, b in pairs:
                x = (g[a] - g[b]).dropna().to_numpy()
                if len(x) == 0:
                    continue
                lo, hi, p = bootstrap(x)
                block.append({"target": target, "k": k, "contrast": f"{a} - {b}", "diff": x.mean(), "lo": lo,
                              "hi": hi, "p": p, "n": len(x)})
            if block:
                b = pd.DataFrame(block)
                b["p_holm"] = holm(b["p"].to_numpy())
                rows.append(b)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=list(SYSTEMS))
    p.add_argument("--runs", nargs="+", default=None, help="cache names to include (default: all)")
    p.add_argument("--save", action="store_true", help="write tables to results/<system>/comparison/")
    args = p.parse_args()
    d, runs = merged(args.system, args.runs)
    methods = runs + [b for b in BASELINES if b in d.columns]
    mape, spear = per_input(d, methods)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    summary = mape.groupby(["target", "k"]).mean().round(1)
    summary["inputs"] = mape.groupby(["target", "k"]).size()
    print("MAPE (%)\n", summary)
    print("\nSpearman\n", spear.groupby(["target", "k"]).mean().round(2))
    c = contrasts(mape, runs)
    if len(c):
        print("\nPaired MAPE differences (Holm within target and budget)")
        print(c.assign(ci=c.apply(lambda r: f"[{r.lo:+.1f}, {r.hi:+.1f}]", axis=1))
              [["target", "k", "contrast", "diff", "ci", "p_holm", "n"]].round(3).to_string(index=False))
    if args.save:
        out = ROOT / "results" / args.system / "comparison"
        out.mkdir(parents=True, exist_ok=True)
        mape.reset_index().to_csv(out / "mape_per_input.csv", index=False)
        spear.reset_index().to_csv(out / "spearman_per_input.csv", index=False)
        summary.to_csv(out / "mape_summary.csv")
        spear.groupby(["target", "k"]).mean().to_csv(out / "spearman_summary.csv")
        c.to_csv(out / "contrasts.csv", index=False)


if __name__ == "__main__":
    main()
