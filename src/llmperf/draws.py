"""Sensitivity of the main results to the draw of the measured configurations.

Each dataset is evaluated again on two further draws of the measured configurations of every test input
(llmperf.data --draws), with Qwen3.8-27B, Qwen3.5-2B with and without fine-tuning and every baseline. For each
draw the comparisons of Table 2 are recomputed as in the paper (the Holm family of Qwen3.8-27B contains only the
baselines, since the prompt variants were not rerun), and the conclusions are compared with the original draw.
Results go to results/paper/draws_*.csv.

Adding contrasts to a Holm family can only raise the adjusted p-values, and never above the raw p-value times
the size of the family. A difference of Qwen3.8-27B from the best baseline is therefore decided without the prompt
variants when Holm over the baselines alone and Bonferroni over the full family of the paper agree; only the
undecided cells need the variants, which --ambiguous lists as arguments of llmperf.llm.

    uv run python -m llmperf.draws
    uv run python -m llmperf.draws --ambiguous
"""

from __future__ import annotations

import sys

import pandas as pd

from llmperf.data import DRAWS, ROOT
from llmperf.paper_tables import DATASETS, HISTORY, NEW_ONLY, OUT, evaluate, rq4

LEFT = ["nearest", "ridge", "rf", "deepperf", "tabpfn"]


def results(system: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """MAPE per cell of every method, contrasts of Qwen3.8-27B and contrasts of the historical methods."""
    mape, _, contrasts = evaluate(system, "qwen3.8-27b")
    per4, contrasts4 = rq4(system)
    summary = mape.groupby(["target", "k"]).mean()
    summary = summary.join(per4.drop(columns=["system"] + [c for c in per4 if c in summary]).groupby(["target", "k"]).mean())
    return summary, contrasts, contrasts4


def conclusions(summary: pd.DataFrame, contrasts: pd.DataFrame, contrasts4: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, k), row in summary.iterrows():
        base = row[[c for c in LEFT if c in row and pd.notna(row[c])]].astype(float).idxmin()
        c = contrasts[(contrasts["target"] == target) & (contrasts["k"] == k) & (contrasts["method"] == "qwen3.8-27b")
                      & (contrasts["reference"] == base)].iloc[0]
        mark = "" if c["p_holm"] >= 0.05 else ("better" if c["diff"] < 0 else "worse")
        hist = [h for h in HISTORY if h in row and pd.notna(row[h])]
        rows.append({"target": target, "k": k, "best_baseline": base, "llm_vs_best": mark, "llm_minus_best": c["diff"],
                     "best_new_only": row[[m for m in NEW_ONLY if m in row and pd.notna(row[m])]].astype(float).idxmin(),
                     "best_history": row[hist].astype(float).idxmin()})
    out = pd.DataFrame(rows)
    for method, ref in (("stack", "profile_linear"), ("ft_within", "qwen3.8-27b"), ("ft_within", "qwen3.5-2b"),
                        ("ft_within", "tabpfn_history"), ("ft_loso", "qwen3.5-2b")):
        g = contrasts4[(contrasts4["method"] == method) & (contrasts4["reference"] == ref)].set_index(["target", "k"])
        sig = g["p_holm"] < 0.05
        out[f"{method}_vs_{ref}"] = [("" if not sig.get((t, k), False) else ("better" if g.loc[(t, k), "diff"] < 0
                                     else "worse")) for t, k in zip(out["target"], out["k"])]
    return out


ARGS = {"anon": "--variant anon", "nameless": "--variant nameless", "misleading": "--variant misleading",
        "rescaled": "--variant rescaled", "reordered": "--variant reordered", "rep1": "--variant named --repeat 1"}


def ambiguous() -> list[str]:
    """llmperf.llm arguments of the prompt variants needed by the cells that the bounds leave undecided."""
    original = pd.read_csv(OUT / "contrasts.csv")
    original = original[original["model"] == "qwen3.8-27b"]
    lines = []
    for system in DATASETS:
        for d in DRAWS:
            name = f"{system}_draw{d}"
            if not (ROOT / "results" / name / "llm" / "cache" / "qwen3.8-27b.jsonl").exists():
                continue
            summary, contrasts, _ = results(name)
            for (target, k), row in summary.iterrows():
                base = row[[c for c in LEFT if c in row and pd.notna(row[c])]].astype(float).idxmin()
                c = contrasts[(contrasts["target"] == target) & (contrasts["k"] == k)
                              & (contrasts["method"] == "qwen3.8-27b") & (contrasts["reference"] == base)].iloc[0]
                family = original[(original["system"] == system) & (original["target"] == target) & (original["k"] == k)]
                if (c["p_holm"] < 0.05) == (c["p"] * len(family) < 0.05):
                    continue
                variants = [m.removeprefix("qwen3.8-27b_") for m in family["method"] if m != "qwen3.8-27b"]
                lines += [f"--system {name} --targets {target} --budgets {k} {ARGS[v]}" for v in variants]
    return lines


def main() -> None:
    if "--ambiguous" in sys.argv:
        print("\n".join(ambiguous()))
        return
    cells, mapes = [], []
    for system in DATASETS:
        for d in (0, *DRAWS):
            name = system if d == 0 else f"{system}_draw{d}"
            summary, contrasts, contrasts4 = results(name)
            cells.append(conclusions(summary, contrasts, contrasts4).assign(system=system, draw=d))
            mapes.append(summary.reset_index().assign(system=system, draw=d))
            print(f"{name} done", flush=True)
    cells, mapes = pd.concat(cells, ignore_index=True), pd.concat(mapes, ignore_index=True)
    cells.to_csv(OUT / "draws_conclusions.csv", index=False)
    mapes.round(3).to_csv(OUT / "draws_mape.csv", index=False)
    wide = cells.pivot_table(index=["system", "target", "k"], columns="draw",
                             values=["llm_vs_best", "best_history"], aggfunc="first")
    print(wide.to_string())
    methods = [m for m in NEW_ONLY + HISTORY if m in mapes]
    m = mapes.set_index(["system", "target", "k", "draw"])[methods].unstack("draw")
    change = pd.concat({d: (m.xs(d, axis=1, level="draw") - m.xs(0, axis=1, level="draw")).abs() for d in DRAWS})
    print("largest change of MAPE per method:\n" + change.max().round(1).to_string())


if __name__ == "__main__":
    main()
