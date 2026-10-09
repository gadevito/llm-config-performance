"""TabPFN baseline (Hollmann et al., Nature 2025): a transformer pretrained for in-context prediction on
small tabular data. Like the LLM, it learns from the k measured configurations without training, but it
has no knowledge of the system. Fitted on log performance with one-hot options.

The licence key is read from tabpfn.txt in the project root (git-ignored) and never printed.

    uv run python -m llmperf.tabpfn_baseline --systems x264 gcc lingeling imagemagick
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from llmperf.baselines import evaluation_sets
from llmperf.data import ROOT, SYSTEMS, load


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    p.add_argument("--inputs", type=int, default=30)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    key = ROOT / "tabpfn.txt"
    if "TABPFN_TOKEN" not in os.environ and key.exists():
        os.environ["TABPFN_TOKEN"] = key.read_text().strip()
    from tabpfn import TabPFNRegressor

    for name in args.systems:
        configs, measures, budgets = load(name)
        X = pd.get_dummies(configs, dtype=float)
        test = measures[measures["role"] == "test"].set_index(["input", "config"])
        held_out = evaluation_sets(budgets)
        rows = []
        for target in SYSTEMS[name].targets:
            for inp in sorted(budgets["input"].unique())[: args.inputs]:
                unseen = np.setdiff1d(configs.index.to_numpy(), held_out[inp])
                for k in SYSTEMS[name].budgets:
                    seen = budgets[(budgets["input"] == inp) & (budgets["k"] == k)]["config"].to_numpy()
                    y_seen = np.log(test.loc[inp].loc[seen, target].to_numpy())
                    model = TabPFNRegressor(device=args.device, random_state=0)
                    pred = model.fit(X.loc[seen].to_numpy(), y_seen).predict(X.loc[unseen].to_numpy())
                    rows.append(pd.DataFrame({"input": inp, "k": k, "target": target, "method": "tabpfn",
                                              "config": unseen, "y": test.loc[inp].loc[unseen, target].to_numpy(),
                                              "pred": np.exp(pred)}))
            print(f"{name} {target} done", flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(ROOT / "results" / name / "baselines" / "tabpfn.parquet")


if __name__ == "__main__":
    main()
