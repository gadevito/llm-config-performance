"""DeepPerf baseline (Ha and Zhang, ICSE 2019), reimplemented in PyTorch.

A feedforward network on one-hot options, with L1 regularisation on the first layer and ReLU hidden
layers, trained with Adam on log performance. As in the original, depth and the L1 weight are chosen
by cross-validation on the measured sample. Only budgets of at least 20 configurations are used, since
a network cannot be tuned on 5 measurements. Only the test inputs evaluated with the LLMs are run.

    uv run python -m llmperf.deepperf --systems x264 gcc lingeling imagemagick
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch import nn

from llmperf.baselines import evaluation_sets
from llmperf.data import ROOT, SYSTEMS, load

LAYERS = (2, 3, 4)
L1 = (1e-3, 1e-2, 1e-1)
HIDDEN, EPOCHS, LR, FOLDS = 128, 1000, 1e-3, 3


def train(X: np.ndarray, y: np.ndarray, layers: int, l1: float, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    blocks, width = [], X.shape[1]
    for _ in range(layers):
        blocks += [nn.Linear(width, HIDDEN), nn.ReLU()]
        width = HIDDEN
    net = nn.Sequential(*blocks, nn.Linear(width, 1))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)[:, None]
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = ((net(Xt) - yt) ** 2).mean() + l1 * net[0].weight.abs().sum()
        loss.backward()
        opt.step()
    return net


def predict(net: nn.Module, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(X, dtype=torch.float32))[:, 0].numpy()


def fit_predict(X_seen: np.ndarray, y_seen: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    mu, sd = y_seen.mean(), y_seen.std() + 1e-9
    z = (y_seen - mu) / sd
    folds = np.arange(len(z)) % FOLDS
    best, best_err = None, np.inf
    for layers, l1 in itertools.product(LAYERS, L1):
        err = 0.0
        for f in range(FOLDS):
            net = train(X_seen[folds != f], z[folds != f], layers, l1)
            err += ((predict(net, X_seen[folds == f]) - z[folds == f]) ** 2).sum()
        if err < best_err:
            best, best_err = (layers, l1), err
    return predict(train(X_seen, z, *best), X_new) * sd + mu


def run(X: pd.DataFrame, test: pd.DataFrame, inp: str, k: int, target: str, seen: np.ndarray,
        unseen: np.ndarray) -> pd.DataFrame:
    torch.set_num_threads(1)
    y_seen = np.log(test.loc[inp].loc[seen, target].to_numpy())
    pred = fit_predict(X.loc[seen].to_numpy(), y_seen, X.loc[unseen].to_numpy())
    return pd.DataFrame({"input": inp, "k": k, "target": target, "method": "deepperf", "config": unseen,
                         "y": test.loc[inp].loc[unseen, target].to_numpy(), "pred": np.exp(pred)})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    p.add_argument("--inputs", type=int, default=30)
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    for name in args.systems:
        configs, measures, budgets = load(name)
        X = pd.get_dummies(configs, dtype=float)
        test = measures[measures["role"] == "test"].set_index(["input", "config"])
        held_out = evaluation_sets(budgets)
        names = sorted(budgets["input"].unique())[: args.inputs]
        tasks = []
        for target in SYSTEMS[name].targets:
            for inp in names:
                unseen = np.setdiff1d(configs.index.to_numpy(), held_out[inp])
                for k in [k for k in SYSTEMS[name].budgets if k >= 20]:
                    seen = budgets[(budgets["input"] == inp) & (budgets["k"] == k)]["config"].to_numpy()
                    tasks.append((inp, k, target, seen, unseen))

        rows = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run)(X, test, *t) for t in tasks)
        print(f"{name}: {len(tasks)} fits done", flush=True)
        out = ROOT / "results" / name / "baselines"
        pd.concat(rows, ignore_index=True).to_parquet(out / "deepperf.parquet")


if __name__ == "__main__":
    main()
