"""Cost of a prediction: LLM requests on the vLLM server and baseline fits on the laptop.

LLM: for each system and budget, a fixed sample of prompts is sent one at a time (latency of a single
prediction, with prompt and output token counts) and then all at once with the given concurrency
(throughput). Run it when the server is otherwise idle. Baselines: wall-clock time to fit on the k
measurements of an input and predict its evaluated configurations, on the machine running this script.

    uv run python -m llmperf.cost llm --model Qwen/Qwen3.8-27B --base-url http://spark-host:8000/v1
    uv run python -m llmperf.cost baselines
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from llmperf.baselines import evaluation_sets
from llmperf.data import ROOT, SYSTEMS, load
from llmperf.llm import encode, messages

OUT = ROOT / "results" / "cost"


def sample_jobs(name: str, n: int) -> list[tuple[int, list[dict[str, str]]]]:
    """n prompts per budget (first target, first test inputs), as in the main runs with real names."""
    system = SYSTEMS[name]
    configs, measures, budgets = load(name)
    lines = encode(configs, system.options, False)
    test = measures[measures["role"] == "test"].set_index(["input", "config"])
    held_out = evaluation_sets(budgets)
    target = next(iter(system.targets))
    jobs = []
    for k in system.budgets:
        for inp in sorted(budgets["input"].unique())[:n]:
            seen = budgets[(budgets["input"] == inp) & (budgets["k"] == k)]["config"].to_numpy()
            query = np.setdiff1d(configs.index.to_numpy(), held_out[inp])[0]
            y_seen = test.loc[inp].loc[seen, target].to_numpy()
            jobs.append((k, messages(system, lines, seen, y_seen, query, target, False)))
    return jobs


def llm(args: argparse.Namespace) -> None:
    body = {"model": args.model, "temperature": 0.0, "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    rows = []
    with httpx.Client(base_url=args.base_url, timeout=600) as client:
        def call(msgs: list[dict[str, str]]) -> tuple[float, dict]:
            start = time.perf_counter()
            r = client.post("/chat/completions", json={**body, "messages": msgs})
            r.raise_for_status()
            return time.perf_counter() - start, r.json()["usage"]

        for name in args.systems:
            jobs = sample_jobs(name, args.n)
            call(jobs[0][1])  # warm-up
            for k, msgs in jobs:  # one request at a time
                latency, usage = call(msgs)
                rows.append({"system": name, "k": k, "mode": "sequential", "latency_s": latency,
                             "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]})
            for k in sorted({k for k, _ in jobs}):  # throughput with the concurrency of the main runs
                batch = [m for kk, m in jobs if kk == k] * args.repeat
                start = time.perf_counter()
                with ThreadPoolExecutor(args.workers) as pool:
                    list(pool.map(call, batch))
                rows.append({"system": name, "k": k, "mode": "concurrent", "requests": len(batch),
                             "throughput_per_s": len(batch) / (time.perf_counter() - start)})
            print(f"{name} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1].lower()
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"llm_{tag}.csv", index=False)
    print(table.groupby(["system", "k", "mode"]).mean(numeric_only=True).round(3))


def baselines(args: argparse.Namespace) -> None:
    rows = []
    for name in args.systems:
        configs, measures, budgets = load(name)
        X = pd.get_dummies(configs, dtype=float)
        test = measures[measures["role"] == "test"].set_index(["input", "config"])
        held_out = evaluation_sets(budgets)
        target = next(iter(SYSTEMS[name].targets))
        for k in SYSTEMS[name].budgets:
            for inp in sorted(budgets["input"].unique())[: args.n]:
                seen = budgets[(budgets["input"] == inp) & (budgets["k"] == k)]["config"].to_numpy()
                unseen = np.setdiff1d(configs.index.to_numpy(), held_out[inp])[:50]
                y = np.log(test.loc[inp].loc[seen, target].to_numpy())
                for method, make in [("ridge", lambda: Ridge(alpha=1.0)),
                                     ("rf", lambda: RandomForestRegressor(n_estimators=200, random_state=0,
                                                                          n_jobs=1))]:
                    start = time.perf_counter()
                    make().fit(X.loc[seen], y).predict(X.loc[unseen])
                    rows.append({"system": name, "k": k, "method": method, "seconds": time.perf_counter() - start})
        print(f"{name} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "baselines.csv", index=False)
    print(table.groupby(["system", "k", "method"])["seconds"].mean().round(4).unstack("method"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    a = sub.add_parser("llm")
    a.add_argument("--model", required=True)
    a.add_argument("--base-url", required=True)
    a.add_argument("--max-tokens", type=int, default=16)
    a.add_argument("--reasoning-effort", default=None)
    a.add_argument("--workers", type=int, default=48)
    a.add_argument("--repeat", type=int, default=10, help="copies of the sample sent concurrently")
    b = sub.add_parser("baselines")
    for q in (a, b):
        q.add_argument("--systems", nargs="+", default=list(SYSTEMS))
        q.add_argument("--n", type=int, default=10, help="test inputs per budget")
    args = p.parse_args()
    llm(args) if args.what == "llm" else baselines(args)


if __name__ == "__main__":
    main()
