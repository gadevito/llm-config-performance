"""LLM as an in-context performance predictor (one request per configuration to predict).

The prompt lists the k measured configurations of a new input with their performance and asks for
the performance of one more configuration. Variants test where the accuracy comes from:
--variant anon replaces option names and values by neutral codes (o1, o2, ... and A, B, ...), removing any
knowledge the model may have of the system; --variant misleading permutes the option names (each option gets
the name of another one), so that knowledge of the system becomes wrong; --variant rescaled multiplies all
measurements of an input by a random factor, so that memorised values of the public dataset no longer fit;
--variant reordered shows the same examples in another random order, to measure sensitivity to the prompt;
--variant nameless hides the names of the system and of the options but keeps the original values, which
separates knowledge of the options from the structure of their values. --calib N runs the same prompts on N
training inputs, whose predictions are used only to fit the stacking weight, never to evaluate.
Responses are cached in a JSONL file, so interrupted runs resume.

    uv run python -m llmperf.llm --system x264 --model Qwen/Qwen3.8-27B --base-url http://spark-host:8000/v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from llmperf.baselines import evaluation_sets
from llmperf.data import ROOT, SYSTEMS, System, base_of, load

SHORT = {"x264": "x264", "imagemagick": "ImageMagick", "lingeling": "Lingeling", "gcc": "GCC", "x264_icpe": "x264"}
SUBJECT = {"x264": "x264 encoding one input video", "imagemagick": "ImageMagick processing one input image",
           "lingeling": "Lingeling solving one input formula", "gcc": "GCC compiling one input C program",
           "x264_icpe": "x264 encoding one input video"}


VARIANTS = ("named", "anon", "nameless", "misleading", "rescaled", "reordered")


def derangement(n: int, seed: int = 0) -> np.ndarray:
    """A permutation of range(n) with no fixed point."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def rescale_factor(name: str) -> float:
    """Per-input factor, log-uniform in [0.2, 5], fixed by the input name."""
    seed = int(hashlib.sha256(f"rescale:{name}".encode()).hexdigest()[:8], 16)
    return float(np.exp(np.random.default_rng(seed).uniform(np.log(0.2), np.log(5))))


def eval_subset(name: str, unseen: np.ndarray, n: int | None) -> np.ndarray:
    """Fixed random subset of the held-out configurations of an input (the same for every run)."""
    if not n or len(unseen) <= n:
        return unseen
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    return np.sort(np.random.default_rng(seed).choice(unseen, n, replace=False))


def encode(configs: pd.DataFrame, options: tuple[str, ...], anonymise: bool, misleading: bool = False,
           nameless: bool = False) -> pd.Series:
    """One text line per configuration, e.g. 'cabac=1 ref=2 ... aq-mode=0'."""
    if nameless:  # option names hidden, values as they are
        return configs.apply(lambda r: " ".join(f"o{j + 1}={r[o]}" for j, o in enumerate(options)), axis=1)
    if misleading:  # values stay with their option, but each option is shown under another option's name
        shown = [options[i] for i in derangement(len(options))]
        return configs.apply(lambda r: " ".join(f"{n}={r[o]}" for n, o in zip(shown, options)), axis=1)
    if not anonymise:
        return configs.apply(lambda r: " ".join(f"{o}={r[o]}" for o in options), axis=1)
    codes = {o: {v: chr(65 + i) for i, v in enumerate(sorted(configs[o].unique()))} for o in options}
    return configs.apply(lambda r: " ".join(f"o{j + 1}={codes[o][r[o]]}" for j, o in enumerate(options)), axis=1)


def messages(system: System, lines: pd.Series, seen: np.ndarray, y_seen: np.ndarray, query: int, target: str,
             anonymise: bool) -> list[dict[str, str]]:
    t = system.targets[target]
    fmt = lambda v: f"{v / t.scale:.{t.digits}f}"
    if anonymise:
        prompt = "You predict the performance of software configurations from measurements."
        subject = "a configurable program on one input"
    else:
        prompt = (f"You are an expert in {system.program}. You predict the performance of {SHORT[base_of(system.name)]} "
                  "configurations from measurements.")
        subject = SUBJECT[base_of(system.name)]
    examples = "\n".join(f"{lines[c]} -> {fmt(y)}" for c, y in zip(seen, y_seen))
    user = (f"Measured {t.description} ({t.unit}) of {subject}, one configuration per line:\n{examples}\n\n"
            f"Predict the {t.description} ({t.unit}) of this configuration on the same input:\n{lines[query]}\n"
            "Reply with only the number.")
    return [{"role": "system", "content": prompt}, {"role": "user", "content": user}]


def calibration_budgets(system: System, measures: pd.DataFrame, configs: pd.DataFrame, n: int) -> pd.DataFrame:
    """Nested budgets for n training inputs drawn at random, built as those of the test inputs."""
    train = sorted(measures.loc[measures["role"] == "train", "input"].unique())
    rng = np.random.default_rng(1)
    rows = []
    for name in sorted(rng.choice(train, min(n, len(train)), replace=False)):
        seed = int(hashlib.sha256(f"calib:{name}".encode()).hexdigest()[:8], 16)
        order = np.random.default_rng(seed).permutation(configs.index.to_numpy())
        rows += [pd.DataFrame({"input": name, "k": k, "config": order[:k]}) for k in system.budgets]
    return pd.concat(rows, ignore_index=True)


def parse(text: str, last: bool = False) -> float | None:
    """First number of a short answer, or the last number of a long one (retries with more tokens)."""
    found = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(found[-1] if last else found[0]) if found else None


class Cache:
    def __init__(self, path: Path):
        self.path, self.lock, self.data = path, threading.Lock(), {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in path.read_text().splitlines():
                e = json.loads(line)
                self.data[e["key"]] = e

    def add(self, entry: dict) -> None:
        with self.lock:
            self.data[entry["key"]] = entry
            with self.path.open("a") as f:
                f.write(json.dumps(entry) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=list(SYSTEMS))
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--inputs", type=int, default=30, help="first N test inputs (sorted by name)")
    p.add_argument("--targets", nargs="+", default=None)
    p.add_argument("--variant", choices=VARIANTS, default="named")
    p.add_argument("--anonymise", action="store_true", help="same as --variant anon")
    p.add_argument("--eval-configs", type=int, default=50,
                   help="evaluate a fixed random subset of the held-out configurations of each input")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--budgets", nargs="+", type=int, default=None, help="subset of the system's budgets")
    p.add_argument("--max-tokens", type=int, default=16, help="raise for models that always reason (gpt-oss)")
    p.add_argument("--retry-max-tokens", type=int, default=None,
                   help="re-ask unparseable answers with this token limit and take the last number")
    p.add_argument("--repeat", type=int, default=0,
                   help="repetition index: same prompts in a separate cache, to measure run-to-run variability")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None, help="gpt-oss only")
    p.add_argument("--calib", type=int, default=0,
                   help="run on this many training inputs instead of the test inputs (stacking weights only)")
    args = p.parse_args()

    system = SYSTEMS[args.system]
    configs, measures, budgets = load(system.name)
    if args.anonymise:
        args.variant = "anon"
    anonymise = args.variant in ("anon", "nameless")
    lines = encode(configs, system.options, args.variant == "anon", misleading=args.variant == "misleading",
                   nameless=args.variant == "nameless")
    if args.calib:
        budgets = calibration_budgets(system, measures, configs, args.calib)
        test = measures[measures["role"] == "train"].set_index(["input", "config"])
    else:
        test = measures[measures["role"] == "test"].set_index(["input", "config"])
    names = sorted(budgets["input"].unique())[: (args.calib or args.inputs)]
    held_out = evaluation_sets(budgets)
    targets = args.targets or list(system.targets)

    out = ROOT / "results" / system.name / "llm"
    run = args.model.split('/')[-1].lower() + ("" if args.variant == "named" else f"_{args.variant}") \
        + (f"_rep{args.repeat}" if args.repeat else "") + ("_calib" if args.calib else "")
    cache = Cache(out / "cache" / f"{run}.jsonl")
    jobs = []
    for target in targets:
        scale = system.targets[target].scale
        for name in names:
            unseen = np.setdiff1d(configs.index.to_numpy(), held_out[name])
            unseen = eval_subset(name, unseen, args.eval_configs)  # same subset for every target and budget
            for k in args.budgets or system.budgets:
                seen = budgets[(budgets["input"] == name) & (budgets["k"] == k)]["config"].to_numpy()
                if args.variant == "reordered":  # same examples, another order fixed per input and budget
                    seed = int(hashlib.sha256(f"order:{name}:{k}".encode()).hexdigest()[:8], 16)
                    seen = np.random.default_rng(seed).permutation(seen)
                factor = rescale_factor(name) if args.variant == "rescaled" else 1.0
                y_seen = test.loc[name].loc[seen, target].to_numpy() * factor
                for q in unseen:
                    msgs = messages(system, lines, seen, y_seen, q, target, anonymise)
                    key = hashlib.sha256(json.dumps(msgs).encode()).hexdigest()[:20]
                    jobs.append({"key": key, "input": name, "k": int(k), "target": target, "config": int(q),
                                 "scale": scale / factor, "messages": msgs})
    todo = [j for j in jobs if j["key"] not in cache.data]
    print(f"{system.name}/{run}: {len(jobs):,} requests, {len(todo):,} to run", flush=True)

    body = {"model": args.model, "temperature": 0.0, "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    if args.reasoning_effort:  # gpt-oss cannot switch reasoning off; use its lowest effort
        body["reasoning_effort"] = args.reasoning_effort
    with httpx.Client(base_url=args.base_url, timeout=httpx.Timeout(300, read=1800 if args.max_tokens > 64 or args.retry_max_tokens else 120)) as client:  # long answers queue up; short ones that hang are retried
        def call(job: dict, store: Cache = cache, request: dict = body) -> None:
            for attempt in range(5):  # dropped connections are retried; the answer does not change (greedy)
                try:
                    r = client.post("/chat/completions", json={**request, "messages": job["messages"]})
                    break
                except httpx.TransportError:
                    if attempt == 4:
                        raise
                    time.sleep(10 * (attempt + 1))
            r.raise_for_status()
            choice = r.json()["choices"][0]
            store.add({k: v for k, v in job.items() if k not in ("messages", "scale")}
                      | {"response": choice["message"]["content"] or "", "finish_reason": choice.get("finish_reason")})

        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(call, j) for j in todo]
            for i, f in enumerate(as_completed(futures), 1):
                f.result()
                if i % 2000 == 0:
                    print(f"  {i:,}/{len(todo):,}", flush=True)

        retry = None
        if args.retry_max_tokens:
            retry = Cache(out / "cache" / f"{run}_retry{args.retry_max_tokens}.jsonl")
            redo = [j for j in jobs if parse(cache.data[j["key"]]["response"]) is None and j["key"] not in retry.data]
            print(f"retrying {len(redo):,} unparseable answers with max_tokens={args.retry_max_tokens}", flush=True)
            with ThreadPoolExecutor(args.workers) as pool:
                list(pool.map(lambda j: call(j, retry, {**body, "max_tokens": args.retry_max_tokens}), redo))

    rows = []
    for j in jobs:
        value = parse(cache.data[j["key"]]["response"])
        if value is None and retry is not None and retry.data.get(j["key"], {}).get("finish_reason") == "stop":
            value = parse(retry.data[j["key"]]["response"], last=True)  # only answers that were completed
        rows.append({**{k: j[k] for k in ("input", "k", "target", "config")},
                     "response": cache.data[j["key"]]["response"],
                     "pred": None if value is None else value * j["scale"],
                     "y": test.loc[(j["input"], j["config"]), j["target"]]})
    pred = pd.DataFrame(rows)
    pred.to_parquet(out / f"{run}_predictions.parquet")
    pred["ape"] = (pred["pred"] - pred["y"]).abs() / pred["y"] * 100
    print(f"unparseable: {pred['pred'].isna().mean():.2%}")
    print(pred.groupby(["target", "k", "input"])["ape"].mean().groupby(["target", "k"]).mean().round(1).unstack("k"))


if __name__ == "__main__":
    main()
