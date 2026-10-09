"""Supervised fine-tuning data for the within-system LoRA experiment.

Examples come only from the training inputs of a system (the inputs that the transfer baseline uses as
history), so no test input is seen in fine-tuning. Each example is a prompt of the main runs (real option
names): a random training input, target and budget k, k random measured configurations and one other
configuration to predict; the completion is its true value, written as the examples in the prompt.
A tenth of the training inputs (at least one) is kept apart for the validation examples.

    uv run python -m llmperf.finetune_data --n-train 1000 --n-val 100
    uv run python -m llmperf.finetune_data --leave-one-out   # after the per-system files exist

--leave-one-out builds, for each dataset, a training set from the datasets of the other systems only, with the
same total number of examples drawn equally from them. The two x264 datasets belong to the same system, so
for either of them the training set excludes both and is drawn from the other three systems.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from llmperf.data import ROOT, SYSTEMS, load
from llmperf.llm import encode, messages

OUT = ROOT / "data" / "finetune"


def examples(name: str, inputs: list[str], n: int, seed: int) -> list[dict]:
    system = SYSTEMS[name]
    configs, measures, _ = load(name)
    lines = encode(configs, system.options, False)
    table = measures[measures["input"].isin(inputs)].set_index(["input", "config"])
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n:
        inp = inputs[rng.integers(len(inputs))]
        target = list(system.targets)[rng.integers(len(system.targets))]
        k = system.budgets[rng.integers(len(system.budgets))]
        values = table.loc[inp, target].dropna()
        if len(values) <= k:
            continue
        chosen = rng.choice(values.index.to_numpy(), k + 1, replace=False)
        seen, query = chosen[:k], chosen[k]
        msgs = messages(system, lines, seen, values.loc[seen].to_numpy(), query, target, False)
        t = system.targets[target]
        answer = f"{values.loc[query] / t.scale:.{t.digits}f}"
        rows.append({"input": inp, "target": target, "k": int(k), "config": int(query),
                     "prompt": msgs, "completion": [{"role": "assistant", "content": answer}]})
    return rows


SYSTEM_OF = {"x264_icpe": "x264"}  # datasets that measure the same system


def leave_one_out(systems: list[str], seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows = {s: {split: (OUT / s / f"{split}.jsonl").read_text().splitlines() for split in ("train", "val")}
            for s in systems}
    for held_out in systems:
        others = [s for s in systems if SYSTEM_OF.get(s, s) != SYSTEM_OF.get(held_out, held_out)]
        out = OUT / f"loso_{held_out}"
        out.mkdir(parents=True, exist_ok=True)
        counts = {}
        for split in ("train", "val"):
            n = counts[split] = len(rows[held_out][split]) // len(others)  # same total as within-system
            lines = [line for s in others for line in rng.choice(rows[s][split], n, replace=False)]
            out.joinpath(f"{split}.jsonl").write_text("\n".join(rng.permutation(lines)) + "\n")
        print(f"loso_{held_out}: {len(others)} datasets of other systems x {counts['train']} training "
              f"and {counts['val']} validation examples", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-val", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--leave-one-out", action="store_true")
    args = p.parse_args()
    if args.leave_one_out:
        leave_one_out(args.systems, args.seed)
        return
    for name in args.systems:
        _, measures, _ = load(name)
        train_inputs = sorted(measures.loc[measures["role"] == "train", "input"].unique())
        rng = np.random.default_rng(args.seed)
        val_inputs = sorted(rng.choice(train_inputs, max(1, len(train_inputs) // 10), replace=False))
        fit_inputs = [i for i in train_inputs if i not in val_inputs]
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        for split, inputs, n in (("train", fit_inputs, args.n_train), ("val", val_inputs, args.n_val)):
            rows = examples(name, inputs, n, args.seed + (split == "val"))
            with (out / f"{split}.jsonl").open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(fit_inputs)} training inputs, {len(val_inputs)} validation inputs", flush=True)


if __name__ == "__main__":
    main()
