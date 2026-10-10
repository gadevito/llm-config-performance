"""Measurements of Lesoil et al. (JSS 2023): the same configurations measured on many inputs per system.

The task: for an input never seen before, k configurations are measured and the performance of the
other configurations must be predicted. Inputs on which a target is not strictly positive are dropped
(percentage errors are undefined there).

    uv run python -m llmperf.data
    uv run python -m llmperf.data --draws   # further draws of the measured configurations
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "input_sensitivity" / "data"
RAW_ICPE = ROOT / "data" / "raw" / "ICPE2020"
PROCESSED = ROOT / "data" / "processed"
SEED = 0


@dataclass(frozen=True)
class Target:
    column: str  # column in the raw files
    description: str  # used in the prompt
    unit: str
    scale: float = 1.0  # prompt value = raw value / scale
    digits: int = 2


@dataclass(frozen=True)
class System:
    name: str
    program: str  # used in the prompt
    input_kind: str
    options: tuple[str, ...]
    targets: dict[str, Target]
    budgets: tuple[int, ...] = (5, 20, 50)
    n_test: int = 60


SYSTEMS = {
    "x264": System(
        "x264", "the x264 video encoder", "input video",
        ("cabac", "ref", "deblock", "analyse", "me", "subme", "mixed_ref", "me_range", "trellis", "8x8dct",
         "fast_pskip", "chroma_qp_offset", "bframes", "b_pyramid", "b_adapt", "direct", "weightb", "open_gop",
         "weightp", "scenecut", "rc_lookahead", "mbtree", "qpmax", "aq-mode"),
        {"time": Target("etime", "encoding time", "s"), "size": Target("size", "output size", "KB", 1000, 0)}),
    "imagemagick": System(
        "imagemagick", "ImageMagick", "input image",
        ("memory_r", "posterize_r", "gaussian-blur", "thread", "quality"),
        {"time": Target("time", "processing time", "s", 1, 3), "size": Target("size", "output size", "KB", 1000, 1)}),
    "lingeling": System(
        "lingeling", "the Lingeling SAT solver", "input formula",
        ("--boost", "--carduse", "--decompose", "--gluescale", "--lkhd", "--memlim", "--minimize", "--prbsimple",
         "--sweepirr", "--sweepred"),
        {"conflicts": Target("conflicts", "number of conflicts", "conflicts", 1, 0)}),
    "gcc": System(
        "gcc", "the GCC compiler", "input C program",
        ("optim", "-floop-interchange", "-fprefetch-loop-arrays", "-ffloat-store", "-fno-asm"),
        {"ctime": Target("ctime", "compilation time", "s", 1, 3),
         "exec": Target("exec", "execution time of the compiled program", "s", 1, 3)},
        n_test=13),
    # Independent replication on x264: Pereira et al. (ICPE 2020) measured every configuration of 9 options
    # on 17 videos, on another machine and with another encoding of the options.
    "x264_icpe": System(
        "x264_icpe", "the x264 video encoder", "input video",
        ("no_8x8dct", "no_cabac", "no_deblock", "no_fast_pskip", "no_mbtree", "no_mixed_refs", "no_weightb",
         "rc_lookahead", "ref"),
        {"time": Target("Distance-Based_Data_Time", "encoding time", "s", 1, 3),
         "size": Target("Distance-Based_Data_Size", "output size", "KB", 1000, 1)},
        n_test=8),
}
MAIN = list(SYSTEMS)
# Further independent draws of the measured configurations of each test input (sensitivity to the support
# sample): same systems, splits and measurements, new nested budgets, results under results/<system>_draw<d>.
DRAWS = (1, 2)
SYSTEMS.update({f"{n}_draw{d}": replace(SYSTEMS[n], name=f"{n}_draw{d}") for n in MAIN for d in DRAWS})


def base_of(name: str) -> str:
    """Dataset of a system name, without the draw suffix."""
    return name.split("_draw")[0]


def load_icpe(system: System) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ICPE 2020 x264 data: SPL Conqueror XML files, one per input, listing the selected features."""
    import xml.etree.ElementTree as ET

    tables = {}
    for t, tg in system.targets.items():
        base = RAW_ICPE / tg.column / "SupplementaryWebsite" / "MeasuredPerformanceValues"
        for d in sorted(base.glob("x264_*")):
            rows = ET.parse(d / "measurements.xml").getroot()
            for r in rows:
                cells = {c.get("columname"): (c.text or "") for c in r}
                tables.setdefault(d.name, {}).setdefault(cells["Configuration"], {})[t] = float(cells["Performance"])

    def options(cfg: str) -> dict[str, str]:
        selected = set(cfg.strip(",").split(","))
        out = {o: str(int(o in selected)) for o in system.options[:7]}
        for o in ("rc_lookahead", "ref"):
            out[o] = next(v.split("_")[-1] for v in selected if v.startswith(o + "_"))
        return out

    first = next(iter(tables.values()))
    keys = sorted(first)
    configs = pd.DataFrame([options(c) for c in keys], index=pd.Index(range(len(keys)), name="config"))
    rows = [pd.DataFrame({"input": name, "config": configs.index.to_numpy(),
                          **{t: [vals[c][t] for c in keys] for t in system.targets}}) for name, vals in tables.items()]
    return configs, pd.concat(rows, ignore_index=True)


def load_raw(system: System) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Configurations (options as written in the files) and long-format measurements."""
    if system.name == "x264_icpe":
        return load_icpe(system)
    files = sorted((RAW / system.name).glob("*.csv"))
    configs, rows = None, []
    for f in files:
        d = pd.read_csv(f)
        if configs is None:
            configs = pd.read_csv(f, dtype=str, keep_default_na=False)[["configurationID", *system.options]]
            configs["configurationID"] = configs["configurationID"].astype(int)
            configs = configs.rename(columns={"configurationID": "config"}).set_index("config")
        d = d.set_index("configurationID").loc[configs.index]
        rows.append(pd.DataFrame({"input": f.stem, "config": configs.index.to_numpy(),
                                  **{t: d[tg.column].to_numpy(float) for t, tg in system.targets.items()}}))
    measures = pd.concat(rows, ignore_index=True)
    ok = measures.groupby("input")[list(system.targets)].min().gt(0).all(axis=1)
    return configs, measures[measures["input"].map(ok)].reset_index(drop=True)


def make_splits(system: System, measures: pd.DataFrame, configs: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Test inputs (stratified by the prefix before '_' when there is one) and nested budgets per test input."""
    rng = np.random.default_rng(SEED)
    inputs = pd.Series(sorted(measures["input"].unique()))
    category = inputs.str.split("_").str[0] if system.name == "x264" else pd.Series("all", index=inputs.index)
    frac = system.n_test / len(inputs)
    test = (inputs.groupby(category, group_keys=False)
            .apply(lambda s: s.sample(max(1, round(len(s) * frac)), random_state=SEED)))
    role = pd.Series("train", index=inputs.to_numpy())
    role[test.to_numpy()] = "test"
    budgets = []
    for name in sorted(test):
        order = rng.permutation(configs.index.to_numpy())  # nested: the first k of one permutation
        for k in system.budgets:
            budgets.append(pd.DataFrame({"input": name, "k": k, "config": order[:k]}))
    return role.rename("role"), pd.concat(budgets, ignore_index=True)


def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = PROCESSED / name
    return (pd.read_parquet(d / "configs.parquet"), pd.read_parquet(d / "measures.parquet"),
            pd.read_parquet(d / "budgets.parquet"))


def make_draws() -> None:
    """Budgets of the further draws, from a permutation seeded by draw and input."""
    for name in MAIN:
        configs, measures, budgets = load(name)
        for d in DRAWS:
            rows = []
            for inp in sorted(budgets["input"].unique()):
                seed = int(hashlib.sha256(f"draw{d}:{inp}".encode()).hexdigest()[:8], 16)
                order = np.random.default_rng(seed).permutation(configs.index.to_numpy())
                rows += [pd.DataFrame({"input": inp, "k": k, "config": order[:k]}) for k in SYSTEMS[name].budgets]
            out = PROCESSED / f"{name}_draw{d}"
            out.mkdir(parents=True, exist_ok=True)
            configs.to_parquet(out / "configs.parquet")
            measures.to_parquet(out / "measures.parquet")
            pd.concat(rows, ignore_index=True).to_parquet(out / "budgets.parquet")
            print(f"{name}_draw{d} written")


def main() -> None:
    if "--draws" in sys.argv:
        make_draws()
        return
    for system in (SYSTEMS[n] for n in MAIN):
        configs, measures = load_raw(system)
        role, budgets = make_splits(system, measures, configs)
        measures["role"] = measures["input"].map(role)
        out = PROCESSED / system.name
        out.mkdir(parents=True, exist_ok=True)
        configs.to_parquet(out / "configs.parquet")
        measures.to_parquet(out / "measures.parquet")
        budgets.to_parquet(out / "budgets.parquet")
        print(f"{system.name:12s} {len(configs)} configurations, {len(system.options)} options, "
              f"{measures['input'].nunique()} inputs ({(role == 'test').sum()} test), targets {list(system.targets)}")


if __name__ == "__main__":
    main()
