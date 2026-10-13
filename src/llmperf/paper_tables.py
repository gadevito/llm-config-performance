"""Numbers and LaTeX tables of the paper, computed model by model.

Each LLM run is compared with the baselines only on the configurations it answered, so that every
comparison stays paired even when another model failed to answer some configurations. For each model,
performance measure and budget, the contrasts of its named run with its variants (anonymised,
misleading, rescaled, reordered, repeated) and with every baseline form one Holm family, as described
in the paper. CSV files go to results/paper/ and table fragments to paper/tables/.

    uv run python -m llmperf.paper_tables
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from llmperf.baselines import evaluation_sets
from llmperf.compare import BASELINES, bootstrap, holm, merged, per_input
from llmperf.data import ROOT, SYSTEMS, base_of, load
from llmperf.llm import calibration_budgets, parse

OUT = ROOT / "results" / "paper"
TABLES = ROOT / "paper" / "tables"
DATASETS = {"x264": "x264", "imagemagick": "ImageMagick", "lingeling": "Lingeling", "gcc": "GCC",
            "x264_icpe": "x264 (ICPE)"}
MEASURES = {"time": "time", "size": "size", "conflicts": "conflicts", "ctime": "compile", "exec": "execution"}
LEARNERS = ["mean", "nearest", "ridge", "rf", "deepperf", "tabpfn"]  # use only the new measurements
LABEL = {"mean": "Mean", "nearest": "Nearest", "ridge": "Ridge", "rf": "RF", "deepperf": "DeepPerf",
         "tabpfn": "TabPFN", "profile_linear": "Transfer"}
VARIANTS = ("anon", "nameless", "misleading", "rescaled", "reordered", "rep1")
HISTORY_LEARNERS = ("rf_history", "tabpfn_history")  # compared only in RQ4
MODELS = {"qwen3.5-0.8b": "Qwen3.5-0.8B", "qwen3.5-2b": "Qwen3.5-2B", "granite-4.2-3b": "Granite 4.2 3B",
          "qwen3.5-4b": "Qwen3.5-4B", "gemma-4-e2b-it": "Gemma 4 E2B", "gemma-4-e4b-it": "Gemma 4 E4B",
          "olmo-3-7b-instruct": "Olmo 3 7B", "qwen3.5-9b": "Qwen3.5-9B", "gpt-oss-20b": "gpt-oss-20b",
          "qwen3.8-27b": "Qwen3.8-27B"}
N_EVAL = {"x264": 18000, "imagemagick": 18000, "lingeling": 9000, "gcc": 2340, "x264_icpe": 2400}


def runs_of(system: str, model: str) -> list[str]:
    cache = ROOT / "results" / system / "llm" / "cache"
    return [model] + [f"{model}_{v}" for v in VARIANTS if (cache / f"{model}_{v}.jsonl").exists()]


def evaluate(system: str, model: str, fallback: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(MAPE per input, Spearman per input, contrasts) of one model and its variants against the baselines."""
    runs = runs_of(system, model)
    d, _ = merged(system, runs, fallback=fallback)
    methods = runs + [b for b in BASELINES if b in d.columns]
    mape, spear = per_input(d, methods)
    rows = []
    for (target, k), g in mape.groupby(["target", "k"]):
        pairs = [(r, model) for r in runs[1:]] + [(model, b) for b in BASELINES
                                                  if b not in HISTORY_LEARNERS and b in g and g[b].notna().any()]
        block = []
        for a, b in pairs:
            x = (g[a] - g[b]).dropna().to_numpy()
            if len(x):
                lo, hi, p = bootstrap(x)
                block.append({"system": system, "model": model, "target": target, "k": k, "method": a,
                              "reference": b, "diff": x.mean(), "lo": lo, "hi": hi, "p": p, "n": len(x)})
        block = pd.DataFrame(block)
        block["p_holm"] = holm(block["p"].to_numpy())
        block["family"] = f"{system}/{model}/{target}/k={k}"
        rows.append(block)
    # Unparseable answers: only runs that cover every evaluated configuration (not the reordered run, which
    # covers two budgets of two datasets by design).
    complete = [r for r in runs if not r.endswith(("_reordered", "_nameless"))]
    excluded = {r: 1 - len(merged(system, [r])[0]) / N_EVAL[base_of(system)] for r in complete}
    contrasts = pd.concat(rows, ignore_index=True)
    contrasts["excluded_share"] = contrasts["method"].map(excluded)
    return mape, spear, contrasts


def cell(v: float, bold: bool) -> str:
    s = "--" if pd.isna(v) else f"{v:.1f}"
    return f"\\textbf{{{s}}}" if bold and s != "--" else s


def rq2_table(contrasts: pd.DataFrame) -> str:
    """Change of MAPE of Qwen3.8-27B when option names are anonymised, exchanged or values rescaled."""
    c = contrasts[(contrasts["model"] == "qwen3.8-27b") & (contrasts["k"] == 5)]
    lines = [r"\begin{table}[t]",
             (r"\caption{Change of MAPE (percentage points) of Qwen3.8-27B with five measurements with respect to real "
              r"option names, by variant: anonymised names and values, hidden names with original values (Nameless), "
              r"exchanged names and rescaled measurements. Positive values mean higher error; values in bold are "
              r"significant after Holm correction.}"),
             r"\label{tab:rq2}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}llrrrr@{}}",
             r"\toprule", r"Dataset & Measure & Anon. & Nameless & Mislead. & Rescaled \\", r"\midrule"]
    last = None
    for (system, target, k), g in c.groupby(["system", "target", "k"], sort=False):
        out = []
        for v in ("anon", "nameless", "misleading", "rescaled"):
            r = g[g["method"] == f"qwen3.8-27b_{v}"]
            out.append("--" if r.empty else
                       (f"\\textbf{{{r['diff'].iloc[0]:+.1f}}}" if r["p_holm"].iloc[0] < 0.05 else f"{r['diff'].iloc[0]:+.1f}"))
        name = DATASETS[system] if system != last else ""
        if system != last and last is not None:
            lines.append(r"\addlinespace")
        last = system
        lines.append(f"{name} & {MEASURES[target]} & " + " & ".join(out) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def rq3_table(contrasts: pd.DataFrame) -> str:
    """Per model: how often its named run beats or loses to TabPFN, and how much anonymisation costs."""
    lines = [r"\begin{table}[t]",
             (r"\caption{Open-weight models over the 27 combinations of dataset, measure and budget. Wins and losses "
             r"count significant differences from TabPFN after Holm correction; $\Delta$ is the median change of MAPE "
             r"(percentage points) with respect to TabPFN and, for the anonymised variant, with respect to real names; "
             r"Excl.\ is the largest share of configurations excluded for unparseable answers on one dataset.}"),
             r"\label{tab:rq3}", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrrrr@{}}",
             r"\toprule", r"Model & Wins & Losses & $\Delta$ TabPFN & $\Delta$ anon. & Excl.\ (\%) \\", r"\midrule"]
    for model, label in MODELS.items():
        c = contrasts[contrasts["model"] == model]
        t = c[(c["method"] == model) & (c["reference"] == "tabpfn")]
        a = c[c["method"] == f"{model}_anon"]
        wins = int(((t["p_holm"] < 0.05) & (t["diff"] < 0)).sum())
        losses = int(((t["p_holm"] < 0.05) & (t["diff"] > 0)).sum())
        excl = 100 * c.groupby("method")["excluded_share"].max().max()
        lines.append(f"{label} & {wins} & {losses} & {t['diff'].median():+.1f} & {a['diff'].median():+.1f} & {excl:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


FT_TAG = {"x264": "x264", "imagemagick": "imagemagick", "lingeling": "lingeling", "gcc": "gcc", "x264_icpe": "icpe"}
RQ4 = ["profile_linear", "rf_history", "tabpfn_history", "stack", "qwen3.8-27b", "qwen3.5-2b", "ft_within", "ft_loso",
       "tabpfn"]


def calibration_predictions(system: str, llm: str = "qwen3.8-27b") -> pd.DataFrame:
    """Parsed answers of the LLM on the calibration inputs (input, k, target, config, pred)."""
    cache = ROOT / "results" / base_of(system) / "llm" / "cache" / f"{llm}_calib.jsonl"  # training inputs only
    answers = pd.DataFrame([json.loads(line) for line in cache.read_text().splitlines()]).drop_duplicates(
        ["input", "k", "target", "config"])
    scale = answers["target"].map({t: tg.scale for t, tg in SYSTEMS[system].targets.items()})
    return answers.assign(pred=answers["response"].map(parse) * scale)[["input", "k", "target", "config", "pred"]]


def calibration_weights(system: str, llm: str = "qwen3.8-27b",
                        predictions: pd.DataFrame | None = None) -> dict[tuple[str, int], float]:
    """Stacking weight per (target, budget), fitted on the training inputs of the calibration run only.

    For each calibration input the transfer prediction uses the profile of the other training inputs (leave
    one input out), and the weight w of log t + w (log l - log t) is the least-squares fit of the log
    residual of the transfer prediction on the difference between the second and transfer predictions.
    The second predictor is the LLM unless ``predictions`` gives another one on the same calibration rows."""
    system_ = SYSTEMS[system]
    configs, measures, _ = load(system)
    budgets = calibration_budgets(system_, measures, configs, 10)
    held_out = evaluation_sets(budgets)
    train = measures[measures["role"] == "train"]
    answers = calibration_predictions(system, llm) if predictions is None else predictions
    weights = {}
    for target in system_.targets:
        logs = np.log(train.pivot(index="config", columns="input", values=target))
        for k in system_.budgets:
            x_all, r_all = [], []
            for inp in budgets["input"].unique():
                profile = logs.drop(columns=inp).mean(axis=1)
                seen = budgets[(budgets["input"] == inp) & (budgets["k"] == k)]["config"].to_numpy()
                b, a = np.polyfit(profile.loc[seen].to_numpy(), logs.loc[seen, inp].to_numpy(), 1)
                g = answers[(answers["input"] == inp) & (answers["k"] == k) & (answers["target"] == target)]
                pred = g["pred"]
                ok = pred.notna() & (pred > 0) & ~g["config"].isin(held_out[inp])  # evaluated configurations
                cfg = g.loc[ok, "config"].to_numpy()
                lt = a + b * profile.loc[cfg].to_numpy()
                x_all.append(np.log(pred[ok].to_numpy()) - lt)
                r_all.append(logs.loc[cfg, inp].to_numpy() - lt)
            x, r = np.concatenate(x_all), np.concatenate(r_all)
            if len(x) < 100:
                raise ValueError(f"{system} {target} k={k}: only {len(x)} calibration predictions")
            weights[(target, k)] = float(x @ r / (x @ x)) if x @ x > 0 else 0.0
    return weights


def stack(d: pd.DataFrame, weights: dict[tuple[str, int], float], llm: str = "qwen3.8-27b") -> pd.Series:
    """Transfer prediction moved towards the LLM in log scale with the weights fitted on calibration inputs."""
    w = np.array([weights[(t, k)] for t, k in zip(d["target"], d["k"])])
    lt, ll = np.log(d["profile_linear"].to_numpy(float)), np.log(d[llm].to_numpy(float))
    return pd.Series(np.exp(lt + w * (ll - lt)), index=d.index)


def rq4_frame(system: str, fallback: bool = False) -> pd.DataFrame:
    """Predictions of the methods that use historical data, with stacking, on one dataset."""
    tag = FT_TAG[base_of(system)]
    within, loso = f"qwen3.5-2b-llmperf-{tag}", f"qwen3.5-2b-llmperf-loso-{tag}"
    cache = ROOT / "results" / system / "llm" / "cache"
    runs = ["qwen3.8-27b", "qwen3.5-2b", within] + ([loso] if (cache / f"{loso}.jsonl").exists() else [])
    d, _ = merged(system, runs, fallback=fallback)
    d = d.rename(columns={within: "ft_within", loso: "ft_loso"})
    if (ROOT / "results" / base_of(system) / "llm" / "cache" / "qwen3.8-27b_calib.jsonl").exists():
        weights = calibration_weights(system)
        d["stack"] = stack(d, weights)
        if system in DATASETS and not fallback:
            pd.Series({f"{t}_{k}": w for (t, k), w in weights.items()}).round(4).to_csv(OUT / f"stack_weights_{system}.csv")
    return d


def rq4(system: str, fallback: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MAPE per input and contrasts of the methods that use historical data, on one dataset."""
    d = rq4_frame(system, fallback)
    methods = [m for m in RQ4 if m in d.columns]
    mape, _ = per_input(d, methods)
    history = ["profile_linear", "rf_history", "tabpfn_history"]
    families = {"ft_within": ["qwen3.5-2b", "qwen3.8-27b", "tabpfn"] + history,
                "ft_loso": ["qwen3.5-2b", "qwen3.8-27b", "ft_within", "tabpfn"] + history,
                "stack": ["qwen3.8-27b"] + history}
    rows = []
    for (target, k), g in mape.groupby(["target", "k"]):
        for method, refs in families.items():
            if method not in g:
                continue
            block = []
            for ref in refs:
                x = (g[method] - g[ref]).dropna().to_numpy()
                lo, hi, p = bootstrap(x)
                block.append({"system": system, "target": target, "k": k, "method": method, "reference": ref,
                              "diff": x.mean(), "lo": lo, "hi": hi, "p": p, "n": len(x)})
            block = pd.DataFrame(block)
            block["p_holm"] = holm(block["p"].to_numpy())
            block["family"] = f"{system}/{method}/{target}/k={k}"
            rows.append(block)
    return mape.assign(system=system), pd.concat(rows, ignore_index=True)


NEW_ONLY = ["qwen3.8-27b", "qwen3.5-2b", "nearest", "ridge", "rf", "deepperf", "tabpfn"]
HISTORY = ["profile_linear", "rf_history", "tabpfn_history", "stack", "ft_within", "ft_loso"]
HEAD = {"qwen3.8-27b": "27B", "qwen3.5-2b": "2B", "nearest": "Nearest", "ridge": "Ridge", "rf": "RF",
        "deepperf": "DeepPerf", "tabpfn": "TabPFN", "profile_linear": "Transfer", "stack": "Stacked",
        "ft_within": "2B FT", "ft_loso": "FT-LOSO", "rf_history": "RF+H", "tabpfn_history": "TabPFN+H"}


def main_table(rq1: pd.DataFrame, rq4: pd.DataFrame, contrasts: pd.DataFrame) -> str:
    """MAPE of every method, without and with historical data, per dataset, measure and budget."""
    history = [c for c in HISTORY if c in rq4.columns]
    lines = [r"\begin{table*}[t]",
             (r"\caption{MAPE (\%) of Qwen3.8-27B (27B), Qwen3.5-2B (2B) and the baselines, averaged over test inputs. "
              r"The left group uses only the $k$ measurements of the new input; the right group also uses measurements "
              r"of the training inputs, through the transfer baseline, its stacking with Qwen3.8-27B, and Qwen3.5-2B "
              r"fine-tuned on the same system (2B FT) or only on the other systems (FT-LOSO). The lowest error of each group is "
              r"in bold; $^\ast$ and $^\dagger$ mark an error of Qwen3.8-27B significantly lower or higher than that of "
              r"the best baseline of the left group after Holm correction. Bold and marks are determined before rounding. The mean baseline, less accurate than every "
              r"other method except the nearest configuration in two combinations, is omitted.}"),
             r"\label{tab:main}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llr" + "r" * len(NEW_ONLY) + "r" * len(history) + r"@{}}", r"\toprule",
             (rf"& & & \multicolumn{{{len(NEW_ONLY)}}}{{c}}{{Only the new measurements}} & "
              rf"\multicolumn{{{len(history)}}}{{c}}{{With historical inputs}} \\"),
             rf"\cmidrule(lr){{4-{3 + len(NEW_ONLY)}}} \cmidrule(l){{{4 + len(NEW_ONLY)}-{3 + len(NEW_ONLY) + len(history)}}}",
             r"Dataset & Measure & $k$ & " + " & ".join(HEAD[c] for c in NEW_ONLY + history) + r" \\", r"\midrule"]
    last = None
    for (system, target, k), row in rq1.iterrows():
        left = pd.Series({c: (rq4.loc[(system, target, k), c] if c == "qwen3.5-2b" else row[c]) for c in NEW_ONLY},
                         dtype=float)
        right = rq4.loc[(system, target, k), history].astype(float)
        base = left[["nearest", "ridge", "rf", "deepperf", "tabpfn"]].idxmin()
        c = contrasts[(contrasts["system"] == system) & (contrasts["target"] == target) & (contrasts["k"] == k)
                      & (contrasts["method"] == "qwen3.8-27b") & (contrasts["reference"] == base)]
        significant = len(c) and c["p_holm"].iloc[0] < 0.05
        mark = "" if not significant else ("$^\\ast$" if c["diff"].iloc[0] < 0 else "$^\\dagger$")
        cells = [cell(v, v == left.min()) for v in left] + [cell(v, v == right.min()) for v in right]
        cells[0] += mark
        name = DATASETS[system] if system != last else ""
        if system != last and last is not None:
            lines.append(r"\addlinespace")
        last = system
        lines.append(f"{name} & {MEASURES[target]} & {k} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def robustness() -> None:
    """Full coverage (unparseable answers replaced by the mean baseline, the geometric mean of the k
    measurements) against the paired analysis, and medians over inputs of the main methods."""
    rows, medians = [], []
    for system in DATASETS:
        for model in MODELS:
            for run in (model, f"{model}_anon"):
                if not (ROOT / "results" / system / "llm" / "cache" / f"{run}.jsonl").exists():
                    continue
                d, _ = merged(system, [run], keep_missing=True)
                missing = d[run].isna().mean()
                cond, _ = per_input(d.dropna(subset=[run]), [run])
                full, _ = per_input(d.assign(**{run: d[run].fillna(d["mean"])}), [run])
                diff = (full.groupby(["target", "k"])[run].mean() - cond.groupby(["target", "k"])[run].mean()).abs()
                rows.append({"system": system, "run": run, "missing_share": missing, "max_abs_change": diff.max()})
        d, _ = merged(system, ["qwen3.8-27b"])
        mape, _ = per_input(d, ["qwen3.8-27b"] + [b for b in BASELINES if b in d.columns])
        medians.append(mape.groupby(["target", "k"]).median().assign(system=system))
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "full_coverage.csv", index=False)
    pd.concat(medians).round(3).to_csv(OUT / "median_mape.csv")
    print(table.sort_values("max_abs_change", ascending=False).head(8).round(3).to_string(index=False))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    per, cons = zip(*(rq4(s) for s in DATASETS))
    rq4_summary = pd.concat(per).groupby(["system", "target", "k"], sort=False).mean()
    rq4_summary = rq4_summary.reindex([s for s in DATASETS], level=0)
    pd.concat(cons, ignore_index=True).round(4).to_csv(OUT / "rq4_contrasts.csv", index=False)
    rq4_summary.round(3).to_csv(OUT / "rq4_summary.csv")
    contrasts, summaries = [], []
    for system in DATASETS:
        for model in MODELS:
            mape, spear, c = evaluate(system, model)
            contrasts.append(c)
            if model == "qwen3.8-27b":
                s = mape.groupby(["target", "k"]).mean()
                s["rho_llm"] = spear.groupby(["target", "k"])[model].mean()
                s["rho_tabpfn"] = spear.groupby(["target", "k"])["tabpfn"].mean()
                s["inputs"] = mape.groupby(["target", "k"]).size()
                summaries.append(s.assign(system=system).reset_index())
            print(f"{system} {model} done", flush=True)
    contrasts = pd.concat(contrasts, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True).set_index(["system", "target", "k"])
    contrasts.round(4).to_csv(OUT / "contrasts.csv", index=False)
    summary.round(3).to_csv(OUT / "rq1_summary.csv")
    (TABLES / "main.tex").write_text(main_table(summary, rq4_summary, contrasts) + "\n")
    (TABLES / "rq2.tex").write_text(rq2_table(contrasts) + "\n")
    (TABLES / "rq3.tex").write_text(rq3_table(contrasts) + "\n")
    robustness()
    print(f"tables written to {TABLES}")


if __name__ == "__main__":
    main()
