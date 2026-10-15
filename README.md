# llmperf

Are LLMs useful predictors of the performance of software configurations?

Task: for an input never seen before (a video, an image, a SAT formula, a C program), k configurations
are measured (k = 5, 20, 50) and the performance of the other configurations must be predicted. An
open-weight LLM receives the k measurements in the prompt and predicts one configuration per request;
it is compared on the same configurations with trivial, learned, pretrained and transfer baselines, with
history-aware learners and with a small LLM fine-tuned on historical inputs.

## Data and splits

- Lesoil et al., *Input sensitivity on the performance of configurable systems*, JSS 2023 (MIT licence):
  x264 (201 configurations of 24 options, 1,397 videos), ImageMagick (100 of 5, 1,000 images),
  Lingeling (100 of 10, 245 formulas), gcc (80 of 5, 26 programs).
- Pereira et al., *Sampling effect on performance prediction of configurable systems*, ICPE 2020:
  all 1,152 configurations of 9 x264 options on 17 videos, used as an independent replication (`x264_icpe`).

```bash
git clone --depth 1 https://github.com/llesoil/input_sensitivity.git data/raw/input_sensitivity
git clone --depth 1 https://github.com/jualvespereira/ICPE2020.git data/raw/ICPE2020
uv sync
uv run python -m llmperf.data            # splits and budgets (seed 0)
uv run python -m llmperf.data --draws    # two further draws of the measured configurations
```

An input is dropped when any configuration has a non-positive value of any measure (percentage errors
are undefined there); for Lingeling this keeps the 245 formulas on which every configuration needs at
least one conflict. `data/processed/<dataset>/measures.parquet` gives the role (train or test) of every
input and `budgets.parquet` (both regenerated deterministically by `llmperf.data`) the measured configurations of every test input and budget (the first k of one
permutation per input, so budgets are nested). Every method is scored on the same evaluated
configurations of a test input: a fixed random subset (seeded by the input name) of 50 configurations
outside the largest budget, or all 30 remaining configurations for gcc.

| Dataset | Test inputs | Historical (train) inputs | of which fine-tuning validation | Stacking calibration inputs |
|---|---:|---:|---:|---:|
| x264 | 60 | 1,337 | 133 | 10 |
| ImageMagick | 60 | 940 | 94 | 10 |
| Lingeling | 60 | 185 | 18 | 10 |
| gcc | 13 | 13 | 1 | 10 |
| x264_icpe | 8 | 9 | 1 | 9 |

All historical inputs, validation inputs included, define the transfer profile and the history-aware
learners. Stacking calibration inputs are drawn from all historical inputs (`llm.calibration_budgets`,
seed 1, `min(10, available)`).

## Models

Served with vLLM 0.28.0 on an NVIDIA DGX Spark with the weights as released, greedy decoding, reasoning
disabled through the chat template (`enable_thinking: false`) except for gpt-oss-20b (lowest reasoning
effort). Hugging Face revisions:

| Model | Revision |
|---|---|
| Qwen/Qwen3.8-27B | 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 |
| Qwen/Qwen3.5-9B | c202236235762e1c871ad0ccb60c8ee5ba337b9a |
| Qwen/Qwen3.5-4B | 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a |
| Qwen/Qwen3.5-2B | 15852e8c16360a2fea060d615a32b45270f8a8fc |
| Qwen/Qwen3.5-0.8B | 2fc06364715b967f1860aea9cf38778875588b17 |
| google/gemma-4-E4B-it | ee0ef6023621cff504d758262d4e04895a5af4a2 |
| google/gemma-4-E2B-it | 3e22461f65e89153144f8adb70e3b8c2cc9845a7 |
| ibm-granite/granite-4.2-3b | e459acceac81e5fe67c07d9cfc72329a332e7eb1 |
| allenai/Olmo-3-7B-Instruct | 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc |
| openai/gpt-oss-20b | 6cee5e81ee83917806bbde320786a8fb61efebee |

Model names are as released and their size labels do not denote the same quantity across families (for
instance, gpt-oss-20b is a mixture of experts), so sizes are not directly comparable.

## Prompts, parsing and failures

`llmperf.llm` builds one request per configuration to predict (`messages`, `encode`). Variants:
`named`, `anon` (system, option names and values replaced by neutral codes), `nameless` (system and
option names hidden, values kept), `misleading` (option names permuted without fixed points),
`rescaled` (all measurements of an input multiplied by a factor in [0.2, 5] seeded by the input, the
prediction divided back), `reordered` (same examples, another order), `--repeat 1` (same prompts, separate
cache).

Parsing (`llm.parse`): the first number of the message content (reasoning text, returned separately by the
server, is ignored). Answers are limited to 16 tokens (1,024 for gpt-oss-20b). Answers without a number are
re-asked with a larger limit only for the models that needed it (Granite: 256, then 1,024; Olmo: 1,024;
gpt-oss-20b: 4,096); only retries that finished normally are used, taking their last number. The primary
analysis excludes configurations whose answer still has no number, for every method compared with that
model; zero or negative answers are kept (none for the named runs of Qwen3.8-27B, at most 1.6% of any run;
`results/paper/sensitivity_nonpositive.csv`) and are left out of the mean absolute log ratio. The parser recognises
decimal numbers with an optional minus sign after removing commas, so it does not read scientific notation or
decimal commas; none of the 1,680,442 saved answers uses scientific notation, and no parsed number contains a
comma. The all-query
analysis replaces every unparseable, zero or negative answer by the geometric mean of the k measurements
(`compare.merged(..., fallback=True)`).

Raw answers, including failures and retries, are in `results/<dataset>/llm/cache/*.jsonl` (one line per
request, keyed by a hash of the messages); `*_predictions.parquet` holds the parsed predictions.

## Baselines and historical methods

| Module | What it does |
|---|---|
| `llmperf.baselines` | mean (geometric mean), nearest measured configuration, Ridge (alpha 1), random forest (200 trees), transfer of the mean log profile of the historical inputs |
| `llmperf.deepperf` | DeepPerf reimplemented in PyTorch, depth and L1 penalty chosen by 3-fold CV, k >= 20 |
| `llmperf.tabpfn_baseline` | TabPFN v3.5 with default settings (licence key in `tabpfn.txt`, not distributed) |
| `llmperf.history_learners` | RF+H and TabPFN+H: the profile as an extra feature next to the one-hot options |
| `llmperf.finetune_data`, `spark/train_lora.py` | 1,000 training and 100 validation prompts per dataset; LoRA rank 16 on Qwen3.5-2B, 2 epochs, lr 2e-4 cosine, effective batch 16; the validation loss is only monitored and the model after the last epoch is used |

Stacking (`paper_tables.calibration_weights`, `stack`):
`log y_S = log y_T + w (log y_L - log y_T)`, one weight w per measure and budget, fitted by least squares
without intercept on the log residual of the transfer prediction over the evaluated configurations of the
calibration inputs, each with a transfer profile that leaves that input out. Fitted weights:
`results/paper/stack_weights_<dataset>.csv`.

Stacking control (`llmperf.stacking_control`): the same procedure with TabPFN or the random forest in place of
the LLM, fitted on the same calibration rows (same inputs, budgets, measured and evaluated configurations) and
applied unchanged to the test inputs. For each dataset, measure and budget, one Holm family compares each
control stacking with transfer and the LLM stacking with each control stacking. Results:
`results/paper/stacking_control.csv` (contrasts), `stacking_control_mape.csv`, `stacking_control_weights.csv`,
`stacking_control_metrics.csv` (direction of each contrast with mean MAPE, median MAPE and mean absolute log ratio).
`llmperf.stacking_robustness` checks the control family under the all-query policy (calibration and test
answers of the LLM replaced as above, weights refitted on the same rows), without each test input of GCC and
x264_icpe, and on the further draws (weights of the original calibration), and compares the within-system
fine-tuned model with the two control stackings in a separate Holm family per dataset, measure and budget.
Results: `results/paper/stacking_robustness_{all_query,loio,draws,ft}.csv`.

Leave-one-system-out fine-tuning (`finetune_data --leave-one-out`) draws its prompts equally from the
other systems; x264 and x264_icpe count as the same system.

## Statistics

Per input: MAPE and Spearman correlation over the evaluated configurations; results are averaged over
inputs. Each contrast is a mean paired difference over inputs with a 95% percentile interval from 10,000
bootstrap resamples of inputs (seed 0) and a two-sided p-value equal to twice the smaller share of
resampled means at or below zero and at or above zero, capped at 1 (`compare.bootstrap`): resampled means
equal to zero count on both sides, so an all-zero difference gives p = 1, and p = 0 means that no resample
fell on one side (an empty sampled tail, not an exact p-value). The parser only returns finite numbers. Holm families (`results/paper/contrasts.csv` and `rq4_contrasts.csv`, column
`family`):

- per dataset, model, measure and budget: the named run against each of its prompt variants and each
  baseline that uses only the new measurements;
- per dataset, measure and budget: stacking against Qwen3.8-27B, transfer, RF+H and TabPFN+H;
  the within-system model against Qwen3.5-2B, Qwen3.8-27B, TabPFN, transfer, RF+H and TabPFN+H;
  the leave-one-system-out model against the same methods and the within-system model.

The families were defined during the analysis, not registered in advance.

In the further draws of the measured configurations (`llmperf.draws`) the prompt variants are run only
where they can change a decision. Adding contrasts to a Holm family can only raise adjusted p-values, and
never above the raw p-value times the family size, so a decision is certified when Holm over the evaluated
contrasts and Bonferroni over the full family agree; `llmperf.draws --ambiguous` lists the variants needed
by the remaining cells, which are then evaluated with the full family.

## Reproducing the paper

```bash
uv run python -m llmperf.baselines && uv run python -m llmperf.deepperf && uv run python -m llmperf.tabpfn_baseline
uv run python -m llmperf.history_learners
scripts/run_queue.sh          # all LLM runs on the DGX Spark (needs a vLLM server; see the script)
scripts/run_finetune.sh       # within-system models; LOSO=1 for leave-one-system-out
uv run python -m llmperf.paper_tables    # tables of the paper and results/paper/*.csv
uv run python -m llmperf.sensitivity     # full coverage, all-query, medians and log ratios, leave one input out
uv run python -m llmperf.sensitivity study_wide   # study-wide Holm for Qwen3.8-27B against the new-input baselines
uv run python -m llmperf.stacking_control   # transfer stacked with TabPFN or RF instead of the LLM
uv run python -m llmperf.stacking_robustness   # all-query, leave one input out, draws, fine-tuning vs controls
scripts/run_draws.sh          # further draws of the measured configurations (DGX Spark)
uv run python -m llmperf.draws           # stability of the conclusions across draws
uv run python -m llmperf.cost llm --model Qwen/Qwen3.8-27B --base-url http://<host>:8000/v1   # timings
```

Since all raw answers are released, `paper_tables`, `sensitivity` and `draws` run without a GPU.

| File in `results/paper/` | Content |
|---|---|
| `contrasts.csv`, `rq4_contrasts.csv` | every contrast: family, inputs, difference, interval, raw and Holm p-values, excluded share |
| `rq1_summary.csv`, `rq4_summary.csv` | mean MAPE and Spearman per dataset, measure and budget |
| `full_coverage.csv`, `sensitivity_full_coverage.csv` | unparseable answers replaced by the geometric mean |
| `sensitivity_all_query.csv` | every contrast recomputed under the all-query policy, with its decision |
| `median_mape.csv`, `sensitivity_summaries.csv`, `sensitivity_rq4_metrics.csv` | medians and mean absolute log ratio |
| `sensitivity_loio.csv` | significant contrasts of GCC and x264_icpe without each test input |
| `sensitivity_nameless.csv`, `sensitivity_spearman.csv`, `sensitivity_nonpositive.csv` | further checks |
| `sensitivity_study_wide.csv` | the 153 comparisons of Qwen3.8-27B with the new-input baselines under one Holm correction |
| `draws_conclusions.csv`, `draws_mape.csv` | per-draw tables and decisions |
| `stacking_control.csv`, `stacking_control_mape.csv`, `stacking_control_weights.csv`, `stacking_control_metrics.csv` | stacking control with TabPFN and RF |
| `stacking_robustness_all_query.csv`, `_loio.csv`, `_draws.csv`, `_ft.csv` | robustness of the stacking control, fine-tuning against the control stackings |

Timings (`results/cost/`): a warm-up request, then requests with 48 concurrent workers, model loading
excluded; baselines on an Apple M3 Max. They are indicative, not a controlled cost comparison.
