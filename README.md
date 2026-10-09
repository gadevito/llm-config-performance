# llmperf

Are LLMs useful predictors of the performance of software configurations?

Task: for an input never seen before (a video, an image, a SAT formula, a C program), k configurations
are measured (k = 5, 20, 50) and the performance of the other configurations must be predicted. An
open-weight LLM receives the k measurements in the prompt and predicts one configuration per request;
it is compared on the same configurations with trivial, learned, pretrained and transfer baselines.

## Data

- Lesoil et al., *Input sensitivity on the performance of configurable systems*, JSS 2023 (MIT licence):
  x264 (201 configurations of 24 options, 1,397 videos), ImageMagick (100 of 5, 1,000 images),
  Lingeling (100 of 10, 245 formulas with conflicts), gcc (80 of 5, 26 programs).
- Pereira et al., *Sampling effect on performance prediction of configurable systems*, ICPE 2020:
  all 1,152 configurations of 9 x264 options on 17 videos, used as an independent replication (`x264_icpe`).

```bash
git clone --depth 1 https://github.com/llesoil/input_sensitivity.git data/raw/input_sensitivity
git clone --depth 1 https://github.com/jualvespereira/ICPE2020.git data/raw/ICPE2020
uv run python -m llmperf.data
```

Inputs with non-positive measurements are dropped (percentage errors are undefined there). Each system
holds out 60 test inputs (13 for gcc, 8 for x264_icpe); the others are only historical data for the
transfer baseline. Every test input has its own nested random budgets, and all methods are scored on the
same 50 held-out configurations of the first 30 test inputs (all of them for gcc and x264_icpe).

## Methods

| Module | What it does |
|---|---|
| `llmperf.baselines` | mean, copy of the nearest measured configuration, Ridge, random forest, transfer of the mean profile of the training inputs |
| `llmperf.deepperf` | DeepPerf (Ha and Zhang, ICSE 2019) reimplemented in PyTorch, k >= 20 |
| `llmperf.tabpfn_baseline` | TabPFN v3.5 (licence key in `tabpfn.txt`, git-ignored) |
| `llmperf.llm` | LLM in-context predictor; `--variant named / anon / misleading / rescaled / reordered` |
| `llmperf.compare` | MAPE and Spearman per input, paired bootstrap differences with Holm adjustment |
| `llmperf.cost` | latency and throughput of the LLM server, fit-and-predict time of the baselines |

```bash
uv run python -m llmperf.baselines
uv run python -m llmperf.llm --system x264 --model Qwen/Qwen3.8-27B --base-url http://spark-host:8000/v1 --variant named
uv run python -m llmperf.compare --system x264 --save
scripts/run_model.sh Qwen/Qwen3.5-4B   # one model on every dataset, real and anonymised names
```

Variants of the prompt: `anon` replaces option names and values by neutral codes; `misleading` gives each
option the name of another one; `rescaled` multiplies all measurements of an input by a random factor
(a memorisation check); `reordered` shows the same examples in another order. LLM answers are cached in
`results/<system>/llm/cache/` (git-ignored), so interrupted runs resume.
