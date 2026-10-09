#!/bin/zsh
# Run one served model on every dataset, with real and anonymised option names.
#   scripts/run_model.sh Qwen/Qwen3.5-4B
#   scripts/run_model.sh openai/gpt-oss-20b --max-tokens 1024 --reasoning-effort low
# The vLLM host defaults to the DGX Spark; override with BASE_URL=http://host:8000/v1.
set -e
cd "$(dirname "$0")/.."
model=$1; shift
base=${BASE_URL:-http://spark-host:8000/v1}
mkdir -p logs
tag=${model:t:l}
for v in named anon; do
  for s in x264 gcc lingeling imagemagick x264_icpe; do
    uv run python -u -m llmperf.llm --system $s --model $model --base-url $base --variant $v "$@" >> logs/rq3_$tag.log 2>&1
  done
done
echo "DONE $model" >> logs/rq3_$tag.log
