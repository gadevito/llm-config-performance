#!/bin/zsh
# Run one served model with every prompt variant on the systems whose test inputs were extended to 60.
#   scripts/run_variants.sh Qwen/Qwen3.8-27B --inputs 60
# The vLLM host defaults to the DGX Spark; override with BASE_URL=http://host:8000/v1.
set -e
cd "$(dirname "$0")/.."
model=$1; shift
base=${BASE_URL:-http://spark-host:8000/v1}
mkdir -p logs
tag=${model:t:l}
for v in named anon misleading rescaled; do
  for s in x264 lingeling imagemagick; do
    uv run python -u -m llmperf.llm --system $s --model $model --base-url $base --variant $v "$@" >> logs/variants_$tag.log 2>&1
  done
done
echo "DONE $model" >> logs/variants_$tag.log
