#!/bin/zsh
# Further draws of the measured configurations (llmperf.data --draws): Qwen3.8-27B with real names on every
# dataset and draw, then Qwen3.5-2B without fine-tuning and the within-system and leave-one-system-out fine-tuned Qwen3.5-2B models on the draws
# of their dataset. Needs key-based SSH access to the Spark.
#   nohup scripts/run_draws.sh > logs/draws.log 2>&1 &
cd "$(dirname "$0")/.."
host=${SPARK:-user@spark-host}
base=http://${host#*@}:8000/v1
docker_run="docker stop vllm-bench; docker rm vllm-bench; docker run -d --name vllm-bench --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -v /path/to/models:/root/.cache/vllm -e HF_HOME=/root/.cache/vllm -e HF_HUB_OFFLINE=1 -p 8000:8000 vllm/vllm-openai:v0.28.0"
nothink="--default-chat-template-kwargs '{\"enable_thinking\": false}'"
typeset -A tags=(gcc gcc x264_icpe icpe imagemagick imagemagick lingeling lingeling x264 x264)
datasets=(gcc x264_icpe imagemagick lingeling x264)
say() { echo "$(date +%H:%M) $*"; }
while pgrep -f "llmperf.llm --system" > /dev/null; do sleep 60; done  # resume after a run still in progress

try() {  # rerun a step up to six times, ten minutes apart; answers already cached are not requested again
  for i in 1 2 3 4 5 6; do "$@" && return 0; say "failed ($i): $*"; sleep 600; done
}

serve() {  # serve <served name> <vLLM arguments>; does nothing if the model is already served
  curl -s -m 5 $base/models | grep -q "\"id\":\"$1\"" && { say "already serving $1"; return 0; }
  say "loading $1"
  ssh -o BatchMode=yes $host "$docker_run $2" > /dev/null
  for i in {1..120}; do
    curl -s -m 5 $base/models | grep -q "\"id\":\"$1\"" && { say "serving $1"; return 0; }
    sleep 20
  done
  say "$1 did not start"; return 1
}

run() {  # run <model> <system>
  uv run python -u -m llmperf.llm --system $2 --model $1 --base-url $base --variant named --inputs 60
}

serve Qwen/Qwen3.8-27B "Qwen/Qwen3.8-27B --served-model-name Qwen/Qwen3.8-27B --host 0.0.0.0 --language-model-only --reasoning-parser qwen3 $nothink --max-model-len 8192 --gpu-memory-utilization 0.8"
for s in $datasets; do for d in 1 2; do try run Qwen/Qwen3.8-27B ${s}_draw$d; say "27B ${s}_draw$d done"; done; done
# Prompt variants only where they can change a significance decision (llmperf.draws --ambiguous).
uv run python -m llmperf.draws --ambiguous 2>/dev/null > logs/draws_ambiguous.txt
while read -r line; do
  try uv run python -u -m llmperf.llm --model Qwen/Qwen3.8-27B --base-url $base --inputs 60 ${=line}
  say "27B $line done"
done < logs/draws_ambiguous.txt

serve Qwen/Qwen3.5-2B "Qwen/Qwen3.5-2B --host 0.0.0.0 --max-model-len 16384 --gpu-memory-utilization 0.85 $nothink" && \
  for s in $datasets; do for d in 1 2; do try run Qwen/Qwen3.5-2B ${s}_draw$d; say "2B ${s}_draw$d done"; done; done

for prefix in "" loso-; do
  for s in $datasets; do
    model=qwen3.5-2b-llmperf-$prefix$tags[$s]
    serve $model "/root/.cache/vllm/ft/$model --served-model-name $model --host 0.0.0.0 --max-model-len 16384 --gpu-memory-utilization 0.85 $nothink" || continue
    for d in 1 2; do try run $model ${s}_draw$d; say "$model ${s}_draw$d done"; done
  done
done
say "DRAWS DONE"
