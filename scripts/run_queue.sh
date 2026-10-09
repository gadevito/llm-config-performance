#!/bin/zsh
# Unattended queue on the DGX Spark: for each model, restart the vLLM container over SSH, wait until it
# serves the model, then run the experiments. Needs key-based SSH access to the Spark.
#   nohup scripts/run_queue.sh > logs/queue.log 2>&1 &
cd "$(dirname "$0")/.."
host=${SPARK:-user@spark-host}
base=http://${host#*@}:8000/v1
docker_run="docker stop vllm-bench; docker rm vllm-bench; docker run -d --name vllm-bench --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -v /path/to/models:/root/.cache/vllm -e HF_HOME=/root/.cache/vllm -e HF_HUB_OFFLINE=1 -p 8000:8000 vllm/vllm-openai:v0.28.0"
nothink="--default-chat-template-kwargs '{\"enable_thinking\": false}'"

try() {  # rerun a step up to six times, ten minutes apart; answers already cached are not requested again
  for i in 1 2 3 4 5 6; do "$@" && return 0; echo "$(date +%H:%M) failed ($i): $*"; sleep 600; done
}

serve() {  # serve <model> <vLLM arguments>
  echo "$(date +%H:%M) loading $1"
  ssh -o BatchMode=yes $host "$docker_run $1 $2" > /dev/null
  for i in {1..120}; do  # up to 40 minutes
    curl -s -m 5 $base/models | grep -q "\"id\":\"$1\"" && { echo "$(date +%H:%M) serving $1"; return 0; }
    sleep 20
  done
  echo "$(date +%H:%M) $1 did not start"
}

until [ $(grep -c "DONE openai/gpt-oss-20b" logs/rq3_gpt-oss-20b.log) -ge 3 ]; do sleep 60; done

serve Qwen/Qwen3.8-27B "--served-model-name Qwen/Qwen3.8-27B --host 0.0.0.0 --language-model-only --reasoning-parser qwen3 $nothink --max-model-len 8192 --gpu-memory-utilization 0.8"
try scripts/run_variants.sh Qwen/Qwen3.8-27B --inputs 60

for m in Qwen/Qwen3.5-9B Qwen/Qwen3.5-4B Qwen/Qwen3.5-2B Qwen/Qwen3.5-0.8B; do
  serve $m "--host 0.0.0.0 --max-model-len 16384 --gpu-memory-utilization 0.85 $nothink"
  try scripts/run_model.sh $m --inputs 60
  if [ $m = Qwen/Qwen3.5-4B ]; then
    try uv run python -u -m llmperf.cost llm --model $m --base-url $base > logs/cost_4b.log 2>&1
  fi
done

for m in google/gemma-4-E4B-it google/gemma-4-E2B-it allenai/Olmo-3-7B-Instruct; do
  serve $m "--host 0.0.0.0 --max-model-len 16384 --gpu-memory-utilization 0.85"
  try scripts/run_model.sh $m --inputs 60
done
try scripts/run_model.sh allenai/Olmo-3-7B-Instruct --inputs 60 --retry-max-tokens 1024

serve ibm-granite/granite-4.2-3b "--host 0.0.0.0 --max-model-len 16384 --gpu-memory-utilization 0.85 $nothink"
try scripts/run_model.sh ibm-granite/granite-4.2-3b --inputs 60 --retry-max-tokens 256
try scripts/run_model.sh ibm-granite/granite-4.2-3b --inputs 60 --retry-max-tokens 1024
echo "$(date +%H:%M) QUEUE DONE"
