#!/bin/zsh
# Within-system LoRA fine-tuning of Qwen3.5-2B on the DGX Spark, one model per system, trained on prompts
# from the training inputs (llmperf.finetune_data, spark/train_lora.py), then evaluated with the main
# prompt on the same test configurations. Needs key-based SSH access to the Spark.
#   nohup scripts/run_finetune.sh > logs/finetune.log 2>&1 &
#   LOSO=1 nohup scripts/run_finetune.sh > logs/finetune_loso.log 2>&1 &   # leave-one-system-out models
# With LOSO=1 each model is trained on data/finetune/loso_<system> (the other four systems only) and
# evaluated on the held-out system.
cd "$(dirname "$0")/.."
host=${SPARK:-user@spark-host}
base=http://${host#*@}:8000/v1
ft=/path/to/ft/llmperf
typeset -A tags=(gcc gcc x264_icpe icpe imagemagick imagemagick lingeling lingeling x264 x264)
order=(${=ONLY:-gcc x264_icpe imagemagick lingeling x264})  # ONLY="x264 x264_icpe" restricts the datasets
say() { echo "$(date +%H:%M) $*"; }
data=""; prefix=""
if [ -n "$LOSO" ]; then data="loso_"; prefix="loso-"; fi

train() {  # train <system> [extra arguments]; returns the container exit code
  local s=$1 tag=$prefix$tags[$1]; shift
  ssh -o BatchMode=yes $host "bash $ft/start_train.sh $data$s $tag $*" > /dev/null || return 1
  until [ "$(ssh -o BatchMode=yes $host docker inspect -f '{{.State.Running}}' ft-$tag 2>/dev/null)" = false ]; do sleep 60; done
  local code=$(ssh -o BatchMode=yes $host docker inspect -f '{{.State.ExitCode}}' ft-$tag)
  ssh -o BatchMode=yes $host "docker logs ft-$tag > $ft/logs/$tag.log 2>&1; docker rm ft-$tag" > /dev/null
  return $code
}

serve() {  # serve <model directory name>
  ssh -o BatchMode=yes $host "docker stop vllm-bench; docker rm vllm-bench; docker run -d --name vllm-bench --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -v /path/to/models:/root/.cache/vllm -e HF_HOME=/root/.cache/vllm -e HF_HUB_OFFLINE=1 -p 8000:8000 vllm/vllm-openai:v0.28.0 /root/.cache/vllm/ft/$1 --served-model-name $1 --host 0.0.0.0 --max-model-len 16384 --gpu-memory-utilization 0.85 --default-chat-template-kwargs '{\"enable_thinking\": false}'" > /dev/null
  for i in {1..90}; do curl -s -m 5 $base/models | grep -q "\"id\":\"$1\"" && return 0; sleep 20; done
  return 1
}

ssh -o BatchMode=yes $host "docker stop vllm-bench" > /dev/null  # free the GPU for training
trained=()
for s in $order; do
  say "training $s"
  if train $s; then trained+=$s; say "trained $s"
  else
    say "training $s failed, retrying with gradient checkpointing and batch 1"
    if train $s --gradient-checkpointing --batch 1 --grad-accum 16; then trained+=$s; say "trained $s"
    else say "training $s failed again"; fi
  fi
done

for s in $trained; do
  model=qwen3.5-2b-llmperf-$prefix$tags[$s]
  if serve $model; then
    say "serving $model"
    for i in 1 2 3; do
      uv run python -u -m llmperf.llm --system $s --model $model --base-url $base --variant named --inputs 60 && break
      sleep 300
    done
    say "evaluated $s"
  else say "$model did not start"; fi
done
say "FINETUNE DONE"
