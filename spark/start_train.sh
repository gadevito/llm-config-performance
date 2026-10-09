#!/bin/bash
# Start the LoRA fine-tuning of Qwen3.5-2B for one system in a detached container named ft-<tag>.
#   start_train.sh <system> <tag> [extra train_lora.py arguments]
set -e
system=$1; tag=$2; shift 2
docker rm -f ft-$tag > /dev/null 2>&1 || true
docker run -d --name ft-$tag --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /path/to/models:/root/.cache/vllm -v /path/to/ft/llmperf:/ft \
  -e HF_HOME=/root/.cache/vllm -e HF_HUB_OFFLINE=1 nvcr.io/nvidia/pytorch:25.11-py3 \
  bash -c "pip install -q transformers==5.18.0 peft==0.21.2 trl==1.14.1 datasets==5.0.1 bitsandbytes flash-linear-attention \
    && pip uninstall -y -q torchao && python /ft/train_lora.py --model Qwen/Qwen3.5-2B \
    --train /ft/$system/train.jsonl --val /ft/$system/val.jsonl --out /root/.cache/vllm/ft/qwen3.5-2b-llmperf-$tag \
    --epochs 2 --batch 2 --grad-accum 8 --max-length 8192 $*"
