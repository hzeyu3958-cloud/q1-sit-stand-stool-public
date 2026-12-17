#!/bin/bash
# 单轮训练 + 显存采样
set -o pipefail
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled
export HOME=/root
PY=/root/miniconda3/envs/q1-train/bin/python
cd /root/q1-training/qyro_rl_mjlab

task=Q1-Tracking-No-State-Estimation
run="gpu_check_$(date +%Y%m%d_%H%M%S)"
mkdir -p /root/q1-training/checks
log="/root/q1-training/checks/$run.log"
mem="/root/q1-training/checks/$run.gpu_mem.csv"
echo "$run" > /root/q1-training/checks/last_run.txt

echo "=== RUN=$run ==="

# 采样器：每 0.5s 采一次显存
(
  echo "time,memory_used_mib,util_gpu_pct" > "$mem"
  while true; do
    ts=$(date +%H:%M:%S)
    line=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    echo "$ts,$line" >> "$mem"
    sleep 0.5
  done
) &
sampler=$!

$PY -u scripts/train.py "$task" \
  --motion-file=src/assets/motions/q1/q1_getUp.npz \
  --env.scene.num-envs=4 \
  --agent.max-iterations=1 \
  --agent.save-interval=1 \
  --agent.logger=tensorboard \
  --agent.run-name="$run" 2>&1 | tee "$log"
code=${PIPESTATUS[0]}

kill "$sampler" 2>/dev/null
wait "$sampler" 2>/dev/null

echo "train_exit=$code" | tee /root/q1-training/checks/last_exit.txt
exit "$code"
