#!/bin/bash
# Stage 6: small-range randomization (resume from stage 4/5 checkpoint), with GPU memory sampling.
set -o pipefail
export HOME=/root
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled
source /root/miniconda3/etc/profile.d/conda.sh
conda activate q1-train
cd /root/q1-training/q1-sit-stand-stool || exit 2

MEM_CSV=logs/train/gpu_mem_stage6.csv
(
  echo "time,memory_used_mib,util_gpu_pct"
  while true; do
    ts=$(date +%H:%M:%S)
    line=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    echo "$ts,$line"
    sleep 0.5
  done
) > "$MEM_CSV" &
SAMP=$!

python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=randomized \
  --env.scene.num-envs=32 \
  --agent.max-iterations=150 \
  --agent.save-interval=50 \
  --agent.resume=True \
  --agent.load-run='.*stand_stage45' \
  --agent.load-checkpoint='model_598.pt' \
  --agent.logger=tensorboard \
  --agent.run-name=randomized_stage6 > logs/train/stage6_rand.console.log 2>&1
code=$?

kill "$SAMP" 2>/dev/null
wait "$SAMP" 2>/dev/null
echo "EXIT=$code" >> logs/train/stage6_rand.console.log
echo "EXIT=$code"
