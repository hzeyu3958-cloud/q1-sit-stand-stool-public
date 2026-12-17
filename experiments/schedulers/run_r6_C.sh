#!/usr/bin/env bash
set -uo pipefail
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
source /root/miniconda3/etc/profile.d/conda.sh
conda activate q1-train
mkdir -p logs/train logs/r6
(
  while true; do
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader
    sleep 5
  done
) > logs/r6/C100_gpu_mem.csv 2>/dev/null &
GP=$!
trap 'kill $GP 2>/dev/null || true' EXIT
timeout 3600 python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=sit --env.scene.num_envs=64 \
  --agent.max-iterations=100 --agent.save-interval=50 \
  --agent.num-steps-per-env=48 --agent.seed=42 \
  --agent.resume=True --agent.load-run=r6_C_start \
  --agent.load-checkpoint=model_546.pt \
  --env.reward_weights.load_dense=3.0 \
  --env.reward_weights.sit_progress=6.0 \
  --env.ankle_cap.enabled=True \
  --agent.logger=tensorboard --agent.run-name=r6_C_load_ankle100 \
  > logs/train/r6_C_load_ankle100.console.log 2>&1
echo "EXIT=$?" >> logs/train/r6_C_load_ankle100.console.log
tail -1 logs/train/r6_C_load_ankle100.console.log
