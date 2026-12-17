#!/usr/bin/env bash
# Round-4 A/B 100-iteration comparison from model_447.pt (independent copies).
set -uo pipefail
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
source /root/miniconda3/etc/profile.d/conda.sh
conda activate q1-train

mkdir -p logs/train logs/r4_ab

# GPU memory sampler (5 s interval) in background
(
  while true; do
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader
    sleep 5
  done
) > logs/r4_ab/gpu_mem_samples.csv 2>/dev/null &
GPU_PID=$!
trap 'kill $GPU_PID 2>/dev/null || true' EXIT

run_one() {
  local grp="$1"; local flag="$2"
  local log="logs/train/r4_${grp}_100.console.log"
  local start_code
  if [ "$grp" = "A" ]; then
    timeout 3600 python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
      --env.stage=sit --env.scene.num_envs=64 \
      --agent.max-iterations=100 --agent.save-interval=50 \
      --agent.num-steps-per-env=48 --agent.seed=42 \
      --agent.resume=True --agent.load-run="r4_${grp}_start" \
      --agent.load-checkpoint=model_447.pt \
      --agent.logger=tensorboard --agent.run-name="r4_${grp}_100" \
      > "$log" 2>&1
  else
    timeout 3600 python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
      --env.stage=sit --env.scene.num_envs=64 \
      --agent.max-iterations=100 --agent.save-interval=50 \
      --agent.num-steps-per-env=48 --agent.seed=42 \
      --agent.resume=True --agent.load-run="r4_${grp}_start" \
      --agent.load-checkpoint=model_447.pt \
      --env.landing_gating.enabled=True \
      --agent.logger=tensorboard --agent.run-name="r4_${grp}_100" \
      > "$log" 2>&1
  fi
  echo "EXIT=$?" >> "$log"
  echo "[r4] group ${grp} done: $(tail -1 "$log")"
}

run_one A default
run_one B gating
echo "[r4] ALL DONE"
