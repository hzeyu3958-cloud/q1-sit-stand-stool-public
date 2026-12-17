#!/usr/bin/env bash
set -eo pipefail
set -o pipefail
export HOME=/root
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled
export MUJOCO_GL=egl
source /root/miniconda3/etc/profile.d/conda.sh
conda activate q1-train
cd /root/q1-training/q1-sit-stand-stool
mkdir -p logs/train
LOG="logs/train/r3_sit_balance300_$(date +%Y%m%d_%H%M%S).console.log"
GMEM="logs/train/r3_sit_balance300_gpu_mem.csv"
echo "$LOG" > logs/train/r3_sit_balance300_latest_log.txt

# Sample GPU memory/utilization until training exits.
(
  while true; do
    val=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
    echo "$(date +%s),${val}"
    sleep 5
  done
) > "$GMEM" &
SMP=$!

python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=sit --env.scene.num_envs=64 \
  --env.support_reward_require_sit_ok=True \
  --env.reward_weights.backward_pitch_angvel=-0.5 \
  --env.backward_penalty_until_sit_achieved=False \
  --agent.resume=True --agent.load-run=2026-12-16_16-41-51_r2_sitok50 \
  --agent.load-checkpoint=model_148.pt --agent.seed=42 \
  --agent.num-steps-per-env=48 --agent.max-iterations=300 \
  --agent.save-interval=50 --agent.logger=tensorboard \
  --agent.run-name=r3_sit_balance300 \
  2>&1 | tee "$LOG"
code=${PIPESTATUS[0]}
kill "$SMP" 2>/dev/null || true
wait "$SMP" 2>/dev/null || true
echo "EXIT=$code" | tee -a "$LOG"
exit "$code"
