#!/usr/bin/env bash
set -eo pipefail
export HOME=/root
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled
export MUJOCO_GL=egl
source /root/miniconda3/etc/profile.d/conda.sh
conda activate q1-train
cd /root/q1-training/q1-sit-stand-stool
RUN="logs/rsl_rl/q1_sit_stand_stool/2026-12-16_18-01-54_r3_sit_balance300"
mkdir -p logs/checks
ITEMS=("$@")
if [ ${#ITEMS[@]} -eq 0 ]; then
  ITEMS=("50:197" "100:247" "150:297" "200:347" "250:397" "300:447")
fi
for item in "${ITEMS[@]}"; do
  completed="${item%%:*}"
  it="${item#*:}"
  ck="${RUN}/model_${it}.pt"
  out="eval_outputs/r3_sit_balance300_eval${completed}"
  log="logs/checks/eval_r3_eval${completed}.log"
  start=$(date +%s)
  echo "=== eval completed=${completed} it=${it} start=${start} ck=${ck} ==="
  if [ ! -f "$ck" ]; then
    echo "MISSING checkpoint $ck"
    continue
  fi
  python scripts/evaluate_sit_stand.py \
    --stage sit --checkpoint "$ck" --episodes 20 \
    --seed 42 --render false --out-dir "$out" > "$log" 2>&1
  code=$?
  end=$(date +%s)
  echo "completed=${completed} it=${it} exit=${code} elapsed_s=$((end-start))"
  grep -E 'EVAL SUMMARY|sit_hold_achieved=|seat_contact_episodes=|failure_reason_counts' "$log" | tail -4 || true
done
