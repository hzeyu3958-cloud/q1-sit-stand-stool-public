#!/usr/bin/env bash
# Evaluate r5 A-continuation checkpoints (595/645/695/745) and r6 C checkpoints (595/645).
# Usage: run_r5_r6_eval.sh <parallel> <spec...>  spec = name:run_pattern:iter
set -uo pipefail
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root WANDB_MODE=disabled MUJOCO_GL=egl
source /root/miniconda3/etc/profile.d/conda.sh
conda activate q1-train
mkdir -p logs/checks
PAR="${1:-4}"; shift
run_eval() {
  local spec="$1"
  local name="${spec%%:*}"
  local rest="${spec#*:}"
  local pat="${rest%%:*}"
  local iter="${rest#*:}"
  local rd
  rd=$(ls -d logs/rsl_rl/q1_sit_stand_stool/*_"${pat}" 2>/dev/null | head -1)
  local ck="${rd}/model_${iter}.pt"
  local out="eval_outputs/${name}"
  local log="logs/checks/${name}.log"
  if [ ! -f "$ck" ]; then echo "MISSING $ck" > "$log"; return; fi
  local t0 t1 code
  t0=$(date +%s)
  timeout 3600 python -u scripts/evaluate_sit_stand.py \
    --checkpoint "$ck" --stage sit --episodes 20 --seed 42 \
    --render false --out-dir "$out" > "$log" 2>&1
  code=$?
  t1=$(date +%s)
  echo "EVAL_EXIT=$code elapsed_s=$((t1 - t0)) checkpoint=$ck" >> "$log"
}
export -f run_eval
printf '%s\n' "$@" | xargs -P "$PAR" -I{} bash -c 'run_eval "$@"' _ {}
echo "[r5-r6-eval] ALL DONE"
