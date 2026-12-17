#!/usr/bin/env bash
# Round-4 independent 20-episode evaluations: A/B at completed rounds 50 and 100.
set -uo pipefail
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root WANDB_MODE=disabled MUJOCO_GL=egl
source /root/miniconda3/etc/profile.d/conda.sh
conda activate q1-train
mkdir -p logs/checks

run_eval() {
  local grp="$1"; local iter="$2"; local gpu="$3"
  local rd
  rd=$(ls -d logs/rsl_rl/q1_sit_stand_stool/*_r4_${grp}_100 2>/dev/null | head -1)
  local ck="${rd}/model_${iter}.pt"
  local out="eval_outputs/r4_${grp}_100_eval${iter}"
  local log="logs/checks/r4_${grp}_100_eval${iter}.log"
  if [ ! -f "$ck" ]; then echo "MISSING checkpoint $ck" > "$log"; return; fi
  local t0 t1 code
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES="$gpu" timeout 3600 python -u scripts/evaluate_sit_stand.py \
    --checkpoint "$ck" --stage sit --episodes 20 --seed 42 \
    --render false --out-dir "$out" > "$log" 2>&1
  code=$?
  t1=$(date +%s)
  echo "EVAL_EXIT=$code elapsed_s=$((t1 - t0)) checkpoint=$ck" >> "$log"
}

run_eval A 496 0 &
run_eval B 496 0 &
run_eval A 546 0 &
run_eval B 546 0 &
wait
echo "[r4-eval] ALL DONE"
