#!/bin/bash
cd /root/q1-training/q1-sit-stand-stool
PY=/root/miniconda3/envs/q1-train/bin/python
D=logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long
mkdir -p logs/stage1y
ev() {
  TAG=$1; ITER=$2; EPS=$3; SEED=$4
  OUT=eval_outputs/s1y_${TAG}
  rm -rf $OUT
  $PY -u scripts/evaluate_sit_stand.py --checkpoint $D/model_${ITER}.pt --stage sit \
    --episodes $EPS --seed $SEED --render false --episode-length-s 20.0 --long-target-s 15.0 \
    --out-dir $OUT --no-frame-log > logs/stage1y/eval_${TAG}.log 2>&1
  echo "== ${TAG} rc=$? seed=${SEED} eps=${EPS}"
  grep -E "^\[EP" logs/stage1y/eval_${TAG}.log | tail -3
  $PY - <<PYEOF
import json
try:
    r=json.load(open("$OUT/eval_results.json"))
    keys=["success_count","episodes","sit_hold_achieved_count","hold_pass_count","hold_15s_reached_count","median_long_sit_max_duration","max_long_sit_max_duration","failure_reason_counts"]
    print({k:r.get(k) for k in keys})
except Exception as e:
    print("no results:", e)
PYEOF
}
ev m399_s123 399 20 123
ev m399_s42 399 20 42
ev m349_s42 349 6 42
ev m299_s42 299 6 42
