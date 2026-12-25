#!/bin/bash
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
RUN_DIR=logs/rsl_rl/q1_sit_stand_stool/2026-12-25_13-27-32_s1a_DP1b
LOG=logs/stage1a/DP1b_eval.log
: > $LOG
for k in 10 20 30 40 50 60 70 80 90 100; do
  it=$((1245 + k - 1))
  CK=$RUN_DIR/model_${it}.pt
  OUT=eval_outputs/q13_DP1b_iter${k}_s5_n64.json
  if [ ! -f "$CK" ]; then echo "[iter $k] MISSING $CK" >> $LOG; continue; fi
  echo "[iter $k] ckpt=$CK" >> $LOG
  /root/miniconda3/envs/q1-train/bin/python -u experiments/tools/q13_fullchain_baseline.py     --seed 5 --episodes 64 --out $OUT --rise_ckpt /root/q1-training/q1-sit-stand-stool/$CK     2>&1 | grep '^\[fullchain\]' >> $LOG
done
echo DONE >> $LOG
