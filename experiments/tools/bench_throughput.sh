#!/bin/bash
cd /root/q1-training/q1-sit-stand-stool
mkdir -p logs/bench
PY=/root/miniconda3/envs/q1-train/bin/python
for N in 64 256 1024 2048 4096; do
  LOG=logs/bench/env_${N}.log
  /usr/bin/time -f 'WALL=%e MAXRSS=%M' timeout 300 $PY -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
    --env.stage=sit --env.scene.num-envs=${N} --env.episode-length-s=30.0 \
    --agent.max-iterations=12 --agent.save-interval=999 --agent.num-steps-per-env=48 \
    --agent.seed=42 --agent.logger=tensorboard --agent.run-name=bench_${N} > $LOG 2>&1
  RC=$?
  IT=$(grep 'Iteration time:' $LOG | tail -3 | awk '{print $3}' | tr '\n' ' ')
  TS=$(grep 'Total timesteps' $LOG | tail -1 | tr -s ' ')
  MEM=$(grep -E 'MAXRSS|Error|CUDA out of memory|OutOfMemory' $LOG | tail -2 | tr '\n' ' ')
  echo "N=${N} rc=${RC} iter_times=[${IT}] ${TS} ${MEM}"
done
