#!/bin/bash
cd /root/q1-training/q1-sit-stand-stool
PY=/root/miniconda3/envs/q1-train/bin/python
run() {
  N=$1; NC=$2; NJ=$3; TAG=$4
  LOG=logs/bench/env_${TAG}.log
  EXTRA=""
  if [ "$NC" != "0" ]; then EXTRA="--env.sim.nconmax=${NC} --env.sim.njmax=${NJ}"; fi
  /usr/bin/time -f 'WALL=%e MAXRSS=%M' timeout 300 $PY -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
    --env.stage=sit --env.scene.num-envs=${N} --env.episode-length-s=30.0 \
    --agent.max-iterations=12 --agent.save-interval=999 --agent.num-steps-per-env=48 \
    --agent.seed=42 --agent.logger=tensorboard --agent.run-name=bench_${TAG} ${EXTRA} > $LOG 2>&1
  RC=$?
  IT=$(grep 'Iteration time:' $LOG | tail -3 | awk '{print $3}' | tr '\n' ' ')
  MEM=$(grep -E 'MAXRSS|Error|CUDA out of memory|OutOfMemory' $LOG | tail -2 | tr '\n' ' ')
  echo "TAG=${TAG} N=${N} ncon=${NC} nj=${NJ} rc=${RC} iter_times=[${IT}] ${MEM}"
}
run 1536 0 0 1536
run 2048 60 120 2048_c60_j120
run 2048 100 200 2048_c100_j200
run 3072 60 120 3072_c60_j120
