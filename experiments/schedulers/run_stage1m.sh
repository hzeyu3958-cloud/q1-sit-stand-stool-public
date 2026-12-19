#!/bin/bash
# Overnight stage-1 M optimizer launcher (idempotent, guarded until 09:00).
export HOME=/root
D=/root/q1-training/q1-sit-stand-stool/logs/stage1m
PIDF=$D/optimizer.pid
mkdir -p "$D"
H=$(date +%H); H=${H#0}
if [ "$H" -ge 9 ]; then echo "$(date '+%F %T') skip: past 09:00"; exit 0; fi
if [ -f "$PIDF" ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then
  echo "$(date '+%F %T') already running pid=$(cat $PIDF)"; exit 0
fi
cd /root/q1-training/q1-sit-stand-stool || exit 1
nohup /root/miniconda3/envs/q1-train/bin/python -u /mnt/d/WSL/stage1m_opt.py   --stop-trials '2026-12-20 09:00:00' --hard-stop '2026-12-20 09:30:00'   >> "$D/console.log" 2>&1 &
echo $! > "$PIDF"
echo "$(date '+%F %T') launched pid=$(cat $PIDF)"
