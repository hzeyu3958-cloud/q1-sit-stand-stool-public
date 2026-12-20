#!/bin/bash
# Stage-1 Q optimizer launcher (idempotent). Starts after P round is done.
export HOME=/root
D=/root/q1-training/q1-sit-stand-stool/logs/stage1q
PIDF=$D/optimizer.pid
mkdir -p "$D"
NOW_EPOCH=$(date +%s)
START_EPOCH=$(date -d '2026-12-20 21:35:00' +%s)
END_EPOCH=$(date -d '2026-12-21 09:05:00' +%s)
if [ "$NOW_EPOCH" -lt "$START_EPOCH" ]; then echo "$(date '+%F %T') skip: before 21:35 (P round still owns GPU)"; exit 0; fi
if [ "$NOW_EPOCH" -ge "$END_EPOCH" ]; then echo "$(date '+%F %T') skip: past 09:05"; exit 0; fi
if pgrep -f '/mnt/d/WSL/stage1p_opt.py' >/dev/null 2>&1; then echo "$(date '+%F %T') skip: stage1p optimizer still running"; exit 0; fi
if [ -f "$PIDF" ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then
  echo "$(date '+%F %T') already running pid=$(cat $PIDF)"; exit 0
fi
cd /root/q1-training/q1-sit-stand-stool || exit 1
nohup /root/miniconda3/envs/q1-train/bin/python -u /mnt/d/WSL/stage1q_opt.py   --stop-trials '2026-12-21 08:30:00' --hard-stop '2026-12-21 09:00:00'   >> "$D/console.log" 2>&1 &
echo $! > "$PIDF"
echo "$(date '+%F %T') launched pid=$(cat $PIDF)"
