#!/bin/bash
# Wait until track A (stage1h) finishes its CURRENT trial, then restart only
# track A's optimizer so an edited stage1h_opt.py takes effect. Track B
# (stage1i, FistAssist) is never touched: its children carry "FistAssist" on
# their command line and are excluded from every kill.
# Usage: bash restart_stage1h_after_trial.sh <trial-number> [max-wait-min]
export MSYS_NO_PATHCONV=1
TRIAL="${1:?trial number}"
MAXMIN="${2:-90}"
R=/root/q1-training/q1-sit-stand-stool/logs/stage1h
PAT="trial $TRIAL (DONE|FAILED|EVAL FAILED)"
deadline=$(( $(date +%s) + MAXMIN*60 ))
while :; do
  st=$(wsl.exe -d Q1-Train --exec bash -c "grep -c -E '$PAT' $R/progress.log 2>/dev/null; pgrep -f 'stage1h_opt[.]py' | head -1" 2>&1 | tr -d '\r')
  n=$(printf '%s\n' "$st" | sed -n 1p); pid=$(printf '%s\n' "$st" | sed -n 2p)
  if [ "${n:-0}" -ge 1 ]; then break; fi
  if [ -z "$pid" ]; then echo "WAKE_REASON=A_GONE_BEFORE_RESTART (trial $TRIAL not finished)"; exit 0; fi
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "WAKE_REASON=RESTART_DEADLINE (trial $TRIAL still running)"; exit 0; fi
  sleep 10
done
echo "trigger $(date '+%T'): $(wsl.exe -d Q1-Train --exec bash -c "grep -E '$PAT' $R/progress.log | tail -1 | cut -c1-220" | tr -d '\r')"
# stop track A only: its optimizer first (so it cannot react to the kill), then
# the child it may already have started for the next trial
wsl.exe -d Q1-Train --exec bash -c "pkill -f 'stage1h_opt[.]py'; sleep 1; pkill -f 'train_sit_stand[.]py Q1-SitStand-Stool-v0'; for p in \$(pgrep -f 'evaluate_sit_stand[.]py'); do grep -q FistAssist /proc/\$p/cmdline || kill \$p; done; sleep 3; echo '--- remaining after stopping track A ---'; ps -eo pid,etime,cmd | grep -E 'stage1h_opt[.]py|stage1i_opt[.]py|train_sit_stand[.]py|evaluate_sit_stand[.]py' | cut -c1-150"
sleep 2
echo "relaunch: $(wsl.exe -d Q1-Train --exec bash /mnt/d/WSL/run_stage1h.sh | tr -d '\r')"
sleep 25
bash "D:/WSL/watch_stage1hi.sh" once
echo "WAKE_REASON=RESTARTED_A"
