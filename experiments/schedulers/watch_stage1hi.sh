#!/bin/bash
# Night watcher for the two parallel stage-1 optimizers
#   A = stage1h  (main task, landing-impact fixes)
#   B = stage1i  (fist-assist control experiment)
# Polls WSL every POLL_S seconds and EXITS -- which wakes the agent -- only
# when something needs a decision:
#   BOTH_GONE      both optimizers exited (finished, or WSL went down)
#   X_CRASHED      an optimizer is gone before it wrote DONE
#   X_STALLED      an optimizer is alive but has had no train/eval child for
#                  STALL_S seconds
#   LOW_MEM        WSL "available" memory below MIN_AVAIL_MB on two polls
#   FIRST_TRAIN    (mode=first) both tracks logged >= NEED_IT iterations, i.e.
#                  the shared-GPU training speed can be measured
#   FIRST_TRIALS_DONE (mode=firstdone) both tracks finished their first
#                  training trial (DONE or FAILED) -- end-to-end pipeline check
#   X_TRIAL_FAILED a new "FAILED" training/eval line appeared in a progress.log
#   X_TRAIN_CRASHED a new trial record has a non-zero train_rc (the optimizer
#                  silently evaluates the last saved checkpoint in that case)
#   DEADLINE       wall-clock deadline reached
# Usage: bash watch_stage1hi.sh [once|first|firstdone|normal] [HH:MM]
export MSYS_NO_PATHCONV=1
MODE="${1:-normal}"
DEADLINE_HM="${2:-10:30}"
POLL_S=300
STALL_S=720
MIN_AVAIL_MB=450
NEED_IT=60

read -r -d '' SNIP <<'EOF'
R=/root/q1-training/q1-sit-stand-stool/logs
echo "UP=$(cut -d. -f1 /proc/uptime)"
echo "A=$(pgrep -f 'stage1h_opt[.]py' | head -1)"
echo "B=$(pgrep -f 'stage1i_opt[.]py' | head -1)"
tb=$(pgrep -f 'train_sit_stand[.]py.*FistAssist' | wc -l); tt=$(pgrep -f 'train_sit_stand[.]py' | wc -l)
eb=$(pgrep -f 'evaluate_sit_stand[.]py.*FistAssist' | wc -l); et=$(pgrep -f 'evaluate_sit_stand[.]py' | wc -l)
echo "CA=$((tt-tb+et-eb))"; echo "CB=$((tb+eb))"
[ -f $R/stage1h/DONE ] && echo DA=1 || echo DA=0
[ -f $R/stage1i/DONE ] && echo DB=1 || echo DB=0
[ -f $R/stage1h/STOP ] && echo SA=1 || echo SA=0
[ -f $R/stage1i/STOP ] && echo SB=1 || echo SB=0
# finished training trials (DONE or FAILED) and failed ones, per track
echo "XH=$(grep -c -E 'trial [0-9]+ (DONE|FAILED|EVAL FAILED)' $R/stage1h/progress.log 2>/dev/null)"
echo "XI=$(grep -c -E 'trial [0-9]+ (DONE|FAILED|EVAL FAILED)' $R/stage1i/progress.log 2>/dev/null)"
echo "FH=$(grep -c 'FAILED' $R/stage1h/progress.log 2>/dev/null)"
echo "FI=$(grep -c 'FAILED' $R/stage1i/progress.log 2>/dev/null)"
# training processes that exited with a non-zero code (e.g. CUDA fault)
echo "RH=$(grep -c -E '"train_rc": (-[0-9]|[1-9])' $R/stage1h/trials.jsonl 2>/dev/null)"
echo "RI=$(grep -c -E '"train_rc": (-[0-9]|[1-9])' $R/stage1i/trials.jsonl 2>/dev/null)"
for t in h i; do
  echo "P$t=$(tail -1 $R/stage1$t/progress.log 2>/dev/null | cut -c1-170)"
  f=$(ls -t $R/stage1$t/train_*.log 2>/dev/null | head -1)
  if [ -n "$f" ]; then
    echo "IT$t=$(grep -a -c 'Time elapsed' "$f")"
    echo "T$t=$(grep -a -E 'Iteration time|Time elapsed|ETA' "$f" | tail -3 | sed 's/\x1b\[[0-9;]*m//g' | tr -s ' ' | tr '\n' '|')"
  else
    echo "IT$t=0"; echo "T$t=-"
  fi
done
echo "GPU=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
echo "AVAIL=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"
echo "WALL=$(date '+%F %T')"
EOF

status() { wsl.exe -d Q1-Train --exec bash -c "$SNIP" 2>&1 | tr -d '\r'; }

if [ "$MODE" = "once" ]; then status; exit 0; fi

DEADLINE=$(date -d "2026-12-19 $DEADLINE_HM:00" +%s)
stallA=0; stallB=0; lowmem=0
first=1
while :; do
  out=$(status)
  eval "$(printf '%s\n' "$out" | grep -E '^(A|B|CA|CB|DA|DB|ITh|ITi|AVAIL|XH|XI|FH|FI|RH|RI)=')"
  # failures already in the log when the watch starts are not news
  if [ $first = 1 ]; then FH0=${FH:-0}; FI0=${FI:-0}; RH0=${RH:-0}; RI0=${RI:-0}; first=0; fi
  reason=""
  [ -z "$A" ] && [ -z "$B" ] && reason=BOTH_GONE
  if [ -z "$reason" ]; then
    [ -z "$A" ] && [ "$DA" != "1" ] && reason=A_CRASHED
    [ -z "$B" ] && [ "$DB" != "1" ] && reason=B_CRASHED
  fi
  if [ -z "$reason" ]; then
    if [ -n "$A" ] && [ "$CA" = "0" ]; then stallA=$((stallA+POLL_S)); else stallA=0; fi
    if [ -n "$B" ] && [ "$CB" = "0" ]; then stallB=$((stallB+POLL_S)); else stallB=0; fi
    [ $stallA -ge $STALL_S ] && reason=A_STALLED
    [ $stallB -ge $STALL_S ] && reason=B_STALLED
  fi
  if [ -z "$reason" ]; then
    if [ "${AVAIL:-9999}" -lt $MIN_AVAIL_MB ]; then lowmem=$((lowmem+1)); else lowmem=0; fi
    [ $lowmem -ge 2 ] && reason=LOW_MEM
  fi
  if [ -z "$reason" ] && [ "$MODE" = "first" ]; then
    if [ "${ITh:-0}" -ge $NEED_IT ] && [ "${ITi:-0}" -ge $NEED_IT ]; then reason=FIRST_TRAIN; fi
  fi
  # a training/eval failure line that appeared since the watch started
  if [ -z "$reason" ]; then
    [ "${FH:-0}" -gt "$FH0" ] && reason=A_TRIAL_FAILED
    [ "${FI:-0}" -gt "$FI0" ] && reason=B_TRIAL_FAILED
  fi
  if [ -z "$reason" ]; then
    [ "${RH:-0}" -gt "$RH0" ] && reason=A_TRAIN_CRASHED
    [ "${RI:-0}" -gt "$RI0" ] && reason=B_TRAIN_CRASHED
  fi
  if [ -z "$reason" ] && [ "$MODE" = "firstdone" ]; then
    if [ "${XH:-0}" -ge 1 ] && [ "${XI:-0}" -ge 1 ]; then reason=FIRST_TRIALS_DONE; fi
  fi
  [ "$(date +%s)" -ge "$DEADLINE" ] && reason=DEADLINE
  [ -n "$reason" ] && break
  sleep $POLL_S
done
echo "WAKE_REASON=$reason (mode=$MODE, deadline=$DEADLINE_HM)"
printf '%s\n' "$out"
exit 0
