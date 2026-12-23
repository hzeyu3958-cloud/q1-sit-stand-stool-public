"""rise13 acceptance criteria analyzer (实验结论 2026-12-23).

Reads evaluate_sit_stand frame_logs + eval_results and computes the strict
per-episode verdict:
  pre-go  : sit_ok continuous from t=0 to the go time, seat never left
  post-go : success achieved and NO termination until the episode end (30 s)
Usage: python q13_accept_check.py <eval_out_dir> [go_s]
"""
import glob
import json
import sys

d = sys.argv[1]
go_s = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0

npass = 0
n = 0
rows_all = []
for f in sorted(glob.glob(d + "/frame_logs/ep*.jsonl")):
  rows = [json.loads(l) for l in open(f)]
  n += 1
  ok = True
  break_at = None
  for r in rows:
    if r["t"] > go_s:
      break
    if not r["sit_ok"]:
      ok, break_at = False, ("sit_ok", r["t"])
      break
    if not r["seat_contact"]:
      ok, break_at = False, ("seat_depart", r["t"])
      break
  post = rows[-1]
  post_ok = (post["t"] >= go_s + 10.0) and not any(
    r["terminal"] for r in rows if r["t"] >= go_s
  )
  succ = any(r["phase"] == 4 and r["t"] > go_s for r in rows)
  passed = ok and post_ok and succ
  npass += passed
  print(
    "%s pre_ok=%s break=%s post30=%s success=%s -> %s"
    % (f.split("/")[-1], ok, break_at, post_ok, succ, "PASS" if passed else "FAIL")
  )
print("STRICT ACCEPTANCE: %d/%d  (line: >=16/20 both seeds)" % (npass, n))
