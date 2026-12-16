#!/usr/bin/env python
"""Analyze which condition first breaks continuous sit timing (round-4 evals).

Reads each evaluation's per-episode frame logs (frame_logs/epXX.jsonl, written
by evaluate_sit_stand.py) and writes a per-episode CSV plus summary JSON.
This is a pure offline post-processing script.

Usage:
  python scripts/analyze_r4_interrupts.py --evals eval_outputs/r4_A_100_eval496 ...
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _failing_components(frame: dict) -> list[str]:
  why: list[str] = []
  if not frame.get("seat_contact"):
    why.append("seat_contact_lost")
  if float(frame.get("support_frac", 0.0)) < 0.20:
    why.append("support_below_0.20")
  if frame.get("forbidden_torso"):
    why.append("forbidden_torso_contact")
  if frame.get("forbidden_leg"):
    why.append("forbidden_leg_contact")
  if not frame.get("both_feet"):
    why.append("feet_off_ground")
  if float(frame.get("dxy", 0.0)) >= 0.10:
    why.append("dxy_out_of_range")
  if float(frame.get("torso_tilt_rad", 0.0)) >= 0.45:
    why.append("torso_tilt_limit")
  if frame.get("terminal"):
    why.append("terminal:" + "+".join(frame["terminal"]))
  return why or ["other"]


def _primary_reason(parts: list[str]) -> str:
  for key in (
    "seat_contact_lost",
    "support_below_0.20",
    "forbidden_torso_contact",
    "forbidden_leg_contact",
    "feet_off_ground",
    "dxy_out_of_range",
    "torso_tilt_limit",
  ):
    if key in parts:
      return key
  return parts[0]


def analyze_eval(eval_dir: Path) -> tuple[list[dict], dict]:
  res = json.loads((eval_dir / "eval_results.json").read_text(encoding="utf-8"))
  rows: list[dict] = []
  reason_counts: dict[str, int] = {}
  first_break_reason_counts: dict[str, int] = {}
  dt = 0.02
  for ep in res["episodes_detail"]:
    ep_no = int(ep["episode"])
    lines = (eval_dir / "frame_logs" / f"ep{ep_no:02d}.jsonl").read_text(
      encoding="utf-8"
    ).splitlines()
    frames = [json.loads(x) for x in lines if x.strip()]
    sit = [bool(f.get("sit_ok")) for f in frames]

    first_sit_idx = next((i for i, v in enumerate(sit) if v), None)
    first_break_idx = None
    first_break_parts: list[str] = []
    if first_sit_idx is not None:
      for i in range(first_sit_idx + 1, len(sit)):
        if not sit[i]:
          first_break_idx = i
          first_break_parts = _failing_components(frames[i])
          break

    # longest continuous sit_ok run
    best_start = best_len = 0
    cur_start = None
    for i, v in enumerate(sit + [False]):
      if i < len(sit) and v and cur_start is None:
        cur_start = i
      elif (i == len(sit) or not v) and cur_start is not None:
        length = i - cur_start
        if length > best_len:
          best_len, best_start = length, cur_start
        cur_start = None
    run_break_idx = best_start + best_len if best_len else None
    run_break_parts: list[str] = []
    run_break_time = None
    if run_break_idx is not None:
      if run_break_idx < len(frames):
        run_break_parts = _failing_components(frames[run_break_idx])
        run_break_time = frames[run_break_idx]["t"]
      else:
        run_break_parts = ["episode_end_while_sit_ok"]
        run_break_time = frames[-1]["t"] if frames else None

    first_reason = _primary_reason(first_break_parts) if first_break_parts else None
    run_reason = _primary_reason(run_break_parts) if run_break_parts else None
    if first_reason:
      first_break_reason_counts[first_reason] = (
        first_break_reason_counts.get(first_reason, 0) + 1
      )
    if run_reason:
      reason_counts[run_reason] = reason_counts.get(run_reason, 0) + 1
    rows.append(
      {
        "eval": eval_dir.name,
        "episode": ep_no,
        "pass": ep["success"],
        "sit_hold_achieved": ep["ever_sit_achieved"],
        "episode_time_s": ep["episode_time"],
        "terminal_reasons": "|".join(ep.get("terminal_reasons", [])),
        "first_sit_ok_time_s": None if first_sit_idx is None else frames[first_sit_idx]["t"],
        "first_interrupt_time_s": None if first_break_idx is None else frames[first_break_idx]["t"],
        "first_interrupt_reason": first_reason,
        "first_interrupt_components": "|".join(first_break_parts),
        "longest_sit_run_start_s": None if not best_len else frames[best_start]["t"],
        "longest_sit_run_frames": best_len,
        "longest_sit_run_s": round(best_len * dt, 3),
        "longest_run_break_time_s": run_break_time,
        "longest_run_break_reason": run_reason,
        "longest_run_break_components": "|".join(run_break_parts),
        "first_effective_support_time_s": ep.get("first_effective_support_time_s"),
        "first_enter_xy_range_time_s": ep.get("first_enter_xy_range_time_s"),
        "first_all_sit_conditions_time_s": ep.get("first_all_sit_conditions_time_s"),
        "mutex_fail_frames": ep.get("mutex_fail_frames"),
      }
    )
  summary = {
    "eval": str(eval_dir),
    "episodes": len(rows),
    "pass": sum(1 for r in rows if r["pass"]),
    "sit_hold_achieved": sum(1 for r in rows if r["sit_hold_achieved"]),
    "median_longest_sit_run_s": round(
      sorted(r["longest_sit_run_s"] for r in rows)[len(rows) // 2], 3
    ) if rows else 0.0,
    "max_longest_sit_run_s": max((r["longest_sit_run_s"] for r in rows), default=0.0),
    "first_interrupt_reason_counts": first_break_reason_counts,
    "longest_run_break_reason_counts": reason_counts,
  }
  return rows, summary


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--evals", nargs="+", required=True)
  ap.add_argument("--csv", default="logs/checks/r4_interrupt_analysis.csv")
  ap.add_argument("--out", default="logs/checks/r4_interrupt_analysis.json")
  args = ap.parse_args()
  all_rows: list[dict] = []
  summaries = []
  for p in args.evals:
    d = Path(p)
    if not (d / "eval_results.json").exists():
      print("skip missing", d)
      continue
    rows, summ = analyze_eval(d)
    all_rows.extend(rows)
    summaries.append(summ)
  if all_rows:
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
      w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
      w.writeheader()
      for r in all_rows:
        r2 = dict(r)
        r2["mutex_fail_frames"] = json.dumps(r["mutex_fail_frames"])
        w.writerow(r2)
  Path(args.out).write_text(
    json.dumps({"summaries": summaries, "rows": len(all_rows)}, indent=2, ensure_ascii=False),
    encoding="utf-8",
  )
  for s in summaries:
    print(json.dumps(s, ensure_ascii=False))
  print("saved", args.csv, args.out)


if __name__ == "__main__":
  main()
