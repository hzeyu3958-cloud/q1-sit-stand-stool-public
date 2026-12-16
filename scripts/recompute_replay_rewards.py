#!/usr/bin/env python
"""Recompute the seat-support reward term on saved replay rows (offline).

Old rule: +2 for every frame with physical ``support_ok``.
New rule: +2 only when ``support_ok`` & ``sit_ok`` & phase == PHASE_SIT (2).

Usage:
  python scripts/recompute_replay_rewards.py \
      /mnt/d/Q1Sim/sit_stand_checks/replay_B.json \
      --out /mnt/d/Q1Sim/sit_stand_checks/replay_reward_recompute.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import tyro
from dataclasses import dataclass


PHASE_SIT = 2


@dataclass
class Args:
  replays: tuple[str, ...]
  out: str = ""
  weight: float = 2.0


def summarize_replay(path: Path, weight: float):
  d = json.loads(path.read_text(encoding="utf-8"))
  rows = d.get("rows", [])
  sup = [r for r in rows if r.get("support_ok")]
  new_ok = [
    r
    for r in sup
    if r.get("sit_ok") and int(r.get("phase", -1)) == PHASE_SIT
  ]
  old_reward = weight * len(sup)
  new_reward = weight * len(new_ok)
  # Breakdown of why support_ok frames fail the new criterion.
  no_both_feet = sum(
    1 for r in sup if not (r.get("left_foot") and r.get("right_foot"))
  )
  not_sit_ok = sum(1 for r in sup if not r.get("sit_ok"))
  not_phase_sit = sum(1 for r in sup if int(r.get("phase", -1)) != PHASE_SIT)
  return {
    "file": str(path),
    "steps": len(rows),
    "duration_s": d.get("duration_s"),
    "support_ok_frames": len(sup),
    "support_ok_times_s": [r["t"] for r in sup],
    "support_ok_frames_missing_both_feet": no_both_feet,
    "support_ok_frames_not_sit_ok": not_sit_ok,
    "support_ok_frames_phase_not_sit": not_phase_sit,
    "new_rule_paid_frames": len(new_ok),
    "old_rule_reward_points": old_reward,
    "new_rule_reward_points": new_reward,
    "reward_weight": weight,
    "max_sit_frames": d.get("sit_frames_max"),
    "support_ok_first_t_s": d.get("support_ok_first_t_s"),
  }


def main() -> None:
  args = tyro.cli(Args)
  out = [summarize_replay(Path(p), float(args.weight)) for p in args.replays]
  for s in out:
    print(json.dumps(s, ensure_ascii=False))
  if args.out:
    Path(args.out).write_text(
      json.dumps({"replays": out}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("saved ->", args.out)


if __name__ == "__main__":
  main()
