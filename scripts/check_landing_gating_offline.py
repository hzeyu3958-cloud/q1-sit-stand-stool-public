#!/usr/bin/env python
"""Offline recomputation of trial B landing/load gating on old replays.

Computes tracking_A (current balance-aware ref_tracking) and tracking_B
(= A * (1 - 0.40*gate*(1-quality))) for every recorded frame of existing
replay JSONs, plus synthetic unit checks. Read-only: does not touch training.

Usage:
  python scripts/check_landing_gating_offline.py --out logs/checks/landing_gating_offline.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEG = math.pi / 180.0


def _phi(row: dict) -> float:
  ex = row.get("ref_err_x", 0.0)
  ey = row.get("ref_err_y", 0.0)
  ez = row.get("ref_err_z", 0.0)
  return math.exp(-((ex / 0.12) ** 2 + (ey / 0.08) ** 2 + (ez / 0.08) ** 2))


def _tracking_a(row: dict) -> float:
  dp = row.get("down_progress")
  if dp is None:
    dp = 1.0 if int(row.get("phase", 0)) == 2 else 0.0
  phi = _phi(row)
  g = min(max(dp / 0.5, 0.0), 1.0)
  w_back = row.get("backward_pitch_rate_world_deg_s", 0.0) * DEG
  speed_ok = math.exp(-((w_back / 1.0) ** 2))
  feet_ok = 0.5 * (float(bool(row.get("left_foot"))) + float(bool(row.get("right_foot"))))
  tilt = float(row.get("torso_tilt_deg", 0.0)) * DEG
  tilt_ok = math.exp(-((tilt / 0.35) ** 2))
  quality = 0.4 * speed_ok + 0.4 * feet_ok + 0.2 * tilt_ok
  return phi * (1.0 - 0.7 * g * (1.0 - quality))


def _tracking_b(row: dict) -> tuple[float, dict]:
  a = _tracking_a(row)
  dp = row.get("down_progress")
  if dp is None:
    dp = 1.0 if int(row.get("phase", 0)) == 2 else 0.0
  gate = min(max((dp - 0.75) / 0.25, 0.0), 1.0)
  dxy = math.hypot(row.get("pelvis_local_x", 0.0), row.get("ref_err_y", 0.0))
  place = min(max((0.14 - dxy) / 0.05, 0.0), 1.0)
  load = min(max(row.get("support_frac", 0.0) / 0.20, 0.0), 1.0)
  tilt = float(row.get("torso_tilt_deg", 0.0)) * DEG
  valid = (
    bool(row.get("seat_contact"))
    and bool(row.get("left_foot"))
    and bool(row.get("right_foot"))
    and not bool(row.get("forbidden"))
    and tilt < 0.45
  )
  quality = place * load if valid else 0.0
  factor = 1.0 - 0.40 * gate * (1.0 - quality)
  return a * factor, {
    "gate": gate,
    "place": place,
    "load": load,
    "quality": quality,
    "factor": factor,
    "dxy": dxy,
    "valid": valid,
  }


def _replay_stats(path: Path) -> dict:
  d = json.loads(path.read_text(encoding="utf-8"))
  rows = d["rows"]
  n = len(rows)
  sum_a = sum_b = 0.0
  gate0 = 0
  gate0_max_diff = 0.0
  late = 0
  late_a = late_b = 0.0
  sit_rows = 0
  sit_a = sit_b = 0.0
  support_rows = 0
  sup_a = sup_b = 0.0
  for r in rows:
    a = _tracking_a(r)
    b, aux = _tracking_b(r)
    sum_a += a
    sum_b += b
    if aux["gate"] <= 0.0:
      gate0 += 1
      gate0_max_diff = max(gate0_max_diff, abs(a - b))
    else:
      late += 1
      late_a += a
      late_b += b
    if bool(r.get("sit_ok")):
      sit_rows += 1
      sit_a += a
      sit_b += b
    if bool(r.get("support_ok")):
      support_rows += 1
      sup_a += a
      sup_b += b
  full_fields = all(
    k in rows[0] for k in ("ref_err_y", "down_progress", "torso_tilt_deg")
  ) if rows else False
  return {
    "path": str(path),
    "full_fields": full_fields,
    "frames": n,
    "duration_s": d.get("duration_s"),
    "terminal": d.get("terminal"),
    "mean_tracking_A": round(sum_a / max(n, 1), 6),
    "mean_tracking_B": round(sum_b / max(n, 1), 6),
    "gate_zero_frames": gate0,
    "gate_zero_max_abs_diff": gate0_max_diff,
    "gate_positive_frames": late,
    "gate_positive_mean_A": round(late_a / max(late, 1), 6) if late else None,
    "gate_positive_mean_B": round(late_b / max(late, 1), 6) if late else None,
    "sit_ok_frames": sit_rows,
    "sit_ok_mean_A": round(sit_a / max(sit_rows, 1), 6) if sit_rows else None,
    "sit_ok_mean_B": round(sit_b / max(sit_rows, 1), 6) if sit_rows else None,
    "support_ok_frames": support_rows,
    "support_ok_mean_A": round(sup_a / max(support_rows, 1), 6) if support_rows else None,
    "support_ok_mean_B": round(sup_b / max(support_rows, 1), 6) if support_rows else None,
  }


def _row(**kw) -> dict:
  base = {
    "ref_err_x": 0.0, "ref_err_y": 0.0, "ref_err_z": 0.0,
    "down_progress": 1.0, "backward_pitch_rate_world_deg_s": 0.0,
    "left_foot": True, "right_foot": True, "torso_tilt_deg": 10.0,
    "pelvis_local_x": 0.08, "seat_contact": True, "forbidden": False,
    "support_frac": 0.25,
  }
  base.update(kw)
  return base


def _synthetic() -> dict:
  out = {}

  def b(**kw):
    v, aux = _tracking_b(_row(**kw))
    return round(v, 6), {k: (round(x, 6) if isinstance(x, float) else x) for k, x in aux.items()}

  # 1) early descent unchanged (gate=0)
  v0, a0 = b(down_progress=0.70, pelvis_local_x=0.35, support_frac=0.0, seat_contact=False, left_foot=False)
  out["early_descent_dp0.70"] = {"B": v0, "factor": a0["factor"], "gate": a0["gate"]}
  v075, a075 = b(down_progress=0.75, pelvis_local_x=0.35, support_frac=0.0)
  out["early_descent_dp0.75"] = {"B": v075, "factor": a075["factor"], "gate": a075["gate"]}
  # 2) landing place improvement at same pose
  place_cases = {}
  for x in (0.16, 0.14, 0.125, 0.10, 0.09, 0.05):
    v, aux = b(pelvis_local_x=x)
    place_cases[f"x={x}"] = {"B": v, "place": aux["place"], "factor": aux["factor"], "dxy": aux["dxy"]}
  out["place_improvement"] = place_cases
  # 3) load improvement and saturation
  load_cases = {}
  for s in (0.0, 0.05, 0.10, 0.20, 0.40, 0.90):
    v, aux = b(support_frac=s)
    load_cases[f"frac={s}"] = {"B": v, "load": aux["load"], "factor": aux["factor"]}
  out["load_improvement_and_saturation"] = load_cases
  # 4) feet off / forbidden cannot gain
  for name, kw in (
    ("feet_off_place1_load1", dict(left_foot=False, right_foot=False)),
    ("forbidden_torso", dict(forbidden=True)),
    ("lifted_one_foot", dict(left_foot=False)),
  ):
    v, aux = b(**kw)
    out[name] = {"B": v, "quality": aux["quality"], "factor": aux["factor"]}
  # 5) valid seated full place/load equals A
  out["valid_full_place_load"] = {
    "B": b(pelvis_local_x=0.05, support_frac=0.20)[0],
    "A_expected": 1.0,
  }
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--replays", nargs="*", default=[
    "logs/checks/r3_model447_replay.json",
    "logs/checks/replay_model99.json",
    "logs/checks/replay_r2_sitok148.json",
    "logs/checks/replay_reference.json",
  ])
  ap.add_argument("--out", default="logs/checks/landing_gating_offline.json")
  args = ap.parse_args()
  stats = []
  for p in args.replays:
    path = Path(p)
    if not path.exists():
      # also try Windows delivery mirror
      alt = Path("/mnt/d/Q1Sim/sit_stand_checks") / path.name
      if alt.exists():
        path = alt
      else:
        print(f"[skip] missing replay {p}")
        continue
    stats.append(_replay_stats(path))
  synth = _synthetic()
  result = {"replays": stats, "synthetic": synth}
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
  for s in stats:
    print(
      f"[replay] {Path(s['path']).name}: frames={s['frames']} "
      f"meanA={s['mean_tracking_A']} meanB={s['mean_tracking_B']} "
      f"gate0={s['gate_zero_frames']} gate0_maxdiff={s['gate_zero_max_abs_diff']} "
      f"lateA={s['gate_positive_mean_A']} lateB={s['gate_positive_mean_B']} "
      f"sitA={s['sit_ok_mean_A']} sitB={s['sit_ok_mean_B']}"
    )
  print("synthetic:", json.dumps(synth, ensure_ascii=False))
  print("saved", args.out)


if __name__ == "__main__":
  main()
