#!/usr/bin/env python
"""Offline check of the balance-quality ref_tracking reward (no training).

Computes the old Phi and the new balance-modulated tracking term on:
  * synthetic cases (stable seated, standing still, fast backward fall,
    single-foot lift, single-foot lift + backward rotation);
  * saved replay rows (when given), using ref_err, world torso pitch rate,
    feet contact, torso tilt and down_progress recorded in the JSON.
All outputs are unweighted 0..1 tracking values; the reward manager applies
weight 2.0 once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tyro
from dataclasses import dataclass


@dataclass
class Args:
  replays: tuple[str, ...] = ()
  out: str = "logs/checks/balance_tracking_offline.json"
  down_time_s: float = 2.0


def smoothstep(u: np.ndarray) -> np.ndarray:
  u = np.clip(u, 0.0, 1.0)
  return u * u * (3.0 - 2.0 * u)


def tracking_values(
  ref_err,
  w_back_rad_s,
  feet_fraction,
  torso_tilt_rad,
  down_progress,
  *,
  g_clip_denom=0.5,
  speed_sigma=1.0,
  tilt_sigma=0.35,
  w_speed=0.4,
  w_feet=0.4,
  w_tilt=0.2,
  max_suppress=0.7,
):
  ref_err = np.asarray(ref_err, dtype=np.float64)
  w_back = np.asarray(w_back_rad_s, dtype=np.float64)
  feet = np.asarray(feet_fraction, dtype=np.float64)
  tilt = np.asarray(torso_tilt_rad, dtype=np.float64)
  dp = np.asarray(down_progress, dtype=np.float64)
  phi = np.exp(
    -(
      (ref_err[..., 0] / 0.12) ** 2
      + (ref_err[..., 1] / 0.08) ** 2
      + (ref_err[..., 2] / 0.08) ** 2
    )
  )
  g = np.clip(dp / g_clip_denom, 0.0, 1.0)
  speed_ok = np.exp(-((w_back / speed_sigma) ** 2))
  tilt_ok = np.exp(-((tilt / tilt_sigma) ** 2))
  quality = w_speed * speed_ok + w_feet * feet + w_tilt * tilt_ok
  new = phi * (1.0 - max_suppress * g * (1.0 - quality))
  return phi, new, quality, g


def analyze_replay(path: Path, down_time_s: float):
  d = json.loads(path.read_text(encoding="utf-8"))
  rows = d.get("rows", [])
  if not rows:
    return None
  t = np.array([r["t"] for r in rows], dtype=np.float64)
  ref = np.array(
    [
      [
        r.get("ref_err_x", 0.0),
        r.get("ref_err_y", 0.0),
        r.get("ref_err_z", 0.0),
      ]
      for r in rows
    ],
    dtype=np.float64,
  )
  # world torso rate in rows is signed (forward +); backward rate = max(-w,0)
  w = np.array(
    [max(-float(r.get("torso_pitch_rate_world_deg_s", 0.0)), 0.0) for r in rows]
  ) * np.pi / 180.0
  feet = np.array(
    [
      0.5 * (float(r.get("left_foot", False)) + float(r.get("right_foot", False)))
      for r in rows
    ]
  )
  tilt = np.array(
    [
      np.deg2rad(
        float(r.get("torso_tilt_deg", abs(float(r.get("torso_pitch_deg", 0.0)))))
      )
      for r in rows
    ]
  )
  if "down_progress" in rows[0]:
    dp = np.array([float(r.get("down_progress", 0.0)) for r in rows])
  else:
    dp = smoothstep(t / down_time_s)
  old, new, quality, g = tracking_values(ref, w, feet, tilt, dp)
  return {
    "file": str(path),
    "steps": len(rows),
    "mean_old_phi": round(float(old.mean()), 4),
    "mean_new_tracking": round(float(new.mean()), 4),
    "min_new_tracking": round(float(new.min()), 4),
    "first5_mean_old": round(float(old[:5].mean()), 4),
    "first5_mean_new": round(float(new[:5].mean()), 4),
    "last5_mean_old": round(float(old[-5:].mean()), 4),
    "last5_mean_new": round(float(new[-5:].mean()), 4),
  }


def main() -> None:
  args = tyro.cli(Args)
  # ---- synthetic cases (single state at down_progress=1 unless noted) ----
  def one(name, ref, w, feet, tilt, dp=1.0):
    old, new, q, g = tracking_values(ref, w, feet, tilt, dp)
    return {
      "name": name,
      "ref_err_xyz": list(ref),
      "w_back_rad_s": float(w),
      "feet_fraction": float(feet),
      "torso_tilt_rad": float(tilt),
      "down_progress": float(dp),
      "old_phi": round(float(old), 4),
      "new_tracking": round(float(new), 4),
      "quality": round(float(q), 4),
      "g": round(float(g), 4),
      "weighted_x2_new": round(2.0 * float(new), 4),
    }

  cases = [
    one("stable_seated (same pose, no backward rate, both feet, upright)",
        (0.0, 0.0, 0.0), 0.0, 1.0, 0.0),
    one("fast_backward_fall (same pose, w_back=3 rad/s, feet lifted, tilt=0.5)",
        (0.0, 0.0, 0.0), 3.0, 0.0, 0.5),
    one("single_foot_lift_stable (same pose, no rate, one foot, upright)",
        (0.0, 0.0, 0.0), 0.0, 0.5, 0.0),
    one("single_foot_lift_reclining (same pose, w_back=2 rad/s, one foot, tilt=0.3)",
        (0.0, 0.0, 0.0), 2.0, 0.5, 0.3),
    one("standing_still_t0.5s (ref target moved, no motion, both feet upright)",
        (0.0, 0.0, 0.0), 0.0, 1.0, 0.0, dp=float(smoothstep(np.array([0.5 / args.down_time_s]))[0])),
    one("standing_still_t1.0s (half-way ref target, no motion)",
        tuple(smoothstep(np.array([1.0 / args.down_time_s]))[0] * np.array([-0.16, 0.0, -0.09])),
        0.0, 1.0, 0.0, dp=float(smoothstep(np.array([1.0 / args.down_time_s]))[0])),
    one("standing_still_t1.5s (75% ref target, no motion)",
        tuple(smoothstep(np.array([1.5 / args.down_time_s]))[0] * np.array([-0.16, 0.0, -0.09])),
        0.0, 1.0, 0.0, dp=float(smoothstep(np.array([1.5 / args.down_time_s]))[0])),
    one("standing_still_t2.0s (seated ref target, no motion)",
        (-0.16, 0.0, -0.09), 0.0, 1.0, 0.0, dp=1.0),
  ]

  # ---- full 3 s standing-still analytic rollout vs 3 s stable seated pose ----
  dt = 0.02
  tt = np.arange(1, int(round(3.0 / dt)) + 1) * dt
  dp_t = smoothstep(tt / args.down_time_s)
  # Robot stays at stand_local: ref_err = ref_down - stand = s_down*(seat-stand)
  ref_still = dp_t[:, None] * np.array([-0.16, 0.0, -0.09])[None, :]
  old_still, new_still, _, _ = tracking_values(
    ref_still, np.zeros_like(tt), np.ones_like(tt), np.zeros_like(tt), dp_t
  )
  # Stable seated for whole 3 s (approx after already sitting; only score at dp=1)
  old_seat, new_seat, _, _ = tracking_values(
    np.zeros((len(tt), 3)), np.zeros_like(tt), np.ones_like(tt),
    np.zeros_like(tt), np.ones_like(tt),
  )
  analytic = {
    "standing_still_3s_mean_old_phi": round(float(old_still.mean()), 4),
    "standing_still_3s_mean_new_tracking": round(float(new_still.mean()), 4),
    "standing_still_3s_first5_mean_new": round(float(new_still[:5].mean()), 4),
    "standing_still_3s_last5_mean_new": round(float(new_still[-5:].mean()), 4),
    "stable_seated_3s_mean_new_tracking": round(float(new_seat.mean()), 4),
    "note": (
      "Standing still gets only the decaying Phi of the time-driven reference; "
      "once the reference has moved to the seat (t>~1.5 s) tracking is low, "
      "while a stable seated pose scores 1.0. The balance quality only "
      "suppresses Phi near/after the seat (g>0); it does not add a constant bonus."
    ),
  }

  # ---- saved replays ----
  replay_rows = []
  for p in args.replays:
    res = analyze_replay(Path(p), args.down_time_s)
    if res is not None:
      replay_rows.append(res)

  out = {"cases": cases, "analytic_3s": analytic, "replays": replay_rows}
  print(json.dumps(out, indent=2, ensure_ascii=False))
  out_path = Path(args.out)
  if not out_path.is_absolute():
    out_path = Path(__file__).resolve().parents[1] / out_path
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
  print("saved ->", out_path)


if __name__ == "__main__":
  main()
