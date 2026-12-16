#!/usr/bin/env python
"""Calibrate the effective-weight-bearing criterion with static poses.

Four cases required by the retrain checklist:
  hover (悬空), stable weight bearing (稳定承重), edge rub (擦边), knee/torso hit (膝撞).

Writes logs/checks/support_calibration.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from sit_stand.config import SitStandEnvCfg, apply_stage_defaults  # noqa: E402
from sit_stand.mdp import state as sm  # noqa: E402

DEG = math.pi / 180.0


def main() -> None:
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  assert isinstance(cfg, SitStandEnvCfg)
  apply_stage_defaults(cfg, "full")
  cfg.scene.num_envs = 1
  cfg.seed = 42
  for g in cfg.observations.values():
    g.enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0" if torch.cuda.is_available() else "cpu", render_mode=None)
  robot = env.scene["robot"]
  idx = {n: i for i, n in enumerate(robot.joint_names)}
  rows = []
  try:
    env.reset()
    weight = float(sm.robot_weight(env)[0].item())
    print(f"robot weight = {weight:.1f} N (mass {weight/9.81:.2f} kg)")

    def place(rx, rz, hp, kn, ap, label, category):
      q = robot.data.default_joint_pos.clone()
      for side in ("left", "right"):
        q[0, idx[f"{side}_hip_pitch_joint"]] = hp
        q[0, idx[f"{side}_knee_joint"]] = kn
        q[0, idx[f"{side}_ankle_pitch_joint"]] = ap
      root = torch.zeros((1, 13), device=env.device)
      root[0, 0] = rx; root[0, 2] = rz; root[0, 3] = 1.0
      robot.write_root_state_to_sim(root)
      robot.write_joint_state_to_sim(q, torch.zeros_like(q))
      sm._refresh_contacts(env)
      m = sm.compute_metrics(env)
      row = {
        "label": label,
        "category": category,
        "pose": {"rx": rx, "rz": rz, "hip_deg": round(hp / DEG, 1),
                 "knee_deg": round(kn / DEG, 1), "ankle_deg": round(ap / DEG, 1)},
        "seat_contact": bool(m["seat_contact"][0].item()),
        "support_force_N": round(float(m["seat_support_force"][0].item()), 2),
        "support_frac": round(float(m["support_frac"][0].item()), 4),
        "support_ok": bool(m["support_ok"][0].item()),
        "forbidden_torso": bool(m["forbidden_torso_contact"][0].item()),
        "forbidden_leg": bool(m["forbidden_leg_contact"][0].item()),
        "seat_penetration_m": round(float(m["seat_penetration"][0].item()), 5),
        "dxy": round(float(m["dxy"][0].item()), 4),
        "both_feet": bool(m["both_feet"][0].item()),
        "sit_ok": bool(m["sit_ok"][0].item()),
        "torso_tilt": round(float(m["torso_tilt"][0].item()), 4),
      }
      rows.append(row)
      print(
        f"[{category}] {label}: contact={row['seat_contact']} F={row['support_force_N']}N "
        f"frac={row['support_frac']} support_ok={row['support_ok']} "
        f"forb_torso={row['forbidden_torso']} forb_leg={row['forbidden_leg']} "
        f"pen={row['seat_penetration_m']} dxy={row['dxy']} sit_ok={row['sit_ok']}"
      )

    # 1) hover: standing upright, no seat contact
    place(0.0, 0.42, -0.09, 0.22, -0.13, "standing_no_contact", "hover")
    # 2) stable weight bearing: seated IK pose at x=-0.16, z=0.33
    place(-0.16, 0.33, -65.5 * DEG, 77.0 * DEG, -11.5 * DEG, "seated_ik_pose", "stable_weight_bearing")
    # 3) edge rub: shift pelvis forward off the seat front edge / shallow graze
    for dx in (0.005, 0.010, 0.015, 0.020):
      place(-0.16 + dx, 0.33, -65.5 * DEG, 77.0 * DEG, -11.5 * DEG, f"seated_shift_{dx*1000:.0f}mm", "edge_rub")
    for dz in (0.002, 0.005):
      place(-0.14, 0.33 - dz, -65.5 * DEG, 77.0 * DEG, -11.5 * DEG, f"shift_20mm_down_{dz*1000:.0f}mm", "edge_rub")
    for dz in (0.005, 0.010, 0.015):
      place(-0.13, 0.33 - dz, -65.5 * DEG, 77.0 * DEG, -11.5 * DEG, f"shift_30mm_down_{dz*1000:.0f}mm", "edge_rub")
    # 4) knee/torso hit: deep old pose with knees into the seat front
    place(-0.22, 0.27, -84.0 * DEG, 84.0 * DEG, -6.0 * DEG, "deep_pose_knee_hit", "knee_hit")

    out_path = ROOT / "logs" / "checks" / "support_calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
      json.dumps({"robot_weight_N": round(weight, 2),
                  "support_frac_min": float(cfg.thresholds.support_frac_min),
                  "rows": rows}, indent=2, ensure_ascii=False),
      encoding="utf-8",
    )
    print("saved ->", out_path)
  finally:
    env.close()


if __name__ == "__main__":
  main()
