#!/usr/bin/env python
"""Free-base open-loop playback of the time-driven reference pose.

Action is the residual around the reference pose, so sending action = 0 makes
the joint targets follow the reference exactly (no policy, no balance
feedback). This checks whether a reference path is dynamically trackable:
foot-off time, backward pitch, support, seat penetration, wrist clearance.

Reference overrides allow quick single-variable comparisons (retrain checklist
section 3): leg coordination before contact vs arm-forward avoidance.

Usage:
  python scripts/play_reference.py --stage sit --seconds 2.5 --out logs/checks/ref_default.json
  python scripts/play_reference.py --stage sit --seated_local_x 0.09 --seated_pelvis_z 0.30 \
      --hip_deg -71.5 --knee_deg 96.5 --ankle_deg -25 --out logs/checks/ref_legs.json
  python scripts/play_reference.py --stage sit --arm_forward -1.0 --out logs/checks/ref_arm.json
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import tyro  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from sit_stand.config import SitStandEnvCfg, apply_stage_defaults  # noqa: E402
from sit_stand.mdp.state import compute_metrics, get_state  # noqa: E402

DEG = math.pi / 180.0


@dataclass
class Args:
  stage: str = "sit"
  seconds: float = 2.5
  out: str = "logs/checks/reference_playback.json"
  render: str = "false"
  # optional reference overrides (None = keep ReferenceCfg defaults)
  seated_local_x: float | None = None
  seated_pelvis_z: float | None = None
  hip_deg: float | None = None
  knee_deg: float | None = None
  ankle_deg: float | None = None
  arm_forward: float | None = None


def main() -> None:
  args = tyro.cli(Args)
  render = args.render.lower() in ("true", "1", "yes")
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  assert isinstance(cfg, SitStandEnvCfg)
  apply_stage_defaults(cfg, args.stage)
  r = cfg.reference
  if args.seated_local_x is not None:
    r.seated_local_x = args.seated_local_x
  if args.seated_pelvis_z is not None:
    r.seated_pelvis_z = args.seated_pelvis_z
  if args.hip_deg is not None:
    r.seated_hip_pitch = args.hip_deg * DEG
  if args.knee_deg is not None:
    r.seated_knee = args.knee_deg * DEG
  if args.ankle_deg is not None:
    r.seated_ankle_pitch = args.ankle_deg * DEG
  if args.arm_forward is not None:
    r.arm_forward_rad = args.arm_forward
  cfg.scene.num_envs = 1
  cfg.auto_reset = False
  cfg.seed = 42
  for g in cfg.observations.values():
    g.enable_corruption = False
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array" if render else None)
  robot = env.scene["robot"]
  torso_idx = list(robot.body_names).index("torso_link")
  frames = []
  rows = []
  try:
    env.reset()
    dt = float(env.step_dt)
    n_steps = int(round(args.seconds / dt))
    zero = torch.zeros((1, env.action_manager.total_action_dim), device=device)
    for step in range(n_steps):
      env.step(zero)
      m = compute_metrics(env)
      st = get_state(env)
      ref_err = float(m["ref_err"][0].abs().max().item())
      track_err = float((robot.data.joint_pos[0] - st.ref_joint_pos[0]).abs().max().item())
      q = robot.data.body_link_quat_w[0, torso_idx].detach().cpu()
      w, x, y, z = [float(v) for v in q]
      pitch = math.atan2(2.0 * (x * z + w * y), 1.0 - 2.0 * (x * x + y * y))
      reasons = []
      for name in env.termination_manager.active_terms:
        if name == "time_out":
          continue
        if bool(env.termination_manager.get_term(name)[0].item()):
          reasons.append(name)
      row = {
        "t": round(step * dt, 3),
        "pelvis_z": round(float(m["pelvis_z"][0].item()), 4),
        "torso_pitch_deg": round(math.degrees(pitch), 2),
        "ref_err_max_m": round(ref_err, 4),
        "track_err_max_rad": round(track_err, 4),
        "phase": int(st.phase[0].item()),
        "seat_contact": bool(m["seat_contact"][0].item()),
        "support_frac": round(float(m["support_frac"][0].item()), 4),
        "support_ok": bool(m["support_ok"][0].item()),
        "sit_ok": bool(m["sit_ok"][0].item()),
        "sit_frames": int(st.sit_frames[0].item()),
        "penetration": round(float(m["seat_penetration"][0].item()), 5),
        "torso_tilt": round(float(m["torso_tilt"][0].item()), 4),
        "both_feet": bool(m["both_feet"][0].item()),
        "left_foot": bool(m["left_foot"][0].item()),
        "right_foot": bool(m["right_foot"][0].item()),
        "forbidden": bool(m["forbidden_torso_contact"][0].item() or m["forbidden_leg_contact"][0].item()),
        "terminal": reasons,
      }
      rows.append(row)
      if render:
        frames.append(env.render())
      if reasons or bool(env.reset_buf[0].item()):
        break

    foot_off = next((rr["t"] for rr in rows if not rr["both_feet"]), None)
    first_contact = next((rr["t"] for rr in rows if rr["seat_contact"]), None)
    out_path = Path(args.out)
    if not out_path.is_absolute():
      out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
      "stage": args.stage,
      "reference": {
        "seated_local_x": r.seated_local_x,
        "seated_pelvis_z": r.seated_pelvis_z,
        "hip_deg": round(r.seated_hip_pitch / DEG, 2),
        "knee_deg": round(r.seated_knee / DEG, 2),
        "ankle_deg": round(r.seated_ankle_pitch / DEG, 2),
        "arm_forward_rad": r.arm_forward_rad,
      },
      "steps": len(rows),
      "duration_s": round(rows[-1]["t"] + dt, 3) if rows else 0.0,
      "first_contact_t_s": first_contact,
      "foot_off_time_s": foot_off,
      "max_pelvis_drop": round(max(0.42 - rr["pelvis_z"] for rr in rows), 4) if rows else 0.0,
      "max_backward_pitch_deg": round(min((rr["torso_pitch_deg"] for rr in rows), default=0.0), 2),
      "max_support_frac": max((rr["support_frac"] for rr in rows), default=0.0),
      "max_sit_frames": max((rr["sit_frames"] for rr in rows), default=0),
      "ever_support_ok": any(rr["support_ok"] for rr in rows),
      "ever_sit_ok": any(rr["sit_ok"] for rr in rows),
      "max_penetration": max((rr["penetration"] for rr in rows), default=0.0),
      "max_track_err_rad": max((rr["track_err_max_rad"] for rr in rows), default=0.0),
      "max_ref_err_m": max((rr["ref_err_max_m"] for rr in rows), default=0.0),
      "final_t": rows[-1]["t"] if rows else 0.0,
      "final_phase": rows[-1]["phase"] if rows else None,
      "terminal": rows[-1]["terminal"] if rows else [],
      "final_both_feet": rows[-1]["both_feet"] if rows else None,
      "rows": rows,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in summary.items() if k != "rows"})
    if render and frames:
      import imageio.v2 as imageio
      vid = out_path.with_suffix(".mp4")
      w = imageio.get_writer(str(vid), fps=int(round(1.0 / dt)), macro_block_size=1)
      for fr in frames:
        w.append_data(fr)
      w.close()
      print("video ->", vid)
  finally:
    env.close()


if __name__ == "__main__":
  main()
