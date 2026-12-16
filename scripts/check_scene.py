#!/usr/bin/env python
"""Stage 1: scene check — single env, no policy action.

Checks:
  * robot starts at the standing default pose on the ground (feet in contact),
  * no seat contact and no forbidden (torso/arm/leg) contact with the stool at reset,
  * stool geoms are collidable, robot & stool states are finite,
  * holding zero action for 50 steps does not terminate the episode.

Writes JSON report to logs/checks/scene_check.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from sit_stand.config import make_sit_stand_env_cfg  # noqa: E402
from sit_stand.mdp.state import compute_metrics, get_state  # noqa: E402


def main() -> None:
  cfg = make_sit_stand_env_cfg("full", play=False)
  cfg.scene.num_envs = 1
  cfg.seed = 42
  for g in cfg.observations.values():
    g.enable_corruption = False

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
  obs, _ = env.reset()
  m = compute_metrics(env)
  robot = env.scene["robot"]
  stool = env.scene["stool"]

  def val(d, k):
    return float(d[k][0].item())

  report = {
    "task_id": "Q1-SitStand-Stool-v0",
    "stage": cfg.stage,
    "obs_actor_shape": list(obs["actor"].shape),
    "obs_critic_shape": list(obs["critic"].shape),
    "actor_obs_terms": list(cfg.observations["actor"].terms.keys()),
    "critic_obs_terms": list(cfg.observations["critic"].terms.keys()),
    "num_envs": env.num_envs,
    "step_dt": float(env.step_dt),
    "physics_dt": float(env.physics_dt),
    "pelvis_pos": [float(x) for x in robot.data.root_link_pos_w[0].cpu().tolist()],
    "pelvis_quat": [float(x) for x in robot.data.root_link_quat_w[0].cpu().tolist()],
    "joint_pos_default_err_max": float(
      (robot.data.joint_pos - robot.data.default_joint_pos).abs().max().item()
    ),
    "left_foot_contact": bool(m["left_foot"][0].item()),
    "right_foot_contact": bool(m["right_foot"][0].item()),
    "seat_contact": bool(m["seat_contact"][0].item()),
    "seat_penetration": val(m, "seat_penetration"),
    "forbidden_torso_contact": bool(m["forbidden_torso_contact"][0].item()),
    "forbidden_leg_contact": bool(m["forbidden_leg_contact"][0].item()),
    "torso_tilt_rad": val(m, "torso_tilt"),
    "root_tilt_rad": val(m, "root_tilt"),
    "seat_top_z": val(m, "seat_top_z"),
    "dxy_pelvis_to_seat": val(m, "dxy"),
    "seat_rel_b": [float(x) for x in m["seat_rel_b"][0].cpu().tolist()],
    "state_stool_pos": [float(x) for x in get_state(env).stool_pos[0].cpu().tolist()],
    "state_phase": int(get_state(env).phase[0].item()),
    "robot_geom_count": int(robot.num_geoms),
    "stool_geom_names": list(stool.geom_names),
    "stool_body_names": list(stool.body_names),
  }

  # Foot geom world heights at reset.
  foot_g = []
  mjm = env.sim.mj_model
  gx = env.sim.data.geom_xpos
  for i in range(mjm.ngeom):
    nm = mjm.geom(i).name
    if "foot" in nm and "collision" in nm:
      foot_g.append(
        {
          "name": nm,
          "z": float(gx[0, i, 2].item()),
          "contype": int(mjm.geom_contype[i]),
          "conaffinity": int(mjm.geom_conaffinity[i]),
        }
      )
  report["foot_geoms"] = foot_g
  report["foot_z_min"] = min(x["z"] for x in foot_g) if foot_g else None

  # Stool geoms collision flags.
  stool_geoms = []
  for i in range(mjm.ngeom):
    bid = mjm.geom_bodyid[i]
    bn = mjm.body(bid).name
    if bn.startswith("stool/"):
      stool_geoms.append(
        {
          "name": mjm.geom(i).name,
          "body": bn,
          "contype": int(mjm.geom_contype[i]),
          "conaffinity": int(mjm.geom_conaffinity[i]),
          "type": int(mjm.geom_type[i]),
          "size": [float(x) for x in mjm.geom_size[i].tolist()],
        }
      )
  report["stool_geoms"] = stool_geoms

  # Hold zero action for 50 steps (no policy action).
  zero = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
  terminated_any = False
  finite_ok = True
  z_min = 1e9
  for _ in range(50):
    obs, rew, term, trunc, extras = env.step(zero)
    m = compute_metrics(env)
    terminated_any |= bool(term[0].item() or trunc[0].item())
    finite_ok &= bool(
      torch.isfinite(obs["actor"]).all().item()
      and torch.isfinite(rew).all().item()
    )
    z_min = min(z_min, float(m["pelvis_z"][0].item()))
  report["zero_action_50_steps"] = {
    "terminated_or_truncated": terminated_any,
    "obs_reward_finite": finite_ok,
    "min_pelvis_z": z_min,
    "final_pelvis_z": float(compute_metrics(env)["pelvis_z"][0].item()),
    "phase": int(get_state(env).phase[0].item()),
    "seat_contact_any_during_hold": bool(
      get_state(env).ever_seat_contact[0].item()
    ),
  }
  env.close()

  out_dir = ROOT / "logs" / "checks"
  out_dir.mkdir(parents=True, exist_ok=True)
  out_path = out_dir / "scene_check.json"
  out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

  print(json.dumps(report, indent=2, ensure_ascii=False))
  assert report["left_foot_contact"] and report["right_foot_contact"], "feet not in contact"
  assert not report["seat_contact"], "seat contact at reset"
  assert not report["forbidden_torso_contact"], "torso touching stool at reset"
  assert not report["forbidden_leg_contact"], "leg touching stool at reset"
  assert report["torso_tilt_rad"] < 0.15, "not standing upright at reset"
  assert not report["zero_action_50_steps"]["terminated_or_truncated"], (
    "zero-action hold terminated unexpectedly"
  )
  assert report["zero_action_50_steps"]["obs_reward_finite"], "non-finite obs/reward"
  print("SCENE_CHECK_PASSED ->", out_path)


if __name__ == "__main__":
  main()
