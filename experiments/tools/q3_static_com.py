"""Q3 static reference stance CoM check (记录 2026-12-22 round 3).

Lock PD targets to the reference standing pose (no policy), settle 1.5 s of
physics via raw sim steps (no RL managers, no termination), then measure:
CoM vs feet, lateral splay, roll command-vs-actual preload, foot sole height,
per-foot Fz. Two variants:
  home_default   - all joints at default (home standing keyframe = u=1)
  stand_row_legs - hip/knee/ankle pitch chain from IK_RISE_PATH[-1], lateral default
"""
import sys, os, json, math
REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)
import torch
import sit_stand
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from sit_stand.reference import IK_RISE_PATH
from mjlab.envs import ManagerBasedRlEnv
from sit_stand.mdp.state import compute_metrics, robot_weight


def euler_rp(qw, qx, qy, qz):
  roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
  pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
  return roll, pitch


def main(seed: int = 0):
  cfg = make_sit_stand_env_cfg("rise_a", play=True)
  cfg.scene.num_envs = 1
  cfg.sim.nconmax = 60
  cfg.sim.njmax = 120
  cfg.episode_length_s = 30.0
  cfg.auto_reset = False
  cfg.seed = int(seed)
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  robot = env.scene["robot"]
  names = list(robot.joint_names)
  ji = {n: k for k, n in enumerate(names)}

  row = IK_RISE_PATH[-1]
  print("stand row (u,px,pz,hip,knee,ankle,shoulder,pitch):", row)
  _, px, pz, hip, knee, ankle, _sh, pitch_ref = row
  stool_x = float(cfg.stool.pos_x) if hasattr(cfg, "stool") else -0.22

  obs, _ = env.reset()
  default_q = robot.data.default_joint_pos.clone()
  sr = default_q.clone()
  for side in ("left", "right"):
    sr[:, ji[f"{side}_hip_pitch_joint"]] = hip
    sr[:, ji[f"{side}_knee_joint"]] = knee
    sr[:, ji[f"{side}_ankle_pitch_joint"]] = ankle
  variants = {"home_default": default_q.clone(), "stand_row_legs": sr}

  root_x = stool_x + px
  root_pose = torch.tensor([[root_x, 0.0, pz, math.cos(pitch_ref / 2), 0.0, math.sin(pitch_ref / 2), 0.0]], device=device)

  phys_dt = float(getattr(env.sim, "dt", 0.0)) or (float(env.step_dt) / 4.0)
  n_sub = int(round(1.5 / phys_dt))
  print(f"phys_dt={phys_dt:.4f} settle_substeps={n_sub}")

  bw = float(robot_weight(env)[0])
  masses = env.sim.model.body_mass[:, robot.indexing.body_ids]
  results = {}
  for vname, q in variants.items():
    robot.write_joint_position_to_sim(q)
    robot.write_joint_velocity_to_sim(torch.zeros_like(q))
    robot.write_root_link_pose_to_sim(root_pose)
    robot.set_joint_position_target(q.clone())
    for _ in range(n_sub):
      env.sim.step()
    env.sim.forward()
    try:
      env.sim.sense()
    except Exception:
      pass
    m = compute_metrics(env)
    p = robot.data.body_link_pos_w[0]
    com = (p * masses[0].unsqueeze(-1)).sum(dim=0) / masses[0].sum().clamp(min=1e-6)
    bl = p[robot.body_names.index("left_ankle_roll_link")]
    br = p[robot.body_names.index("right_ankle_roll_link")]
    qdata = robot.data.joint_pos[0]
    qtar = robot.data.joint_pos_target[0]
    fq = robot.data.root_link_quat_w[0].tolist()
    roll, pitch = euler_rp(fq[0], fq[1], fq[2], fq[3])
    fzL = float(m["left_foot_force"][0]); fzR = float(m["right_foot_force"][0])
    results[vname] = {
      "com": [round(float(v), 4) for v in com],
      "footL": [round(float(v), 4) for v in bl], "footR": [round(float(v), 4) for v in br],
      "com_x_minus_midfootx": round(float(com[0] - 0.5 * (bl[0] + br[0])), 4),
      "com_y_minus_midfooty": round(float(com[1] - 0.5 * (bl[1] + br[1])), 4),
      "com_y_minus_footL": round(float(com[1] - bl[1]), 4),
      "com_y_minus_footR": round(float(com[1] - br[1]), 4),
      "foot_splay_y_LR": round(float(bl[1] - br[1]), 4),
      "soleL_z": round(float(bl[2] - 0.0405), 4), "soleR_z": round(float(br[2] - 0.0405), 4),
      "roll_deg": round(math.degrees(roll), 2), "pitch_deg": round(math.degrees(pitch), 2),
      "L_hiproll_cmd": round(float(qtar[ji["left_hip_roll_joint"]]), 3), "L_hiproll_act": round(float(qdata[ji["left_hip_roll_joint"]]), 3),
      "R_hiproll_cmd": round(float(qtar[ji["right_hip_roll_joint"]]), 3), "R_hiproll_act": round(float(qdata[ji["right_hip_roll_joint"]]), 3),
      "L_ankleroll_cmd": round(float(qtar[ji["left_ankle_roll_joint"]]), 3), "L_ankleroll_act": round(float(qdata[ji["left_ankle_roll_joint"]]), 3),
      "R_ankleroll_cmd": round(float(qtar[ji["right_ankle_roll_joint"]]), 3), "R_ankleroll_act": round(float(qdata[ji["right_ankle_roll_joint"]]), 3),
      "fzL": round(fzL, 1), "fzR": round(fzR, 1),
      "fzL_share": round(fzL / max(fzL + fzR, 1.0), 3),
      "bw_total": round(fzL + fzR, 1), "bw_ref": round(bw, 1),
    }
    print(f"--- {vname} ---")
    print(json.dumps(results[vname], indent=1))
  env.close()
  print("stool_x_world:", stool_x, "expected root_x:", root_x)

if __name__ == "__main__":
  import tyro
  tyro.cli(main)
