"""Q4 FK sign check: set left hip_roll = +0.1, see which way the left foot moves.

Also measure ankle-center world positions: seated snapshot (t=0) vs STAND_FINAL
entry (foot splay origin question, 记录 round 4).
"""
import sys, os, json, math
REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)
import torch
import sit_stand
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from sit_stand.mdp.state import get_state, PHASE_STAND_FINAL


def main():
  cfg = make_sit_stand_env_cfg("rise_a", play=True)
  cfg.scene.num_envs = 1
  cfg.sim.nconmax = 60
  cfg.sim.njmax = 120
  cfg.episode_length_s = 30.0
  cfg.auto_reset = False
  cfg.seed = 0
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
  robot = env.scene["robot"]
  names = list(robot.joint_names)
  ji = {n: k for k, n in enumerate(names)}
  bl = robot.body_names.index("left_ankle_roll_link")
  br = robot.body_names.index("right_ankle_roll_link")

  obs, _ = env.reset()
  q0 = robot.data.joint_pos[0].clone()
  p0 = robot.data.body_link_pos_w[0]
  print("=== FK sign check (static, no gravity settle) ===")
  print(f"left hip_roll default: {float(q0[ji['left_hip_roll_joint']]):+.4f}")
  print(f"left ankle pos before: [{float(p0[bl,0]):+.4f} {float(p0[bl,1]):+.4f} {float(p0[bl,2]):+.4f}]")
  for dval in (0.0, 0.1, -0.1):
    q = q0.clone()
    q[ji["left_hip_roll_joint"]] = dval
    robot.write_joint_position_to_sim(q.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(q.unsqueeze(0)))
    env.sim.forward()
    p = robot.data.body_link_pos_w[0]
    print(f"left hip_roll={dval:+.2f} -> left ankle [{float(p[bl,0]):+.4f} {float(p[bl,1]):+.4f} {float(p[bl,2]):+.4f}]  dy={float(p[bl,1]-p0[bl,1]):+.4f}")
  # also right hip_roll sign for reference
  pr0 = robot.data.body_link_pos_w[0]
  q = q0.clone(); q[ji["right_hip_roll_joint"]] = 0.1
  robot.write_joint_position_to_sim(q.unsqueeze(0))
  env.sim.forward()
  p = robot.data.body_link_pos_w[0]
  print(f"right hip_roll=+0.10 -> right ankle dy={float(p[br,1]-pr0[br,1]):+.4f}")
  env.close()

if __name__ == "__main__":
  import tyro
  tyro.cli(main)
