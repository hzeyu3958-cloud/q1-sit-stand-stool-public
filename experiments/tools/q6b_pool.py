"""Q6b: capture STAND_FINAL entry snapshot pool + canonical reference bias.

Runs model_1147 rollouts (per-env entry capture, q6-corrected), saves the
pool npz (root_rel/quat/linvel/angvel/qpos/qvel) for the mixed-slot reset,
and computes the canonical STAND_FINAL ref bias = per-joint MEDIAN of the
clamped static settle comps, with per-joint magnitude caps:
  hip_pitch +-0.50, knee +-0.35, ankle_pitch +-0.12 (ankle margin >= 0.19).
"""
import sys, os, json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)
import tyro
import sit_stand
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, PHASE_STAND_FINAL, robot_weight

PITCH_JOINTS = ["left_hip_pitch_joint", "left_knee_joint", "left_ankle_pitch_joint",
                "right_hip_pitch_joint", "right_knee_joint", "right_ankle_pitch_joint"]
BIAS_CAP = {"hip_pitch": 0.50, "knee": 0.35, "ankle_pitch": 0.12}


def make_env_cfg(episodes, seed, episode_length_s):
  cfg = make_sit_stand_env_cfg("rise_a", play=False)
  cfg.scene.num_envs = int(episodes)
  cfg.sim.nconmax = 100
  cfg.sim.njmax = 200
  cfg.episode_length_s = float(episode_length_s)
  cfg.auto_reset = False
  cfg.seed = int(seed)
  cfg.arm_action_scale = 0.10
  cfg.pitch_ema_tau_s = 4.0
  cfg.soft_limit_terminate = True
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  return cfg


def settle_offsets(env, robot, ji, q_entry, root_pose, phys_dt, iterations=4, settle_s=0.25):
  q_cmd = q_entry.clone()
  zeros = torch.zeros_like(q_entry)
  soft = robot.data.soft_joint_pos_limits.detach().clone()
  for _ in range(iterations):
    robot.write_joint_position_to_sim(q_cmd)
    robot.write_joint_velocity_to_sim(zeros)
    robot.write_root_link_pose_to_sim(root_pose)
    robot.set_joint_position_target(q_cmd)
    for _ in range(int(settle_s / phys_dt)):
      env.sim.step()
    env.sim.forward()
    try:
      env.sim.sense()
    except Exception:
      pass
    q_set = robot.data.joint_pos.clone()
    update = torch.zeros_like(q_cmd)
    for jname in PITCH_JOINTS:
      update[:, ji[jname]] = q_entry[:, ji[jname]] - q_set[:, ji[jname]]
    q_cmd = q_cmd + update
    for jname in PITCH_JOINTS:
      j = ji[jname]
      lo, hi = soft[:, j, 0] + 0.03, soft[:, j, 1] - 0.03
      q_cmd[:, j] = q_cmd[:, j].clamp(lo, hi)
  return q_cmd - q_entry


def main(
    checkpoint: str,
    seeds: str = "42,123",
    episodes: int = 64,
    out: str = "logs/stage1a/stand_snapshots_r6.npz",
    bias_out: str = "logs/stage1a/stand_bias_r6.json",
):
  device = "cuda:0"
  pools = []
  comps_all = []
  for seed in [int(s) for s in seeds.split(",")]:
    cfg = make_env_cfg(episodes, seed, 15.0)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env_wrapped = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q6b_tmp"), device)
    runner.load(checkpoint)
    policy = runner.alg.get_policy()
    policy.eval()
    robot = env.scene["robot"]
    st = get_state(env)
    names = list(robot.joint_names)
    ji = {nm: k for k, nm in enumerate(names)}
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    steps = int(round(15.0 / dt))
    nj = len(names)

    obs, _ = env_wrapped.reset()
    captured = torch.zeros(n, dtype=torch.bool, device=env.device)
    e_q = torch.zeros(n, nj, device=env.device)
    e_qd = torch.zeros(n, nj, device=env.device)
    e_root = torch.zeros(n, 13, device=env.device)
    e_origin = torch.zeros(n, 3, device=env.device)

    orig_set = robot.set_joint_position_target

    def cap_hook(target, joint_ids=None):
      in_final = (st.phase == PHASE_STAND_FINAL) & ~captured
      if bool(in_final.any()):
        idx = torch.nonzero(in_final, as_tuple=False).flatten()
        d = robot.data
        e_q[idx] = d.joint_pos.detach()[idx]
        e_qd[idx] = d.joint_vel.detach()[idx]
        e_root[idx] = torch.cat(
          [d.root_link_pos_w, d.root_link_quat_w, d.root_link_lin_vel_w, d.root_link_ang_vel_w],
          dim=-1).detach()[idx]
        e_origin[idx] = env.scene.env_origins[idx]
        captured[idx] = True
      return orig_set(target, joint_ids=joint_ids)

    robot.set_joint_position_target = cap_hook
    for step in range(steps):
      with torch.no_grad():
        actions = policy.act_inference(obs) if hasattr(policy, "act_inference") else policy(obs)
      obs, rew, dones, extras = env_wrapped.step(actions)
      dones = dones.bool()
      if bool(dones.any()):
        env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    robot.set_joint_position_target = orig_set
    print(f"[seed{seed}] captured {int(captured.sum())}/{n}")
    if bool(captured.all()):
      root_rel = e_root[:, 0:3] - e_origin
      pools.append({
        "root_rel": root_rel.cpu().numpy(),
        "quat": e_root[:, 3:7].cpu().numpy(),
        "linvel": e_root[:, 7:10].cpu().numpy(),
        "angvel": e_root[:, 10:13].cpu().numpy(),
        "qpos": e_q.cpu().numpy(),
        "qvel": e_qd.cpu().numpy(),
      })
      phys_dt = float(getattr(env.sim, "dt", 0.0)) or (dt / 4.0)
      comp = settle_offsets(env, robot, ji, e_q, e_root[:, 0:7], phys_dt)
      comps_all.append(comp[:, [ji[j] for j in PITCH_JOINTS]].cpu().numpy())
    env.close()

  if not pools:
    raise SystemExit("no entries captured")
  pool = {k: np.concatenate([p[k] for p in pools], axis=0) for k in pools[0]}
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out, **pool)
  print(f"[pool] saved {out}: n={pool['root_rel'].shape[0]}")

  comps = np.concatenate(comps_all, axis=0)  # [N, 6]
  med = np.median(comps, axis=0)
  caps = []
  for jname in PITCH_JOINTS:
    for key, cap in BIAS_CAP.items():
      if key in jname:
        caps.append(cap)
  caps = np.array(caps)
  bias = np.clip(med, -caps, caps)
  bias_d = {j: round(float(b), 4) for j, b in zip(PITCH_JOINTS, bias)}
  Path(bias_out).write_text(json.dumps({"bias": bias_d, "raw_median": {j: round(float(m), 4) for j, m in zip(PITCH_JOINTS, med)}, "n": int(comps.shape[0])}, indent=2))
  print(f"[bias] raw median: {dict((j, round(float(m),4)) for j, m in zip(PITCH_JOINTS, med))}")
  print(f"[bias] canonical (clamped): {bias_d}")


if __name__ == "__main__":
  tyro.cli(main)
