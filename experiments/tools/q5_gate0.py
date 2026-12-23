"""Q5 Gate 0 checks (记录 round 5), zero/low training cost.

1. Snapshot pool coverage: PER-ENV entry-state distribution over 32 envs
   (foot splay, fore/aft pitch, pelvis vx/vz, pelvis x).
2. Soft-limit margins for pitch chain + hip_roll at each env's entry pose:
   without comp (q_entry) and with static gravity comp (q_entry + comp).
3. Ankle-cap interaction: does ankle cap clip the comp bias?
Output: logs/stage1a/q5_gate0.json + console summary.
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
MARGIN_JOINTS = PITCH_JOINTS + ["left_hip_roll_joint", "right_hip_roll_joint"]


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


def settle_offsets(env, robot, ji, q_entry, root_pose, soft, phys_dt, iterations=4, settle_s=0.25):
  """Static gravity bias via SHORT-window settle (avoid toppling divergence),
  clamped so q_entry+comp stays inside soft limits with 0.03 margin."""
  q_cmd = q_entry.clone()
  zeros = torch.zeros_like(q_entry)
  q_set = q_entry.clone()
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
    # clamp target inside soft limits each iteration
    for jname in PITCH_JOINTS:
      j = ji[jname]
      lo, hi = soft[:, j, 0] + 0.03, soft[:, j, 1] - 0.03
      q_cmd[:, j] = q_cmd[:, j].clamp(lo, hi)
  comp = q_cmd - q_entry
  return comp, q_set


def quat_pitch_wxyz(q):
  """Fore/aft pitch (y-axis euler) from quaternions [w,x,y,z]."""
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  return torch.asin((2.0 * (w * y - z * x)).clamp(-1, 1))


def main(
    checkpoint: str,
    episodes: int = 32,
    seed: int = 42,
    out: str = "logs/stage1a/q5_gate0.json",
):
  device = "cuda:0"
  cfg = make_env_cfg(episodes, seed, 15.0)
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q5_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()
  robot = env.scene["robot"]
  st = get_state(env)
  names = list(robot.joint_names)
  ji = {nm: k for k, nm in enumerate(names)}
  bL = robot.body_names.index("left_ankle_roll_link")
  bR = robot.body_names.index("right_ankle_roll_link")
  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(15.0 / dt))
  nj = len(names)
  bw = robot_weight(env).clamp(min=1.0)

  obs, _ = env_wrapped.reset()
  finished = torch.zeros(n, dtype=torch.bool, device=env.device)
  captured = torch.zeros(n, dtype=torch.bool, device=env.device)
  e_q = torch.zeros(n, nj, device=env.device)
  e_root = torch.zeros(n, 7, device=env.device)
  e_vel = torch.zeros(n, 6, device=env.device)
  e_pelvis = torch.zeros(n, 3, device=env.device)
  e_footL = torch.zeros(n, 3, device=env.device)
  e_footR = torch.zeros(n, 3, device=env.device)
  e_soft = torch.zeros(n, nj, 2, device=env.device)
  term_reason = ["running"] * n
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])

  orig_set = robot.set_joint_position_target

  def cap_hook(target, joint_ids=None):
    in_final = (st.phase == PHASE_STAND_FINAL) & ~captured
    if bool(in_final.any()):
      d = robot.data
      idx = torch.nonzero(in_final, as_tuple=False).flatten()
      e_q[idx] = d.joint_pos.detach()[idx]
      e_root[idx] = torch.cat([d.root_link_pos_w, d.root_link_quat_w], dim=-1).detach()[idx]
      e_vel[idx] = torch.cat([d.root_link_lin_vel_w, d.root_link_ang_vel_w], dim=-1).detach()[idx]
      e_pelvis[idx] = d.root_link_pos_w.detach()[idx]
      e_footL[idx] = d.body_link_pos_w[:, bL].detach()[idx]
      e_footR[idx] = d.body_link_pos_w[:, bR].detach()[idx]
      e_soft[idx] = d.soft_joint_pos_limits.detach()[idx]
      captured[idx] = True
    return orig_set(target, joint_ids=joint_ids)

  robot.set_joint_position_target = cap_hook

  for step in range(steps):
    with torch.no_grad():
      actions = policy.act_inference(obs) if hasattr(policy, "act_inference") else policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    fresh = dones & ~finished
    if bool(fresh.any()):
      for name in term_names:
        try:
          v = tm.get_term(name).bool() & fresh
        except Exception:
          continue
        for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
          if term_reason[i] == "running":
            term_reason[i] = name
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh

  robot.set_joint_position_target = orig_set

  # envs that never entered STAND_FINAL (died earlier) are excluded from margins
  entered = captured
  print("entered STAND_FINAL:", int(entered.sum()), "/", n, " term:", {k: term_reason.count(k) for k in set(term_reason)})

  q_entry = e_q[entered]
  root_pose = e_root[entered]
  soft = e_soft[entered]
  ne = q_entry.shape[0]
  phys_dt = float(getattr(env.sim, "dt", 0.0)) or (dt / 4.0)
  comp, q_settled = settle_offsets(env, robot, ji, q_entry, root_pose, soft, phys_dt)
  comp_stats = {PITCH_JOINTS[k]: round(float(comp[:, k].abs().median()), 4) for k in range(len(PITCH_JOINTS))}
  print("comp |median| (rad):", comp_stats)

  # --- 1. entry-state distribution ---
  splay = (e_footL[:, 1] - e_footR[:, 1]).abs()[entered]
  pitch_fa = quat_pitch_wxyz(e_root[:, 3:7])[entered]
  cov = {
    "splay_m": splay.cpu().tolist(),
    "pitch_foreaft_rad": pitch_fa.cpu().tolist(),
    "vx": e_vel[:, 0][entered].cpu().tolist(),
    "vz": e_vel[:, 2][entered].cpu().tolist(),
    "pelvis_rel_midfoot_x": (e_pelvis[:, 0] - (e_footL[:, 0] + e_footR[:, 0]) / 2)[entered].cpu().tolist(),
    "term_reasons": term_reason,
    "entered": entered.cpu().tolist(),
  }

  def stats(v):
    a = np.array(v)
    return {"min": round(float(a.min()), 4), "median": round(float(np.median(a)), 4),
            "max": round(float(a.max()), 4), "std": round(float(a.std()), 4)}

  # --- 2. soft-limit margins ---
  margins = {}
  for jname in MARGIN_JOINTS:
    j = ji[jname]
    lo, hi = soft[:, j, 0], soft[:, j, 1]
    q = q_entry[:, j]
    qc = (q_entry + comp)[:, j] if jname in PITCH_JOINTS else q
    m_no = torch.minimum(q - lo, hi - q)
    m_co = torch.minimum(qc - lo, hi - qc)
    margins[jname] = {
      "no_comp": stats(m_no.cpu().tolist()),
      "with_comp": stats(m_co.cpu().tolist()),
    }

  # --- 3. ankle cap vs comp ---
  ankle_cap = {}
  for side in ("left", "right"):
    j = ji[f"{side}_ankle_pitch_joint"]
    lo, hi = soft[:, j, 0] + 0.012, soft[:, j, 1] - 0.012
    c = comp[:, j]
    clipped = ((q_entry[:, j] + c) < lo) | ((q_entry[:, j] + c) > hi)
    ankle_cap[side] = {"comp_median": round(float(c.median()), 4),
                       "clipped_envs": int(clipped.sum())}

  env.close()
  out_d = {
    "checkpoint": checkpoint,
    "n_envs": n,
    "seed": seed,
    "entered": int(entered.sum()),
    "comp_abs_median": comp_stats,
    "coverage_stats": {k: stats(v) for k, v in cov.items() if k not in ("term_reasons",)},
    "coverage_raw": cov,
    "soft_limit_margins": margins,
    "ankle_cap_vs_comp": ankle_cap,
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(out_d, indent=2), encoding="utf-8")
  print(json.dumps({k: v for k, v in out_d.items() if k != "coverage_raw"}, indent=2, default=str))


if __name__ == "__main__":
  tyro.cli(main)
