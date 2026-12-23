"""Q4 isolated intervention test (记录 round 4), no training.

model_1147, deterministic, 32 envs per run, episode 15 s, strict termination.
Groups:
  0  baseline (no intervention)
  R  both hip_roll targets -> entry-time ACTUAL angle (ramped in 0.5 s)
  P  gravity compensation added to hip/knee/ankle pitch targets (both legs),
     computed by static iteration at each env's entry pose:
       q_cmd += q_desired - q_settled   (2-3 iterations, root free)
  RP both R and P.
Each run: phase 1 = baseline full run (records entry snapshots + baseline
metrics), phase 2 = same seed rerun with intervention.
Metrics: survivors to 15 s, term reasons, median death time, pelvis x drift,
left-foot unload env count.
"""
import sys, os, json
from collections import Counter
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
from sit_stand.mdp.state import compute_metrics, get_state, PHASE_STAND_FINAL, robot_weight

PITCH_JOINTS = ["left_hip_pitch_joint", "left_knee_joint", "left_ankle_pitch_joint",
                "right_hip_pitch_joint", "right_knee_joint", "right_ankle_pitch_joint"]


def make_env_cfg(episodes, seed, episode_length_s):
  cfg = make_sit_stand_env_cfg("rise_a", play=False)
  cfg.scene.num_envs = int(episodes)
  cfg.sim.nconmax = 60
  cfg.sim.njmax = 120
  cfg.episode_length_s = float(episode_length_s)
  cfg.auto_reset = False
  cfg.seed = int(seed)
  cfg.arm_action_scale = 0.10
  cfg.pitch_ema_tau_s = 4.0
  cfg.soft_limit_terminate = True
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  return cfg


def run_episode(env, env_wrapped, policy, st, robot, term, ti, ji, n, dt, steps, bw,
                intervention=None, entry_hr=None, comp=None, comp_scale=1.0):
  """Run one full episode; returns (metrics, entry_snapshots)."""
  orig_set = robot.set_joint_position_target
  state = {"entry": {}}
  if comp is not None:
    state["entry"]["comp"] = comp
  capture = {"done": False}

  def hooked(target, joint_ids=None):
    in_final = st.phase == PHASE_STAND_FINAL
    if bool(in_final.any()):
      if not capture["done"]:
        d = robot.data
        state["entry"]["hrL"] = d.joint_pos[:, ji["left_hip_roll_joint"]].detach().clone()
        state["entry"]["hrR"] = d.joint_pos[:, ji["right_hip_roll_joint"]].detach().clone()
        state["entry"]["qpos"] = d.joint_pos.detach().clone()
        state["entry"]["root_pose"] = torch.cat([d.root_link_pos_w, d.root_link_quat_w], dim=-1).detach().clone()
        capture["done"] = True
      if intervention:
        a = (st.phase_time / 0.5).clamp(0.0, 1.0).unsqueeze(-1)  # [B,1] ramp
        t = target.clone()
        if intervention in ("r", "rp"):
          hrL = state["entry"].get("hrL")
          hrR = state["entry"].get("hrR")
          if hrL is not None:
            t[in_final, ti["left_hip_roll_joint"]] = (t[in_final, ti["left_hip_roll_joint"]] * (1 - a[in_final, 0])
                                                      + hrL[in_final] * a[in_final, 0])
            t[in_final, ti["right_hip_roll_joint"]] = (t[in_final, ti["right_hip_roll_joint"]] * (1 - a[in_final, 0])
                                                       + hrR[in_final] * a[in_final, 0])
        if intervention in ("p", "rp"):
          cp = state["entry"].get("comp")
          if cp is not None:
            for kidx, jname in enumerate(PITCH_JOINTS):
              j = ti.get(jname, ji[jname])
              t[in_final, j] = t[in_final, j] + cp[in_final, kidx] * a[in_final, 0] * comp_scale
        return orig_set(t, joint_ids=joint_ids)
    return orig_set(target, joint_ids=joint_ids)

  robot.set_joint_position_target = hooked

  obs, _ = env_wrapped.reset()
  finished = torch.zeros(n, dtype=torch.bool, device=env.device)
  term_reason = ["running"] * n
  term_time = [-1.0] * n
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])
  prev_fzL_high = torch.zeros(n, dtype=torch.bool, device=env.device)
  unloaded = torch.zeros(n, dtype=torch.bool, device=env.device)
  drift = torch.zeros(n, device=env.device)
  entered_x = [None] * n

  for step in range(steps):
    with torch.no_grad():
      actions = policy.act_inference(obs) if hasattr(policy, "act_inference") else policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    m = compute_metrics(env)
    active = ~finished
    in_final = (st.phase == PHASE_STAND_FINAL) & active
    # entry x capture (first frame in final)
    for i in torch.nonzero(in_final, as_tuple=False).flatten().tolist():
      if entered_x[i] is None:
        entered_x[i] = float(robot.data.root_link_pos_w[i, 0])
    # drift
    for i in torch.nonzero(in_final, as_tuple=False).flatten().tolist():
      if entered_x[i] is not None:
        drift[i] = max(drift[i], abs(float(robot.data.root_link_pos_w[i, 0]) - entered_x[i]))
    # left foot unload detection: was >0.4 BW, drops below 0.15
    fzL = m["left_foot_force"] / bw
    high = fzL > 0.4
    low = fzL < 0.15
    unload_now = in_final & prev_fzL_high & low
    unloaded |= unload_now
    prev_fzL_high = high & active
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
            term_time[i] = round((step + 1) * dt, 2)
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh

  robot.set_joint_position_target = orig_set
  times = [term_time[i] if term_reason[i] != "running" else steps * dt for i in range(n)]
  survivors = sum(1 for r in term_reason if r in ("running", "time_out"))
  metrics = {
    "survivors": survivors,
    "term_reasons": dict(Counter(term_reason)),
    "death_times": [t for r, t in zip(term_reason, times) if r not in ("running", "time_out")],
    "median_death_s": float(np.median([t for t, r in zip(times, term_reason) if r not in ("running", "time_out")])) if survivors < n else None,
    "pelvis_x_drift_median": round(float(np.median(drift.cpu())), 4),
    "left_unload_envs": int(unloaded.sum()),
  }
  return metrics, dict(state["entry"])


def compute_comp(env, robot, ji, entry, n, phys_dt, iterations=4, settle_s=0.25):
  """Static gravity compensation at each env's entry pose (root free).
  Short-window settle + per-iteration clamp inside soft limits (0.03 margin)
  to avoid divergence on unstable poses (Q5 gate-0 fix)."""
  q_entry = entry["qpos"].clone()
  root_pose = entry["root_pose"].clone()
  soft = robot.data.soft_joint_pos_limits.detach().clone()
  q_cmd = q_entry.clone()
  zeros = torch.zeros_like(q_entry)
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
    err = q_entry - q_set
    update = torch.zeros_like(q_cmd)
    for jname in PITCH_JOINTS:
      update[:, ji[jname]] = err[:, ji[jname]]
    q_cmd = q_cmd + update
    for jname in PITCH_JOINTS:
      j = ji[jname]
      lo, hi = soft[:, j, 0] + 0.03, soft[:, j, 1] - 0.03
      q_cmd[:, j] = q_cmd[:, j].clamp(lo, hi)
  comp = q_cmd - q_entry
  return comp[:, [ji[j] for j in PITCH_JOINTS]]


def main(
    checkpoint: str,
    groups: str = "0,r,p,rp",
    seeds: str = "42,123",
    episodes: int = 32,
    episode_length_s: float = 15.0,
    comp_scale: float = 1.0,
    out: str = "logs/stage1a/q4_isolated_test.json",
):
  device = "cuda:0"
  results = {}
  for seed in [int(s) for s in seeds.split(",")]:
    for group in [g.strip() for g in groups.split(",")]:
      key = f"g{group}_s{seed}"
      cfg = make_env_cfg(episodes, seed, episode_length_s)
      env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
      env_wrapped = RslRlVecEnvWrapper(env)
      runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q4_tmp"), device)
      runner.load(checkpoint)
      policy = runner.alg.get_policy()
      policy.eval()
      robot = env.scene["robot"]
      st = get_state(env)
      names = list(robot.joint_names)
      ji = {nm: k for k, nm in enumerate(names)}
      term = None
      try:
        term = env.action_manager.get_term("joint_pos")
      except Exception:
        pass
      target_names = list(getattr(term, "_target_names", names))
      ti = {nm: k for k, nm in enumerate(target_names)}
      n = cfg.scene.num_envs
      dt = float(env.step_dt)
      steps = int(round(float(episode_length_s) / dt))
      bw = robot_weight(env).clamp(min=1.0)

      if group == "0":
        m, _ = run_episode(env, env_wrapped, policy, st, robot, term, ti, ji, n, dt, steps, bw)
        results[key] = {"group": group, "seed": seed, **m}
      else:
        # phase 1: baseline run to capture entry snapshots
        m0, entry = run_episode(env, env_wrapped, policy, st, robot, term, ti, ji, n, dt, steps, bw)
        # phase 2: compute intervention params, rerun with same seed
        if group in ("p", "rp"):
          phys_dt = float(getattr(env.sim, "dt", 0.0)) or (dt / 4.0)
          comp = compute_comp(env, robot, ji, entry, n, phys_dt)
          entry["comp"] = comp
          print(f"[{key}] comp median (rad):", {j: round(float(comp[:, k].median()), 3) for k, j in enumerate(PITCH_JOINTS)})
        intervention = {"r": "r", "p": "p", "rp": "rp"}[group]
        m1, _ = run_episode(env, env_wrapped, policy, st, robot, term, ti, ji, n, dt, steps, bw,
                            intervention=intervention, entry_hr=entry, comp=entry.get("comp"),
                            comp_scale=comp_scale)
        results[key] = {"group": group, "seed": seed, "baseline": m0, "intervened": m1}
      env.close()
      print(f"[{key}] done:", json.dumps(results[key].get("intervened", results[key]), default=str)[:300])
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(results, indent=2), encoding="utf-8")
  print(json.dumps(results, indent=2, default=str))

if __name__ == "__main__":
  tyro.cli(main)
