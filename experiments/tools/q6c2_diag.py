"""Q6c-v2: snapshot-slot eval with forensics (实验结论 2026-12-22 23:08).

Additions over q6c_snap_eval.py:
  1. Soft-limit death forensics: which joint, lo/hi side, overshoot magnitude.
  2. stand_ok breakdown per env (last alive step): seat_contact / both_feet /
     tilt / pelvis_z / foot loads / forbidden contacts -> why survivors got
     15 s but 0 success.
  3. --no-bias: clears stand_final_ref_bias (the missing 1147 control arm).
  4. --deterministic: REAL determinism -> play=True cfg (q6c's old flag was a
     no-op; act_inference is always the mean policy, randomness came from the
     env randomization in play=False).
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
from sit_stand.mdp.state import get_state, PHASE_STAND_FINAL, robot_weight, _raw_metrics, _cfg_parts


def main(
    checkpoint: str,
    seed: int = 42,
    episodes: int = 64,
    episode_length_s: float = 15.0,
    deterministic: bool = False,
    no_bias: bool = False,
    cap_margin: float = 0.012,
    out: str = "logs/stage1a/q6c2_diag.json",
):
  device = "cuda:0"
  cfg = make_sit_stand_env_cfg("rise_a", play=bool(deterministic))
  cfg.scene.num_envs = int(episodes)
  cfg.sim.nconmax = 100
  cfg.sim.njmax = 200
  cfg.episode_length_s = float(episode_length_s)
  cfg.auto_reset = False
  cfg.seed = int(seed)
  cfg.arm_action_scale = 0.10
  cfg.pitch_ema_tau_s = 4.0
  cfg.soft_limit_terminate = True
  # NOTE: clear bias AFTER sync_* — sync_reward_weights re-applies the
  # rise_a stage branch (config.py:1662) and would restore the dict.
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  if no_bias:
    cfg.stand_final_ref_bias = {}
  cfg.target_cap.soft_margin = float(cap_margin)
  cfg.events["reset_sit_stand"].params["stand_snapshot_frac"] = 1.0
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q6c2_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()
  robot = env.scene["robot"]
  st = get_state(env)
  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(episode_length_s / dt))
  bw = robot_weight(env).clamp(min=1.0)
  th, _ = _cfg_parts(env)
  joint_names = list(robot.joint_names)
  th_stand_tilt_max = float(th.stand_tilt_max)
  th_pz = float(th.stand_height - th.stand_height_tol)
  th_foot_load = float(getattr(th, "stand_foot_load_min", 0.0))

  obs, _ = env_wrapped.reset()
  print("phases:", st.phase.tolist()[:8], "...")
  finished = torch.zeros(n, dtype=torch.bool, device=env.device)
  term_reason = ["running"] * n
  term_time = [-1.0] * n
  succ = torch.zeros(n, dtype=torch.bool, device=env.device)
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])

  soft_forensics = [None] * n          # per env: worst soft-limit violator at death
  breakdown = [None] * n               # per env: last alive stand_ok breakdown
  zero = torch.zeros_like(robot.data.joint_pos)

  for step in range(steps):
    with torch.no_grad():
      actions = policy.act_inference(obs) if hasattr(policy, "act_inference") else policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    fresh = dones & ~finished
    succ = succ | (st.success & ~finished)

    # stand_ok breakdown (last alive step overwrites)
    m = _raw_metrics(env)
    lf = float(m["left_foot_force"]) if False else m["left_foot_force"]
    for i in range(n):
      if not bool(finished[i]):
        drift = torch.norm(robot.data.root_link_pos_w[i, :2] - st.stand_anchor_xy[i]).item()
        breakdown[i] = {
          "seat_contact": bool(m["seat_contact"][i]),
          "both_feet": bool(m["both_feet"][i]),
          "tilt": round(float(m["torso_tilt"][i]), 4),
          "tilt_ok": bool(m["torso_tilt"][i] < th_stand_tilt_max),
          "pelvis_z": round(float(m["pelvis_z"][i]), 4),
          "pz_ok": bool(m["pelvis_z"][i] >= th_pz),
          "foot_load_min_frac": round(float(torch.minimum(m["left_foot_force"][i], m["right_foot_force"][i]) / bw[i].clamp(min=1.0)), 3),
          "forbidden_torso": bool(m["forbidden_torso_contact"][i]),
          "forbidden_leg": bool(m["forbidden_leg_contact"][i]),
          "drift_xy": round(drift, 4),
        }

    if bool(fresh.any()):
      # soft-limit forensics at termination
      lo = robot.data.soft_joint_pos_limits[..., 0]
      hi = robot.data.soft_joint_pos_limits[..., 1]
      q = robot.data.joint_pos
      viol_lo = q < lo
      viol_hi = q > hi
      viol = viol_lo | viol_hi
      over_lo = torch.where(viol_lo, lo - q, zero)
      over_hi = torch.where(viol_hi, q - hi, zero)
      over = over_lo + over_hi
      worst = over.argmax(dim=-1)
      for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
        if bool(viol[i].any()):
          j = int(worst[i])
          side = "lo" if bool(viol_lo[i, j]) else "hi"
          soft_forensics[i] = {
            "joint": joint_names[j] if j < len(joint_names) else str(j),
            "side": side,
            "overshoot_rad": round(float(over[i, j]), 4),
            "q": round(float(q[i, j]), 4),
            "limit": round(float(lo[i, j] if side == "lo" else hi[i, j]), 4),
          }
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

  survivors = sum(1 for r in term_reason if r in ("running", "time_out"))
  # drift stats (last alive step)
  drifts = [d["drift_xy"] for d in breakdown if d is not None]
  surv_drifts = [
    breakdown[i]["drift_xy"]
    for i in range(n)
    if breakdown[i] is not None and term_reason[i] in ("running", "time_out")
  ]
  # Strict main metric (记录 2026-12-22 23:47): success AND no failure
  # termination afterwards AND stand_ok on the final frame.
  strict_pass = 0
  for i in range(n):
    bd = breakdown[i]
    if (
      bool(succ[i])
      and term_reason[i] in ("running", "time_out")
      and bd is not None
      and bd["tilt_ok"] and bd["pz_ok"] and bd["both_feet"]
      and not bd["seat_contact"]
      and not bd["forbidden_torso"] and not bd["forbidden_leg"]
      and bd["foot_load_min_frac"] >= 0.30
    ):
      strict_pass += 1
  env.close()
  times = [term_time[i] for i in range(n) if term_reason[i] not in ("running", "time_out")]
  result = {
    "checkpoint": checkpoint,
    "seed": seed,
    "n": n,
    "deterministic": bool(deterministic),
    "no_bias": bool(no_bias),
    "cap_margin": float(cap_margin),
    "survivors": survivors,
    "success_envs": int(succ.sum()),
    "strict_pass": strict_pass,
    "term_reasons": dict(Counter(term_reason)),
    "per_env_reason": {str(i): r for i, r in enumerate(term_reason)},
    "median_death_s": float(np.median(times)) if times else None,
    "median_drift_all": float(np.median(drifts)) if drifts else None,
    "median_drift_survivors": float(np.median(surv_drifts)) if surv_drifts else None,
    "death_times": times,
    "soft_forensics": {str(i): d for i, d in enumerate(soft_forensics) if d is not None},
    "stand_breakdown": {str(i): d for i, d in enumerate(breakdown) if d is not None},
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  tyro.cli(main)
