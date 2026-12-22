"""Paired tilt-threshold check (实验结论 2026-12-22 Q4).

Runs a rise_a checkpoint once, records per-frame STAND_FINAL traces, then
compares the 40-frame (0.8 s) hold window pass counts under tilt<0.25 vs
tilt<0.20 (all other stand_ok conditions unchanged). Zero loss required to
adopt 0.20. NOTE (记录): model_1147 has no surviving final frames, so this
only covers the first seconds after standing up.

Usage:
  python tilt_paired_check.py --checkpoint <ckpt> [--episodes 64] [--seed 42]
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
from sit_stand.mdp.state import compute_metrics, get_state, robot_weight, PHASE_STAND_FINAL


def max_run(x):
  run = torch.zeros(x.shape[1], dtype=torch.long)
  best = torch.zeros_like(run)
  for row in x:
    run = (run + 1) * row.long()
    best = torch.maximum(best, run)
  return best


def main(
    checkpoint: str,
    out: str = "logs/stage1a/tilt_paired_check.json",
    npz_out: str = "logs/stage1a/tilt_paired_trace.npz",
    episodes: int = 64,
    seed: int = 42,
    episode_length_s: float = 10.0,
):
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
  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_tilt_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy(); policy.eval()
  st = get_state(env)
  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  trace = []
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  obs, _ = env_wrapped.reset()
  for step in range(steps):
    with torch.no_grad():
      actions = policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    fresh = ~finished
    m = compute_metrics(env)
    bw = robot_weight(env)
    foot = torch.stack([m["left_foot_force"], m["right_foot_force"]], dim=-1) / bw.clamp(min=1.0).unsqueeze(-1)
    bad = m["forbidden_torso_contact"] | m["forbidden_leg_contact"]
    trace.append(dict(
      phase=torch.where(fresh, st.phase, torch.full_like(st.phase, -1)).cpu(),
      pz=torch.where(fresh, m["pelvis_z"], torch.full_like(m["pelvis_z"], -1)).cpu(),
      tilt=torch.where(fresh, m["torso_tilt"], torch.full_like(m["torso_tilt"], 99)).cpu(),
      foot=torch.where(fresh.unsqueeze(-1), foot, torch.full_like(foot, -1)).cpu(),
      seat=torch.where(fresh, m["seat_contact"], torch.zeros_like(m["seat_contact"])).cpu(),
      feet=torch.where(fresh, m["both_feet"], torch.zeros_like(m["both_feet"])).cpu(),
      bad=torch.where(fresh, bad, torch.ones_like(bad)).cpu(),
    ))
    finished = finished | dones
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).squeeze(-1))
  env.close()

  def k(name):
    return torch.stack([t[name] for t in trace])

  phase = k("phase")
  final = phase == PHASE_STAND_FINAL
  pz_thr = 0.389  # current stand_height_tol 0.031 on 0.42-0.031? -> uses thresholds; stand_ok uses pz>=stand_height-tol
  base = final & (~k("seat")) & k("feet") & (~k("bad")) & (k("pz") >= pz_thr) & (k("foot").amin(-1) >= 0.30)
  ok25 = base & (k("tilt") < 0.25)
  ok20 = base & (k("tilt") < 0.20)
  p25 = max_run(ok25) >= 40
  p20 = max_run(ok20) >= 40
  lost = (p25 & ~p20)
  tilt_final = k("tilt")[final]
  result = {
    "checkpoint": checkpoint,
    "episodes": n,
    "seed": seed,
    "pz_threshold": pz_thr,
    "pass_0.25": int(p25.sum()),
    "pass_0.20": int(p20.sum()),
    "lost_0.20_vs_0.25": int(lost.sum()),
    "lost_env_ids": torch.nonzero(lost, as_tuple=False).flatten().tolist(),
    "tilt_in_final": {
      "median": round(float(tilt_final.median()), 4) if bool(final.any()) else None,
      "p95": round(float(tilt_final.quantile(0.95)), 4) if bool(final.any()) else None,
      "max": round(float(tilt_final.max()), 4) if bool(final.any()) else None,
    },
    "frames_in_final_per_env": bool(final.any()),
    "note": "zero loss required to adopt 0.20; coverage limited to surviving frames",
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  np.savez_compressed(npz_out, tilt=k("tilt").numpy(), phase=phase.numpy(), pz=k("pz").numpy())
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  tyro.cli(main)
