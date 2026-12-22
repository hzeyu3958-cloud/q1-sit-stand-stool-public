"""Probe: replicate TRAINING conditions exactly and count termination causes.

Resolves the discrepancy between training-time Episode_Termination stats
(flc ~0.3/ep) and the strict fast eval (flc ~0.9/ep) for model_1345.
Uses auto_reset=True (training default), same randomization/reset path, and
counts fresh dones by termination term over a fixed wall of steps.
"""
import sys, os, json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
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
from sit_stand.mdp.state import compute_metrics, get_state


def main(
    checkpoint: str,
    out: str = "logs/stage1a/probe_train_conditions.json",
    envs: int = 256,
    seed: int = 42,
    wall_s: float = 60.0,
):
  cfg = make_sit_stand_env_cfg("rise_a", play=False)
  cfg.scene.num_envs = int(envs)
  cfg.sim.nconmax = 60
  cfg.sim.njmax = 120
  cfg.episode_length_s = 15.0
  cfg.seed = int(seed)
  cfg.arm_action_scale = 0.10
  cfg.pitch_ema_tau_s = 4.0
  cfg.soft_limit_terminate = True
  # NOTE: auto_reset left at training default (True)
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_probe_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  obs, _ = env_wrapped.reset()
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])
  dt = float(env.step_dt)
  steps = int(round(float(wall_s) / dt))
  dones_total = 0
  counts = Counter()
  success_count = 0
  for step in range(steps):
    with torch.no_grad():
      actions = policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    d = dones.bool()
    if bool(d.any()):
      dones_total += int(d.sum())
      for name in term_names:
        try:
          v = tm.get_term(name).bool() & d
        except Exception:
          continue
        c = int(v.sum())
        if c:
          counts[name] += c
    st = get_state(env)
    success_count += int((st.just_succeeded & d).sum())
  env.close()
  result = {
    "checkpoint": checkpoint,
    "envs": envs, "seed": seed, "wall_s": wall_s,
    "auto_reset": True,
    "total_dones": dones_total,
    "success_dones": success_count,
    "termination_counts": dict(counts),
    "flc_frac": round(counts.get("forbidden_leg_contact", 0) / max(dones_total, 1), 3),
    "timeout_frac": round(counts.get("time_out", 0) / max(dones_total, 1), 3),
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  tyro.cli(main)
