"""Probe rise13 checkpoints in the TRAINING env (rise_a + wait gate).

Seated spawn from the snapshot pool, fixed go time, terminations on.
Prints per-second: phase, rise_frames, pz, seat support, go col.
"""
from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)

import sit_stand  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from sit_stand.config import (
  apply_stage_defaults,
  sync_action_scale,
  sync_obs_extras,
  sync_randomization,
  sync_reward_weights,
)
from sit_stand.mdp.state import compute_metrics, get_state

TASK = "Q1-SitStand-Stool-v0"


def main(
  checkpoint: str = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_13-39-25_s1a_rise13/model_1294.pt",
  go_s: float = 5.0,
  episode_length_s: float = 15.0,
  seed: int = 42,
):
  cfg = load_env_cfg(TASK)
  apply_stage_defaults(cfg, "rise_a")
  sync_reward_weights(cfg)
  sync_randomization(cfg)
  sync_action_scale(cfg)
  cfg.obs_extras = True
  cfg.wait_go_enabled = True
  cfg.wait_go_fixed_s = float(go_s)
  sync_obs_extras(cfg)
  cfg.stand_final_ref_bias = {}
  cfg.bias_enabled = False
  cfg.episode_length_s = float(episode_length_s)
  cfg.scene.num_envs = 4
  cfg.auto_reset = False
  cfg.seed = int(seed)
  for group in cfg.observations.values():
    group.enable_corruption = False
  if "reset_sit_stand" in cfg.events:
    rs = cfg.events["reset_sit_stand"]
    rs.params["stand_snapshot_frac"] = 0.0  # all seated spawns
    rs.params["seated_snapshot_file"] = "logs/stage1a/seated_snapshots_m399.npz"

  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  tmp = Path("/tmp/_q13_probe")
  tmp.mkdir(parents=True, exist_ok=True)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg(TASK)), str(tmp), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  obs, _ = env_wrapped.reset()
  st = get_state(env)
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  phase_names = ["stand_init", "squat", "sit", "rise", "stand_final"]
  next_sec = 0
  for step in range(steps):
    t = step * dt
    if t >= next_sec:
      m = compute_metrics(env)
      g = obs["actor"][0, -1].item()
      print("t=%5.2f phase=%-11s go=%+.0f rf=%3d pz=%.3f seat=%d succ=%s" % (
        t, phase_names[int(st.phase[0].item())], g, int(st.rise_frames[0].item()),
        float(m["pelvis_z"][0].item()), int(m["seat_contact"][0].item()),
        bool(st.success[0].item())))
      next_sec += 1.0
    with torch.no_grad():
      actions = policy(obs)
    obs, rewards, dones, extras = env_wrapped.step(actions)
    st = get_state(env)
    if bool(dones[0].item()):
      tm = env.termination_manager
      reason = "time_out"
      for name in list(getattr(tm, "active_terms", []) or []):
        try:
          if bool(tm.get_term(name)[0]):
            reason = name
            break
        except Exception:
          continue
      print("DONE at t=%.2f reason=%s" % (t, reason))
      break
  env.close()


if __name__ == "__main__":
  import tyro
  tyro.cli(main)
