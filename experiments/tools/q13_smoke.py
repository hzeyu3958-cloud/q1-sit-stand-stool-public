"""rise13 smoke test: wait-gate env + expanded checkpoint load.

Checks:
  - obs dims actor 96 / critic 100 with go_signal last
  - expanded model_1245_go.pt loads into the runner
  - go latch timeline with wait_go_fixed_s=3.0 (seated spawn, snapshot pool)
  - early_seat_leave term registered; go stays -1 before 3s, +1 after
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
from sit_stand.mdp.state import get_state

TASK = "Q1-SitStand-Stool-v0"
CKPT = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245_go.pt"

cfg = load_env_cfg(TASK)
apply_stage_defaults(cfg, "rise_a")
cfg.obs_extras = True
cfg.wait_go_enabled = True
cfg.wait_go_fixed_s = 3.0
sync_reward_weights(cfg)
sync_randomization(cfg)
sync_action_scale(cfg)
sync_obs_extras(cfg)
assert "go_signal" in cfg.observations["actor"].terms, "go_signal missing from actor obs"
assert "go_signal" in cfg.observations["critic"].terms, "go_signal missing from critic obs"
assert "early_seat_leave" in cfg.rewards, "early_seat_leave not registered"
print("reward early_seat_leave weight:", cfg.rewards["early_seat_leave"].weight)

cfg.episode_length_s = 8.0
cfg.scene.num_envs = 1
cfg.auto_reset = False
cfg.seed = 42
# smoke: mechanical checks only — no terminations, zero actions
for name in list(cfg.terminations.keys()):
  if name != "time_out":
    del cfg.terminations[name]
for group in cfg.observations.values():
  group.enable_corruption = False

device = "cuda:0"
env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
env_wrapped = RslRlVecEnvWrapper(env)
dims = env.observation_manager.group_obs_dim
print("obs dims:", {k: tuple(v) if hasattr(v, "__len__") else v for k, v in dims.items()})

tmp = Path("/tmp/_q13_smoke")
tmp.mkdir(parents=True, exist_ok=True)
runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg(TASK)), str(tmp), device)
runner.load(CKPT)
policy = runner.alg.get_policy()
policy.eval()
print("EXPANDED CHECKPOINT LOADED OK")

obs, _ = env_wrapped.reset()
st = get_state(env)
dt = float(env.step_dt)
steps = int(round(12.0 / dt))
actor_dim = obs["actor"].shape[-1]
go_col = obs["actor"][0, -1].item()
print(f"actor obs dim={actor_dim}, go col at t=0: {go_col:+.1f}")
assert actor_dim == 96, actor_dim
assert go_col == -1.0, go_col

go_t = None
rise_start = None
zero = torch.zeros(1, 22, device=device)
for step in range(steps):
  t = step * dt
  obs, rewards, dones, extras = env_wrapped.step(zero)
  st = get_state(env)
  g = obs["actor"][0, -1].item()
  if go_t is None and g > 0:
    go_t = round(t + dt, 2)
  rf = int(st.rise_frames[0].item())
  if rise_start is None and rf > 0:
    rise_start = round(t + dt, 2)
  if step % 25 == 0:
    print("t=%.2f go_col=%+.1f phase=%d rise_frames=%d seat_sup=%.2f" % (
      t + dt, g, int(st.phase[0].item()), rf, float(st.unload_frames[0].item()) * 0.0))
  if bool(dones[0].item()):
    print("done at", t)
    break

print("go flipped at ~", go_t, "s (expect ~3.0); rise ref started at", rise_start)
assert go_t is not None and abs(go_t - 3.0) < 0.15, f"go flip at {go_t}"
assert rise_start is not None and abs(rise_start - 3.0) < 0.15, f"rise clock at {rise_start}"
env.close()
print("SMOKE PASS")
