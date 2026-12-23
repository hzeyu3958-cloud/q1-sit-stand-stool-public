"""Q6c: snapshot-slot survival eval (stop-loss gates, 记录 round 6).

Forces stand_snapshot_frac=1.0 so every env resets directly from the
stand-entry pool; N=64, 15 s, deterministic option. Reports survivors,
term reasons, success (stand_ok reached), median death time.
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
from sit_stand.mdp.state import get_state, PHASE_STAND_FINAL, robot_weight


def main(
    checkpoint: str,
    seed: int = 42,
    episodes: int = 64,
    episode_length_s: float = 15.0,
    deterministic: bool = False,
    out: str = "logs/stage1a/q6c_snap_eval.json",
):
  device = "cuda:0"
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
  # force ALL envs into stand-entry snapshots
  cfg.events["reset_sit_stand"].params["stand_snapshot_frac"] = 1.0
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q6c_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()
  robot = env.scene["robot"]
  st = get_state(env)
  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(episode_length_s / dt))
  bw = robot_weight(env).clamp(min=1.0)

  obs, _ = env_wrapped.reset()
  print("phases:", st.phase.tolist()[:8], "...")
  finished = torch.zeros(n, dtype=torch.bool, device=env.device)
  term_reason = ["running"] * n
  term_time = [-1.0] * n
  succ = torch.zeros(n, dtype=torch.bool, device=env.device)
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])

  for step in range(steps):
    with torch.no_grad():
      actions = policy.act_inference(obs) if hasattr(policy, "act_inference") else policy(obs)
      if deterministic:
        actions = actions  # deterministic policy (eval mode, mean action)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    fresh = dones & ~finished
    succ = succ | (st.success & ~finished)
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

  survivors = sum(1 for r in term_reason if r in ("running", "time_out"))
  env.close()
  times = [term_time[i] for i in range(n) if term_reason[i] not in ("running", "time_out")]
  result = {
    "checkpoint": checkpoint,
    "seed": seed,
    "n": n,
    "deterministic": bool(deterministic),
    "survivors": survivors,
    "success_envs": int(succ.sum()),
    "term_reasons": dict(Counter(term_reason)),
    "median_death_s": float(np.median(times)) if times else None,
    "death_times": times,
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  tyro.cli(main)
