"""Q4 t=0 vs entry ankle-center splay: where does the 0.29 m come from?

Measure ankle-center world x/y + root z at: t=0 (post-reset), sit-stable
(t=2s, before rise), rise start, and STAND_FINAL entry. 16 envs, deterministic.
"""
import sys, os, json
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
from dataclasses import asdict
from sit_stand.mdp.state import get_state, PHASE_STAND_FINAL, PHASE_SIT, PHASE_RISE


def main(
    checkpoint: str,
    out: str = "logs/stage1a/q4_splay_timeline.json",
    episodes: int = 16,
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
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q4s_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  robot = env.scene["robot"]
  st = get_state(env)
  bl = robot.body_names.index("left_ankle_roll_link")
  br = robot.body_names.index("right_ankle_roll_link")
  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))

  obs, _ = env_wrapped.reset()

  def ankle_xy():
    p = robot.data.body_link_pos_w
    return ([round(float(p[i, bl, 0]), 4) for i in range(n)],
            [round(float(p[i, bl, 1]), 4) for i in range(n)],
            [round(float(p[i, br, 0]), 4) for i in range(n)],
            [round(float(p[i, br, 1]), 4) for i in range(n)],
            [round(float(robot.data.root_link_pos_w[i, 2]), 4) for i in range(n)])

  t0 = ankle_xy()
  entered = [-1] * n
  entry = None
  sit_stable = None
  rise_start = None
  finished = torch.zeros(n, dtype=torch.bool, device=device)

  for step in range(steps):
    with torch.no_grad():
      actions = policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    t = (step + 1) * dt
    phase = st.phase
    if sit_stable is None and bool((phase == PHASE_SIT).all()) and t > 1.5:
      sit_stable = (round(t, 2), ankle_xy())
    if rise_start is None and bool((phase == PHASE_RISE).any()):
      rise_start = (round(t, 2), ankle_xy())
    in_final = (phase == PHASE_STAND_FINAL) & ~finished
    for i in torch.nonzero(in_final, as_tuple=False).flatten().tolist():
      if entered[i] < 0:
        entered[i] = step
        entry = (round(t, 2), ankle_xy())
    finished = finished | dones
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    if entry is not None and step > entered[0] + int(0.2 / dt):
      break

  env.close()
  result = {"t0": t0, "sit_stable": sit_stable, "rise_start": rise_start, "entry": entry}
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  for label in ("t0", "sit_stable", "rise_start", "entry"):
    v = result[label]
    if v is None:
      print(label, "n/a"); continue
    if label == "t0":
      t, xy = 0.0, v
    else:
      t, xy = v
    lx, ly, rx, ry, rz = xy
    splay = [round(ly[i] - ry[i], 3) for i in range(n)]
    mid = float(np.median(splay))
    print(f"{label:11s} t={t}: root_z median {float(np.median(rz)):.3f}  splay(L-R) median {mid:.3f}  min {min(splay):.3f} max {max(splay):.3f}")

if __name__ == "__main__":
  tyro.cli(main)
