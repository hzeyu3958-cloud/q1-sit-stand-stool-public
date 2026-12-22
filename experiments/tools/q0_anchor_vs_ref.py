"""Q0 check: STAND_FINAL entry anchor x (stool frame) vs reference stand px.

记录 2026-12-22 evening: if the entry anchor sits ~4 cm BEHIND the
reference standing x (0.2211), forward drift is actually reference tracking,
and the stand_hold gaussian position term fights ref_tracking.
Also records ref_pelvis_local x at entry (what ref_tracking pulls toward).
"""
import sys, os, json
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
from sit_stand.mdp.state import compute_metrics, get_state, PHASE_STAND_FINAL


def main(
    checkpoint: str,
    out: str = "logs/stage1a/q0_anchor_vs_ref.json",
    episodes: int = 32,
    seed: int = 42,
    episode_length_s: float = 10.0,
    deterministic: bool = True,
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
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q0_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()
  st = get_state(env)
  robot = env.scene["robot"]
  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  obs, _ = env_wrapped.reset()
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  recorded = {}
  enter_t = [-1.0] * n
  for step in range(steps):
    with torch.no_grad():
      if deterministic and hasattr(policy, "act_inference"):
        actions = policy.act_inference(obs)
      else:
        actions = policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    compute_metrics(env)
    in_final = (st.phase == PHASE_STAND_FINAL) & ~finished
    for i in torch.nonzero(in_final, as_tuple=False).flatten().tolist():
      if i not in recorded:
        anchor = st.stand_anchor_xy[i]
        stool = st.stool_pos[i]
        recorded[int(i)] = {
          "enter_t": round((step + 1) * dt, 2),
          "anchor_local_x": round(float(anchor[0] - stool[0]), 4),
          "anchor_local_y": round(float(anchor[1] - stool[1]), 4),
          "ref_pelvis_local_x_at_entry": round(float(st.ref_pelvis_local[i, 0]), 4),
          "ref_pelvis_local_z_at_entry": round(float(st.ref_pelvis_local[i, 2]), 4),
          "pelvis_local_x_at_entry": round(float(robot.data.root_link_pos_w[i, 0] - stool[0]), 4),
        }
    fresh = dones & ~finished
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh
    if len(recorded) >= n - 2:
      break
  env.close()
  import numpy as np
  ax = [r["anchor_local_x"] for r in recorded.values()]
  rx = [r["ref_pelvis_local_x_at_entry"] for r in recorded.values()]
  px = [r["pelvis_local_x_at_entry"] for r in recorded.values()]
  result = {
    "checkpoint": checkpoint,
    "n": len(recorded),
    "ref_stand_px": 0.2211,
    "anchor_local_x": {"median": round(float(np.median(ax)), 4), "min": round(float(min(ax)), 4), "max": round(float(max(ax)), 4)},
    "ref_pelvis_x_at_entry": {"median": round(float(np.median(rx)), 4)},
    "pelvis_local_x_at_entry": {"median": round(float(np.median(px)), 4)},
    "anchor_minus_ref_stand": round(float(np.median(ax)) - 0.2211, 4),
    "note": "anchor BEHIND reference by this amount (negative = behind)",
    "episodes": recorded,
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
  tyro.cli(main)
