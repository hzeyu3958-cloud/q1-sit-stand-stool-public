"""Probe: does the robot physically stand up under acceptance config?

No rendering. Prints per-second pelvis_z, seat contact, phase, success.
"""
from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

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


class _AnyTagLoader(yaml.SafeLoader):
  pass


def _any_python_tag(loader, _tag_suffix, node):
  if isinstance(node, yaml.ScalarNode):
    return None
  if isinstance(node, yaml.SequenceNode):
    return [None] * len(node.value)
  return None


_AnyTagLoader.add_multi_constructor("tag:yaml.org,2002:python/", _any_python_tag)

TASK = "Q1-SitStand-Stool-v0"


def main(
  checkpoint: str = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245.pt",
  gate_s: float = 15.0,
  episode_length_s: float = 30.0,
  seed: int = 42,
):
  cfg = load_env_cfg(TASK)
  apply_stage_defaults(cfg, "rise15")
  train_yaml = {}
  env_yaml = Path(checkpoint).parent / "params" / "env.yaml"
  if env_yaml.exists():
    train_yaml = yaml.load(env_yaml.read_text(encoding="utf-8"), Loader=_AnyTagLoader) or {}
  for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating",
              "load_shaping", "reference", "thresholds", "wrist_clearance",
              "leg_clearance", "joint_soft_margin", "stool"):
    src = train_yaml.get(key)
    if isinstance(src, dict):
      dst = getattr(cfg, key, None)
      if dst is None:
        continue
      for k, v in src.items():
        if hasattr(dst, k):
          try:
            setattr(dst, k, v)
          except Exception:
            pass
  if isinstance(train_yaml.get("decimation"), (int, float)):
    cfg.decimation = int(train_yaml["decimation"])
  if "obs_extras" in train_yaml:
    _oe = train_yaml["obs_extras"]
    cfg.obs_extras = _oe if isinstance(_oe, bool) else str(_oe).strip().lower() in ("1", "true", "yes")
  sync_reward_weights(cfg)
  sync_randomization(cfg)
  sync_action_scale(cfg)
  sync_obs_extras(cfg)
  if str(train_yaml.get("stage", "")) == "rise_a" and bool(cfg.obs_extras):
    from sit_stand.config import ObservationTermCfg as _OTC
    from sit_stand.mdp import observations as _obs_mod
    for _gname in ("actor", "critic"):
      _grp = cfg.observations.get(_gname)
      if _grp is not None and "rise_u" not in _grp.terms:
        _grp.terms["rise_u"] = _OTC(func=_obs_mod.rise_u, params={})
  cfg.stand_final_ref_bias = {}
  cfg.bias_enabled = False

  _rs = cfg.events["reset_sit_stand"]
  _rs.params["init_seated"] = True
  _rs.params["preset_sit_hold"] = True
  _rs.params["seated_snapshot_file"] = "logs/stage1a/seated_snapshots_m399.npz"
  cfg.sit_hold_gate_s = float(gate_s)

  cfg.episode_length_s = float(episode_length_s)
  cfg.scene.num_envs = 1
  cfg.auto_reset = False
  cfg.seed = int(seed)
  for group in cfg.observations.values():
    group.enable_corruption = False

  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  tmp = Path("/tmp/_probe_tmp")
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
  print("thresholds stand:", asdict(cfg.thresholds).get("stand_pelvis_z", "?"), "| stand_ok pz thr")
  next_sec = 0
  for step in range(steps):
    t = step * dt
    if t >= next_sec:
      m = compute_metrics(env)
      ph = int(st.phase[0].item())
      pz = float(m["pelvis_z"][0].item())
      seat = bool(m["seat_contact"][0].item())
      rf = int(st.rise_frames[0].item())
      print("t=%5.2f phase=%-12s rise_frames=%3d pz=%.4f seat=%s succ=%s" % (
        t, phase_names[ph], rf, pz, seat, bool(st.success[0].item())))
      next_sec += 1.0
    with torch.no_grad():
      actions = policy(obs)
    obs, rewards, dones, extras = env_wrapped.step(actions)
    st = get_state(env)
    if bool(dones[0].item()) and t > 1.0:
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
