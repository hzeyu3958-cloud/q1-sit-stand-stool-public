"""Acceptance-configuration video render (single policy, full chain).

Mirrors evaluate_sit_stand.py acceptance mode exactly:
  stage rise15 + spawn-seated (snapshot pool, preset obs) + sit_hold_gate_s
  time gate (rise allowed only after the gate) + frozen success obs + no bias.

Records frames to an mp4 so the standing-up behaviour can be inspected.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import tyro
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
from sit_stand.mdp.state import get_state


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


def _load_training_env_yaml(checkpoint: str) -> dict | None:
  env_yaml = Path(checkpoint).parent / "params" / "env.yaml"
  if not env_yaml.exists():
    return None
  try:
    return yaml.load(env_yaml.read_text(encoding="utf-8"), Loader=_AnyTagLoader) or {}
  except Exception:
    return None


def main(
  checkpoint: str = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245.pt",
  out: str = "eval_outputs/render_accept/sit15_rise_stand.mp4",
  gate_s: float = 15.0,
  episode_length_s: float = 30.0,
  seed: int = 42,
  frame_every: int = 2,
):
  cfg = load_env_cfg(TASK)
  apply_stage_defaults(cfg, "rise15")

  train_yaml = _load_training_env_yaml(checkpoint) or {}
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
  if "arm_action_scale" in train_yaml:
    try:
      cfg.arm_action_scale = float(train_yaml["arm_action_scale"])
    except Exception:
      pass
  if "obs_extras" in train_yaml:
    _oe = train_yaml["obs_extras"]
    cfg.obs_extras = _oe if isinstance(_oe, bool) else str(_oe).strip().lower() in ("1", "true", "yes")
  if "pitch_ema_tau_s" in train_yaml:
    try:
      cfg.pitch_ema_tau_s = float(train_yaml["pitch_ema_tau_s"])
    except Exception:
      pass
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
  # acceptance-mode bias handling: training was bias-free
  cfg.stand_final_ref_bias = {}
  cfg.bias_enabled = False

  # spawn seated from the snapshot pool, obs preset exactly as trained
  if "reset_sit_stand" not in cfg.events:
    raise SystemExit("reset_sit_stand event missing")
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
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
  env_wrapped = RslRlVecEnvWrapper(env)
  tmp = Path(out).parent / "_runner_tmp"
  tmp.mkdir(parents=True, exist_ok=True)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg(TASK)), str(tmp), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  obs, _ = env_wrapped.reset()
  st = get_state(env)
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  frames = []
  phase_names = ["stand_init", "squat", "sit", "rise", "stand_final"]
  timeline = []
  success_t = None
  rise_t = None
  done_reason = "complete"
  done_t = None
  from sit_stand.mdp.state import compute_metrics
  m = compute_metrics(env)
  for step in range(steps):
    t = step * dt
    ph = int(st.phase[0].item())
    if not timeline or timeline[-1]["phase"] != ph:
      timeline.append({"time": round(t, 2), "phase": ph, "name": phase_names[ph]})
      if ph == 3 and rise_t is None:
        rise_t = round(t, 2)
    if success_t is None and bool(st.success[0].item()):
      success_t = round(t, 2)
    with torch.no_grad():
      actions = policy(obs)
    obs, rewards, dones, extras = env_wrapped.step(actions)
    st = get_state(env)
    m = compute_metrics(env)
    if step % frame_every == 0:
      frames.append(np.asarray(env.render()))
    if bool(dones[0].item()):
      done_t = round(t, 2)
      done_reason = "time_out"
      tm = env.termination_manager
      for name in list(getattr(tm, "active_terms", []) or []):
        try:
          if bool(tm.get_term(name)[0]):
            done_reason = name
            break
        except Exception:
          continue
      if done_reason != "time_out":
        break

  import imageio.v2 as imageio
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  fps = int(round(1.0 / dt / max(1, frame_every)))
  w = imageio.get_writer(out, fps=fps, macro_block_size=1)
  for fr in frames:
    w.append_data(fr)
  w.close()

  summary = {
    "checkpoint": checkpoint,
    "video": out,
    "gate_s": gate_s,
    "episode_length_s": episode_length_s,
    "seed": seed,
    "frames": len(frames),
    "fps": fps,
    "duration_s": round(len(frames) * frame_every * dt, 2),
    "rise_at_s": rise_t,
    "success_at_s": success_t,
    "ended_at_s": done_t,
    "end_reason": done_reason,
    "phase_timeline": timeline,
    "final_pelvis_z": round(float(m["pelvis_z"][0].item()), 4),
    "final_torso_tilt": round(float(m["torso_tilt"][0].item()), 4),
  }
  Path(out).with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
  print(json.dumps(summary, indent=2, ensure_ascii=False))
  env.close()


if __name__ == "__main__":
  tyro.cli(main)
