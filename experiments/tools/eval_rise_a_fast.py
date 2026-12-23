"""Fast parallel evaluation of a Stage A (rise_a) checkpoint.

Strict-termination fast gate: restores the training params/env.yaml config
from the checkpoint dir (same policy as evaluate_sit_stand.py), terminates on
soft limits, records per-env termination reasons. auto_reset=False with a
manual reset of EVERY done env (mjlab requires reset before the next step,
even for envs already marked finished earlier). Iteration gate only; formal
acceptance still uses the full rise15 20-turn x 2-seed protocol.
"""
import sys, os, json, math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import yaml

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
_FALLBACK_TERMS = ["time_out", "tilt_exceeded", "base_height_too_low",
                   "forbidden_torso_contact", "forbidden_leg_contact",
                   "joint_soft_limit", "nonfinite", "seat_penetration",
                   "lean_back_warning", "rise_attempt_failed"]


def _load_training_env_yaml(checkpoint: str) -> dict | None:
  ckpt_path = Path(checkpoint)
  if not ckpt_path.is_absolute():
    ckpt_path = Path(REPO) / ckpt_path
  env_yaml = ckpt_path.parent / "params" / "env.yaml"
  if not env_yaml.exists():
    return None
  try:
    return yaml.load(env_yaml.read_text(encoding="utf-8"), Loader=_AnyTagLoader) or {}
  except Exception:
    return None


def main(
    checkpoint: str,
    out: str = "logs/stage1a/eval_fast.json",
    episodes: int = 64,
    seed: int = 42,
    episode_length_s: float = 10.0,
    deterministic: bool = False,
    allow_missing_train_config: bool = False,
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
  train_yaml = _load_training_env_yaml(checkpoint)
  if train_yaml is None and not allow_missing_train_config:
    raise SystemExit(
      "[ERROR] training params/env.yaml not found next to checkpoint: "
      + str(Path(checkpoint).parent / "params" / "env.yaml")
      + " (use --allow_missing_train_config to force defaults, NOT recommended)"
    )
  if train_yaml:
    for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating",
                "load_shaping", "reference", "thresholds", "wrist_clearance",
                "leg_clearance", "joint_soft_margin", "stool", "target_cap"):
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
    if "pitch_ema_tau_s" in train_yaml:
      try:
        cfg.pitch_ema_tau_s = float(train_yaml["pitch_ema_tau_s"])
      except Exception:
        pass
  sync_reward_weights(cfg)
  sync_randomization(cfg)
  sync_action_scale(cfg)
  sync_obs_extras(cfg)
  cfg.stand_final_ref_bias = {}
  cfg.bias_enabled = False

  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  tmp = Path(out).parent / "_eval_tmp"
  tmp.mkdir(parents=True, exist_ok=True)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg(TASK)), str(tmp), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  robot = env.scene["robot"]
  joint_names = list(robot.joint_names)
  st = get_state(env)
  n = int(episodes)
  ever_success = torch.zeros(n, dtype=torch.bool, device=device)
  first_success = torch.full((n,), -1.0, device=device)
  max_pz = torch.zeros(n, device=device)
  max_support = torch.zeros(n, device=device)
  min_tilt = torch.full((n,), float("inf"), device=device)
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  obs, _ = env_wrapped.reset()
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  term_reason: list[str] = ["running"] * n
  term_time: list[float] = [-1.0] * n
  soft_joint: list[str] = [""] * n
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or _FALLBACK_TERMS)
  last_m = None

  for step in range(steps):
    with torch.no_grad():
      if deterministic and hasattr(policy, "act_inference"):
        actions = policy.act_inference(obs)
      else:
        actions = policy(obs)
    obs, rewards, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    m = compute_metrics(env)
    last_m = m  # pre-reset metrics of this step (valid final frame even on time_out)
    active = ~finished
    just = st.success & ~ever_success
    first_success = torch.where(just, torch.full_like(first_success, (step + 1) * dt), first_success)
    ever_success = ever_success | st.success
    max_pz = torch.maximum(max_pz, torch.where(active, m["pelvis_z"], torch.zeros_like(m["pelvis_z"])))
    max_support = torch.maximum(max_support, torch.where(active, m["support_frac"], torch.zeros_like(m["support_frac"])))
    min_tilt = torch.minimum(min_tilt, torch.where(active, m["torso_tilt"], torch.full_like(m["torso_tilt"], float("inf"))))

    fresh_done = dones & ~finished
    if bool(fresh_done.any()):
      for name in term_names:
        try:
          val = tm.get_term(name).bool()
        except Exception:
          continue
        hits = val & fresh_done
        if not bool(hits.any()):
          continue
        for i in torch.nonzero(hits, as_tuple=False).flatten().tolist():
          if term_reason[i] == "running":
            term_reason[i] = name
            term_time[i] = round((step + 1) * dt, 2)
      for i in torch.nonzero(fresh_done, as_tuple=False).flatten().tolist():
        if term_reason[i] == "joint_soft_limit":
          q = robot.data.joint_pos[i]
          lo = robot.data.soft_joint_pos_limits[i, :, 0]
          hi = robot.data.soft_joint_pos_limits[i, :, 1]
          viol = torch.where(q < lo, lo - q, torch.where(q > hi, q - hi, torch.zeros_like(q)))
          j = int(torch.argmax(viol).item())
          soft_joint[i] = f"{joint_names[j]}:{viol[j].item():.3f}rad@{term_time[i]}s"
    if bool(dones.any()):
      # mjlab requires EVERY done env to be reset before the next step,
      # including envs already marked finished that terminated again.
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh_done

  for i, r in enumerate(term_reason):
    if r == "running" and bool(finished[i]):
      term_reason[i] = "time_out" if term_time[i] < 0 else f"unknown@{term_time[i]}s"
  m = last_m if last_m is not None else compute_metrics(env)
  timeout_mask = torch.tensor([r == "time_out" for r in term_reason], device=device)
  alive_or_timeout = (~finished) | timeout_mask
  final_stand = (m["stand_ok"].bool() & alive_or_timeout)
  final_pz = m["pelvis_z"].detach().cpu().numpy()
  final_tilt = m["torso_tilt"].detach().cpu().numpy()
  success_cpu = ever_success.detach().cpu().numpy()
  reason_counts = dict(Counter(term_reason))
  result = {
    "checkpoint": checkpoint,
    "stage": "rise_a",
    "deterministic": bool(deterministic),
    "soft_limit_terminate": True,
    "episodes": n,
    "seed": seed,
    "success_count": int(success_cpu.sum()),
    "success_rate": float(success_cpu.mean()),
    "final_stand_count": int(final_stand.sum().item()),
    "termination_reasons": reason_counts,
    "soft_limit_joints": [s for s in soft_joint if s],
    "first_success_time": [round(float(v), 2) for v in first_success.detach().cpu().numpy()[success_cpu]],
    "final_pelvis_z": [round(float(v), 4) for v in final_pz],
    "final_tilt": [round(float(v), 4) for v in final_tilt],
    "max_pelvis_z": [round(float(v), 4) for v in max_pz.detach().cpu().numpy()],
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, indent=2))
  print("soft-limit joints:", result["soft_limit_joints"][:16])
  env.close()


if __name__ == "__main__":
  tyro.cli(main)
