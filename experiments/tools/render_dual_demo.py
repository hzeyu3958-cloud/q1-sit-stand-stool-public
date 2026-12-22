"""Demo render: sit still for SIT_SECONDS, then rise (dual-policy switch).

0-SIT_SECONDS: model_399 (Stage-1 sit master, 94-dim obs = rise_a obs minus
the trailing rise_u) drives the robot; it only knows how to sit and hold.
rise_frames is frozen at 0 during this window so the time-driven rise
reference stays at its seated start (same obs distribution 399 trained on).
SIT_SECONDS-end: switch to the rise policy (model_1147, 95-dim, full obs);
it executes its trained rise. rise_attempt_failed termination is removed
(snapshot reset sets sit_achieved=True which would kill a 15 s sit at 3 s).

Demo only - formal acceptance still uses the strict single-policy protocol.
"""
import sys, os, json, copy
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


def _patch_policy_tensors(policy, state_dict) -> list[str]:
  """Assign checkpoint tensors into a copied policy object by name suffix."""
  patched = []
  named = list(policy.named_parameters()) + list(policy.named_buffers())
  for ck, ct in state_dict.items():
    for tk, tv in named:
      if tk == ck or tk.endswith("." + ck):
        ct2 = ct.to(device=tv.device, dtype=tv.dtype)
        if tuple(tv.shape) == tuple(ct2.shape):
          tv.data.copy_(ct2)
        else:
          tv.data = ct2.clone()
        patched.append(f"{tk}<-{ck}")
        break
  return patched


def main(
    rise_checkpoint: str = "logs/rsl_rl/q1_sit_stand_stool/2026-12-22_16-10-22_s1a_rise6/model_1147.pt",
    sit_checkpoint: str = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt",
    out: str = "eval_outputs/dual_demo/sit15_then_rise.mp4",
    sit_seconds: float = 15.0,
    episode_length_s: float = 30.0,
    seed: int = 42,
):
  cfg = make_sit_stand_env_cfg("rise_a", play=False)
  cfg.scene.num_envs = 1
  cfg.sim.nconmax = 60
  cfg.sim.njmax = 120
  cfg.episode_length_s = float(episode_length_s)
  cfg.auto_reset = False
  cfg.seed = int(seed)
  cfg.arm_action_scale = 0.10
  cfg.pitch_ema_tau_s = 4.0
  cfg.soft_limit_terminate = True
  if "rise_attempt_failed" in cfg.terminations:
    del cfg.terminations["rise_attempt_failed"]
  train_yaml = _load_training_env_yaml(rise_checkpoint)
  if train_yaml:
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
      cfg.arm_action_scale = float(train_yaml["arm_action_scale"])
    if "pitch_ema_tau_s" in train_yaml:
      cfg.pitch_ema_tau_s = float(train_yaml["pitch_ema_tau_s"])
  sync_reward_weights(cfg)
  sync_randomization(cfg)
  sync_action_scale(cfg)
  sync_obs_extras(cfg)

  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
  env_wrapped = RslRlVecEnvWrapper(env)
  tmp = Path(out).parent / "_runner_tmp"
  tmp.mkdir(parents=True, exist_ok=True)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg(TASK)), str(tmp), device)
  runner.load(rise_checkpoint)
  rise_policy = runner.alg.get_policy()
  rise_policy.eval()

  ck = torch.load(sit_checkpoint, map_location=device)
  sit_sd = ck.get("actor_state_dict", ck.get("model_state_dict", ck))
  sit_obs_dim = int(sit_sd["mlp.0.weight"].shape[1])
  sit_policy = copy.deepcopy(rise_policy)
  patched = _patch_policy_tensors(sit_policy, sit_sd)
  sit_policy.eval()
  print(f"[sit policy] obs_dim={sit_obs_dim} patched {len(patched)} tensors; sample:", patched[:4])

  obs, _ = env_wrapped.reset()
  st = get_state(env)
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  frames = []
  phase_names = ["stand_init", "squat", "sit", "rise", "stand_final"]
  phase_log = []
  switch_t = float(sit_seconds)
  switched = False
  done_t = None
  reason = "complete"
  m = compute_metrics(env)
  for step in range(steps):
    t = step * dt
    if t < switch_t:
      st.rise_frames[:] = 0  # freeze rise reference during the sit window
      sit_obs = obs.clone()
      sit_obs["actor"] = obs["actor"][..., :sit_obs_dim]
      with torch.no_grad():
        actions = sit_policy(sit_obs)
    else:
      if not switched:
        print(f"[switch] t={t:.2f}s phase={phase_names[int(st.phase[0].item())]}")
        switched = True
      with torch.no_grad():
        actions = rise_policy(obs)
    obs, rewards, dones, extras = env_wrapped.step(actions)
    st = get_state(env)
    m = compute_metrics(env)
    ph = int(st.phase[0].item())
    if not phase_log or phase_log[-1]["phase"] != ph:
      phase_log.append({"time": round(t, 2), "phase": ph, "name": phase_names[ph]})
    frames.append(np.asarray(env.render()))
    if bool(dones[0].item()):
      done_t = round(t, 2)
      reason = "time_out"
      tm = env.termination_manager
      for name in list(getattr(tm, "active_terms", []) or []):
        try:
          if bool(tm.get_term(name)[0]):
            reason = name
            break
        except Exception:
          continue
      if reason != "time_out":
        break
    if switched and bool(st.success[0].item()) and t > switch_t + 6.0:
      done_t = round(t, 2)
      reason = "success_hold_done"
      break

  import imageio.v2 as imageio
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  w = imageio.get_writer(out, fps=int(round(1.0 / dt)), macro_block_size=1)
  for fr in frames:
    w.append_data(fr)
  w.close()

  summary = {
    "rise_checkpoint": rise_checkpoint,
    "sit_checkpoint": sit_checkpoint,
    "sit_seconds": switch_t,
    "episode_length_s": episode_length_s,
    "video": out,
    "frames": len(frames),
    "duration_s": round(len(frames) * dt, 2),
    "ended_at_s": done_t,
    "end_reason": reason,
    "phase_timeline": phase_log,
    "success": bool(st.success[0].item()),
    "final_pelvis_z": round(float(m["pelvis_z"][0].item()), 4),
    "final_torso_tilt": round(float(m["torso_tilt"][0].item()), 4),
    "note": "dual-policy demo: model_399 sits, model_1147 rises; rise_attempt_failed termination removed for the demo window",
  }
  Path(out).with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
  print(json.dumps(summary, indent=2, ensure_ascii=False))
  env.close()


if __name__ == "__main__":
  tyro.cli(main)
