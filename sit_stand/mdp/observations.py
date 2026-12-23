"""Observation terms for Q1-SitStand-Stool-v0."""

from __future__ import annotations

import torch

from sit_stand.mdp.state import compute_metrics, get_state, robot_weight


def torso_tilt(env) -> torch.Tensor:
  """Torso tilt angle from vertical (rad), shape (B, 1)."""
  m = compute_metrics(env)
  return m["torso_tilt"].unsqueeze(-1)


def base_height_rel(env, stand_height: float) -> torch.Tensor:
  """Pelvis height relative to the standing pelvis height (m), shape (B, 1)."""
  m = compute_metrics(env)
  return (m["pelvis_z"] - stand_height).unsqueeze(-1)


def seat_rel_pos(env) -> torch.Tensor:
  """Vector from pelvis to seat top center in the base frame (m), shape (B, 3)."""
  m = compute_metrics(env)
  return m["seat_rel_b"]


def seat_contact_obs(env) -> torch.Tensor:
  """Seat contact indicators: [contact_found, penetration_norm] shape (B, 2)."""
  m = compute_metrics(env)
  found = m["seat_contact"].float()
  pen = torch.clamp(m["seat_penetration"] / 0.02, 0.0, 1.0)
  return torch.stack([found, pen], dim=-1)


def seat_support_frac(env) -> torch.Tensor:
  """Upward seat support force / robot weight, shape (B, 1)."""
  m = compute_metrics(env)
  return m["support_frac"].clamp(0.0, 2.0).unsqueeze(-1)


def ref_error(env) -> torch.Tensor:
  """Pelvis - reference pelvis in the stool frame (m), shape (B, 3)."""
  m = compute_metrics(env)
  return m["ref_err"]


def left_foot_contact(env) -> torch.Tensor:
  m = compute_metrics(env)
  return m["left_foot"].float().unsqueeze(-1)


def right_foot_contact(env) -> torch.Tensor:
  m = compute_metrics(env)
  return m["right_foot"].float().unsqueeze(-1)


def phase_progress(
  env, sit_hold_time: float, stand_hold_time: float
) -> torch.Tensor:
  """Current phase progress, shape (B, 5).

  [phase / 4, clamp(phase_time / 3, 0, 1), sit_frames / sit_hold_frames,
   stand_frames / stand_hold_frames, success]
  """
  st = get_state(env)
  b = env.num_envs
  dt = float(env.step_dt)
  hold_sit = max(1.0, sit_hold_time / dt)
  hold_stand = max(1.0, stand_hold_time / dt)
  phase_frac = st.phase.float() / 4.0
  phase_time = torch.clamp(st.phase_time / 3.0, 0.0, 1.0)
  sit_frac = torch.clamp(st.sit_frames.float() / hold_sit, 0.0, 1.0)
  stand_frac = torch.clamp(st.stand_frames.float() / hold_stand, 0.0, 1.0)
  # 2026-12-23: freeze the success feature at 0. The 0->1 flip at the success
  # moment acted as a behavior switch in the policy input (post-success sweep/
  # stumble deaths cluster exactly at the flip time). The success=0 branch is
  # the stable standing behavior; keeping it active forever removes the switch.
  success = torch.zeros_like(st.success.float())
  out = torch.stack([phase_frac, phase_time, sit_frac, stand_frac, success], dim=-1)
  return out.view(b, 5)


def rise_u(env) -> torch.Tensor:
  """Rise reference time fraction u in [0,1]; 0 outside the rise phase."""
  st = get_state(env)
  cfg = getattr(env, "cfg", None)
  ref = getattr(cfg, "reference", None)
  dt = float(env.step_dt)
  u = torch.clamp(st.rise_frames.float() * dt / max(float(getattr(ref, "rise_time_s", 2.2)), 1e-6), 0.0, 1.0)
  return torch.where(st.sit_achieved, u, torch.zeros_like(u)).unsqueeze(-1)


def base_ang_vel(env) -> torch.Tensor:
  """Root angular velocity in the base frame (rad/s), shape (B, 3)."""
  robot = env.scene["robot"]
  return robot.data.root_link_ang_vel_b


def base_lin_vel(env) -> torch.Tensor:
  """Root linear velocity in the base frame (m/s), shape (B, 3) [critic only]."""
  robot = env.scene["robot"]
  return robot.data.root_link_lin_vel_b


# ---------------------------------------------------------------------------
# 2026-12-21 audit observation features (only added when cfg.obs_extras=True)
# ---------------------------------------------------------------------------


def torso_pitch_margin(
  env,
  center: float = 0.13,
  scale: float = 0.10,
  lo: float = -3.0,
  hi: float = 6.0,
) -> torch.Tensor:
  """Signed fore-aft torso pitch margin, shape (B, 1).

  ``(torso_pitch_signed - center) / scale`` clipped to [lo, hi]: center is
  the lean-back cliff (~0.13 rad), so 0.01-0.05 rad changes are O(1).
  """
  m = compute_metrics(env)
  x = (m["torso_pitch_signed"] - float(center)) / max(float(scale), 1e-6)
  return torch.clamp(x, float(lo), float(hi)).unsqueeze(-1)


def pitch_ema_trend(env, scale: float = 0.04, clip: float = 5.0) -> torch.Tensor:
  """Slow pitch drift: (pitch - EMA_tau) / scale clipped to +-clip, shape (B, 1).

  With tau = 4 s the EMA lags a constant drift of 0.01 rad/s by ~0.04 rad, so
  ``scale=0.04`` puts the drift rate in the O(1) range a memoryless MLP can see.
  """
  m = compute_metrics(env)
  st = get_state(env)
  x = (m["torso_pitch_signed"] - st.pitch_ema) / max(float(scale), 1e-6)
  return torch.clamp(x, -float(clip), float(clip)).unsqueeze(-1)


def left_foot_load(env) -> torch.Tensor:
  """Left foot upward ground force / robot weight, clamped [0, 2], shape (B, 1)."""
  m = compute_metrics(env)
  w = torch.clamp(robot_weight(env), min=1.0)
  return torch.clamp(m["left_foot_force"] / w, 0.0, 2.0).unsqueeze(-1)


def right_foot_load(env) -> torch.Tensor:
  """Right foot upward ground force / robot weight, clamped [0, 2], shape (B, 1)."""
  m = compute_metrics(env)
  w = torch.clamp(robot_weight(env), min=1.0)
  return torch.clamp(m["right_foot_force"] / w, 0.0, 2.0).unsqueeze(-1)


def time_since_seated(env, cap: float = 30.0, scale: float = 15.0) -> torch.Tensor:
  """Accumulated seat-contact time this episode: min(t, cap)/scale, shape (B, 1)."""
  compute_metrics(env)  # ensures the phase machine advanced (fills state clocks)
  st = get_state(env)
  return (torch.clamp(st.seat_contact_time, 0.0, float(cap)) / max(float(scale), 1e-6)).unsqueeze(-1)


def go_signal(env) -> torch.Tensor:
  """rise13 release signal, shape (B, 1): +1 after go, -1 before.

  Emitted as +-1 so the empirical normalization for this new column is
  mean 0 / var 1 by construction (实验结论 2026-12-23: fixed
  normalization). Appended as the LAST obs column for actor and critic.
  """
  st = get_state(env)
  return (st.go.float() * 2.0 - 1.0).unsqueeze(-1)
