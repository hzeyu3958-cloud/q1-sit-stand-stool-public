"""Termination terms for Q1-SitStand-Stool-v0."""

from __future__ import annotations

import torch

from sit_stand.mdp.state import PHASE_RISE, PHASE_SIT, compute_metrics, get_state


def tilt_exceeded(env, max_tilt_rad: float) -> torch.Tensor:
  """Terminate when torso or pelvis tilt from vertical exceeds threshold."""
  m = compute_metrics(env)
  return (m["torso_tilt"] > max_tilt_rad) | (m["root_tilt"] > max_tilt_rad)


def lean_back_warning(env, pitch_min: float = 0.10, rate_max: float = -0.05, enabled: bool = False) -> torch.Tensor:
  """Training-only early termination when the torso starts falling backward.

  Audit (signed torso pitch, forward lean positive): failing episodes go
  +0.14 at 18 s -> angular velocity < -0.2 at pitch ~0.12 -> topple within
  0.2 s. Terminating at pitch < ``pitch_min`` while the pitch rate is below
  ``rate_max`` gives the critic a signal before the cliff, instead of only
  at the tilt_exceeded boundary (0.45). Default ``enabled=False`` so the
  acceptance evaluation (which never sets it) is unchanged.
  """
  m = compute_metrics(env)
  if not enabled:
    return torch.zeros_like(m["torso_pitch_signed"], dtype=torch.bool)
  rate = m["torso_angvel_w_y"]
  return (m["torso_pitch_signed"] < float(pitch_min)) & (rate < float(rate_max))


def base_height_too_low(env, min_height: float) -> torch.Tensor:
  """Terminate when pelvis drops below the safety height."""
  m = compute_metrics(env)
  return m["pelvis_z"] < min_height


def forbidden_contact(env, sensor_name: str) -> torch.Tensor:
  """Terminate on non-allowed body contact with the stool (sensor result)."""
  m = compute_metrics(env)
  return m[sensor_name]


def joint_soft_limit_exceeded(env, asset_name: str = "robot") -> torch.Tensor:
  """Terminate when any joint leaves the soft joint position limits.

  Set env.soft_limit_terminate=False (CLI --env.soft_limit_terminate=False)
  to turn this off during training and rely on the dense joint_soft_margin
  penalty instead (eval does not terminate on soft limits).
  """
  robot = env.scene[asset_name]
  cfg = getattr(env, "cfg", None)
  if cfg is not None and not bool(getattr(cfg, "soft_limit_terminate", True)):
    return torch.zeros(robot.data.joint_pos.shape[0], dtype=torch.bool, device=robot.data.joint_pos.device)
  lo = robot.data.soft_joint_pos_limits[..., 0]
  hi = robot.data.soft_joint_pos_limits[..., 1]
  q = robot.data.joint_pos
  return ((q < lo) | (q > hi)).any(dim=-1)


def nonfinite_state(env, asset_name: str = "robot") -> torch.Tensor:
  """Terminate when kinematic state contains NaN / Inf."""
  d = env.scene[asset_name].data
  ok = (
    torch.isfinite(d.joint_pos).all(dim=-1)
    & torch.isfinite(d.joint_vel).all(dim=-1)
    & torch.isfinite(d.root_link_pos_w).all(dim=-1)
    & torch.isfinite(d.root_link_quat_w).all(dim=-1)
  )
  return ~ok


def seat_penetration_exceeded(env, max_penetration: float) -> torch.Tensor:
  """Terminate when seat penetration depth exceeds threshold."""
  m = compute_metrics(env)
  return m["seat_penetration"] > max_penetration


def rise_attempt_failed(env) -> torch.Tensor:
  """Stage A (rise_locked): never left the seat within 3 s, or fell back onto it."""
  cfg = getattr(env, "cfg", None)
  m = compute_metrics(env)
  if cfg is None or not bool(getattr(cfg, "rise_locked", False)):
    return torch.zeros_like(m["seat_contact"], dtype=torch.bool)
  st = get_state(env)
  dt = float(env.step_dt)
  never_left = (st.phase == PHASE_SIT) & st.sit_achieved & (st.rise_frames.float() * dt >= 3.0)
  reseated = (st.phase == PHASE_RISE) & (st.rise_seat_frames >= 3)
  return never_left | reseated
