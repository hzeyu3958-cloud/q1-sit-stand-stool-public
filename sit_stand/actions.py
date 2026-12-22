"""Action term for the Q1 sit-stand task.

``ReferenceJointPositionAction``: q_target = q_ref(phase, time) + scale * action

Unlike plain ``JointPositionAction`` (offset fixed at the default pose), the
offset here follows the time-driven squat/rise reference pose computed by the
state machine. The policy therefore only learns small residual corrections
around a feasible reference instead of having to produce huge raw actions
(e.g. knee 0.22 -> 1.34 rad needs a raw action of ~4.5 with scale 0.25).

Elbow target cap (300-iteration run): the default elbow angle is very close to
its soft upper limit (only ~0.13 rad margin). The policy therefore tripped the
soft-limit termination within ~1.3 s even for tiny residual actions. Only the
final elbow targets are smoothly compressed below the actual soft upper limit
(physical/soft limits and termination stay untouched):

  U = soft_upper - margin       (margin = 0.03 rad)
  K = U - k                     (k = 0.05 rad)
  target_safe = target                    if target <= K
              = K + k*tanh((target-K)/k)  if target > K

Left/right elbows are located by joint name from the actual soft limits of the
loaded robot model; all other joints keep their exact targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg

from sit_stand.mdp.state import get_state


def find_elbow_action_indices(target_names) -> tuple[int, int]:
  """Return (left, right) indices in the action target order by joint name."""
  names = [str(n).split("/")[-1] for n in target_names]
  left = [i for i, n in enumerate(names) if n == "left_elbow_joint"]
  right = [i for i, n in enumerate(names) if n == "right_elbow_joint"]
  if len(left) != 1 or len(right) != 1:
    raise ValueError(
      "Expected exactly one left_elbow_joint and right_elbow_joint in "
      f"action targets, got left={left}, right={right} from {names}"
    )
  return left[0], right[0]


def cap_elbow_targets(
  raw_target: torch.Tensor,
  soft_upper: torch.Tensor,
  soft_upper_margin: float = 0.03,
  k_below_u: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Smoothly cap elbow targets below the soft upper limit.

  Args:
    raw_target: [B, 2] uncapped elbow targets (left, right), radians.
    soft_upper: [B, 2] actual soft upper limits from the robot model.
    soft_upper_margin: distance kept below the soft upper limit U = soft - margin.
    k_below_u: width of the smooth tanh region K = U - k_below_u (> 0).

  Returns:
    (safe_target, limited) with the same shapes; ``limited`` is True where
    the raw target was above K and therefore compressed.
  """
  if k_below_u <= 0.0:
    raise ValueError(f"k_below_u must be > 0, got {k_below_u}")
  k = float(k_below_u)
  u = soft_upper - float(soft_upper_margin)
  threshold = u - k
  over = raw_target > threshold
  compressed = threshold + k * torch.tanh((raw_target - threshold) / k)
  safe = torch.where(over, compressed, raw_target)
  return safe, over


def apply_elbow_cap(
  target: torch.Tensor,
  elbow_act_indices: torch.Tensor | tuple[int, int] | list[int],
  soft_upper: torch.Tensor,
  soft_upper_margin: float = 0.03,
  k_below_u: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Return (capped_target, limited_mask, raw_elbow_target) for full targets.

  Only columns ``elbow_act_indices`` change; every other joint target is
  returned bit-for-bit identical (shoulder, legs, waist, etc.).
  """
  idx = torch.as_tensor(elbow_act_indices, dtype=torch.long, device=target.device)
  raw = target[:, idx]
  safe, limited = cap_elbow_targets(
    raw, soft_upper, soft_upper_margin=soft_upper_margin, k_below_u=k_below_u
  )
  out = target.clone()
  out[:, idx] = safe
  return out, limited, raw


def find_ankle_action_indices(target_names) -> tuple[int, int]:
  """Return (left, right) ankle-pitch indices in the action target order."""
  names = [str(n).split("/")[-1] for n in target_names]
  left = [i for i, n in enumerate(names) if n == "left_ankle_pitch_joint"]
  right = [i for i, n in enumerate(names) if n == "right_ankle_pitch_joint"]
  if len(left) != 1 or len(right) != 1:
    raise ValueError(
      "Expected exactly one left_ankle_pitch_joint and right_ankle_pitch_joint "
      f"in action targets, got left={left}, right={right} from {names}"
    )
  return left[0], right[0]




def cap_ankle_targets(
  raw_target: torch.Tensor,
  soft_lower: torch.Tensor,
  soft_upper: torch.Tensor,
  soft_margin: float = 0.03,
  k_inside: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Smoothly compress ankle targets inside the soft range on both sides.

  L = soft_lower + margin, U = soft_upper - margin
  K_low = L + k, K_high = U - k
  raw < K_low  -> K_low  + k*tanh((raw-K_low)/k)   (in (L, K_low])
  raw > K_high -> K_high + k*tanh((raw-K_high)/k)  (in [K_high, U))
  otherwise unchanged. Returns (safe, limited).
  """
  if k_inside <= 0.0:
    raise ValueError(f"k_inside must be > 0, got {k_inside}")
  k = float(k_inside)
  low_k = soft_lower + float(soft_margin) + k
  high_k = soft_upper - float(soft_margin) - k
  too_low = raw_target < low_k
  too_high = raw_target > high_k
  safe_low = low_k + k * torch.tanh((raw_target - low_k) / k)
  safe_high = high_k + k * torch.tanh((raw_target - high_k) / k)
  safe = torch.where(too_low, safe_low, torch.where(too_high, safe_high, raw_target))
  return safe, too_low | too_high


@dataclass(kw_only=True)
class ReferenceJointPositionActionCfg(BaseActionCfg):
  """Joint position target relative to the time-driven reference pose."""

  elbow_cap_enabled: bool = True
  elbow_soft_upper_margin: float = 0.03
  elbow_cap_k_below_u: float = 0.05
  ankle_cap_enabled: bool = False
  ankle_soft_margin: float = 0.03
  ankle_cap_k: float = 0.05
  target_cap_enabled: bool = True
  target_cap_margin: float = 0.012
  """Hard clamp of ALL targets to soft limits minus this margin (final
  safety net after the elbow/ankle smooth caps). Prevents command-driven
  soft-limit terminations; joint_soft_margin reward still pulls the
  policy away from riding the clamp band edges."""

  def build(self, env):
    return ReferenceJointPositionAction(self, env)


class ReferenceJointPositionAction(BaseAction):
  """target = reference_joint_pos + action * scale (no fixed default offset)."""

  def __init__(self, cfg: ReferenceJointPositionActionCfg, env):
    super().__init__(cfg=cfg, env=env)
    left_i, right_i = find_elbow_action_indices(self._target_names)
    self._elbow_act_idx = torch.tensor(
      [left_i, right_i], dtype=torch.long, device=self.device
    )
    # Entity joint indices for reading the actual soft limits each step.
    self._elbow_joint_idx = self._target_ids[self._elbow_act_idx]
    b = self.num_envs
    self.elbow_raw_target_last = torch.zeros(b, 2, device=self.device)
    self.elbow_safe_target_last = torch.zeros(b, 2, device=self.device)
    self.elbow_target_limited_last = torch.zeros(
      b, 2, dtype=torch.bool, device=self.device
    )
    la_i, ra_i = find_ankle_action_indices(self._target_names)
    self._ankle_act_idx = torch.tensor(
      [la_i, ra_i], dtype=torch.long, device=self.device
    )
    self._ankle_joint_idx = self._target_ids[self._ankle_act_idx]
    self.ankle_raw_target_last = torch.zeros(b, 2, device=self.device)
    self.ankle_safe_target_last = torch.zeros(b, 2, device=self.device)
    self.ankle_target_limited_last = torch.zeros(
      b, 2, dtype=torch.bool, device=self.device
    )

  def apply_actions(self) -> None:
    st = get_state(self._env)
    ref = st.ref_joint_pos[:, self._target_ids]
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    raw_target = ref + self._processed_actions - encoder_bias

    raw_elbow = raw_target[:, self._elbow_act_idx]
    if getattr(self.cfg, "elbow_cap_enabled", False):
      soft_upper = self._entity.data.soft_joint_pos_limits[
        :, self._elbow_joint_idx, 1
      ]
      target, limited, raw_elbow = apply_elbow_cap(
        raw_target,
        self._elbow_act_idx,
        soft_upper,
        soft_upper_margin=float(self.cfg.elbow_soft_upper_margin),
        k_below_u=float(self.cfg.elbow_cap_k_below_u),
      )
      safe_elbow = target[:, self._elbow_act_idx]
    else:
      safe_elbow = raw_elbow
      limited = torch.zeros_like(raw_elbow, dtype=torch.bool)
      target = raw_target

    # Optional ankle-pitch target cap (both sides), default OFF.
    raw_ankle = target[:, self._ankle_act_idx]
    if getattr(self.cfg, "ankle_cap_enabled", False):
      soft_lo = self._entity.data.soft_joint_pos_limits[
        :, self._ankle_joint_idx, 0
      ]
      soft_hi = self._entity.data.soft_joint_pos_limits[
        :, self._ankle_joint_idx, 1
      ]
      safe_ankle, ankle_limited = cap_ankle_targets(
        raw_ankle,
        soft_lo,
        soft_hi,
        soft_margin=float(self.cfg.ankle_soft_margin),
        k_inside=float(self.cfg.ankle_cap_k),
      )
      target = target.clone()
      target[:, self._ankle_act_idx] = safe_ankle
    else:
      safe_ankle = raw_ankle
      ankle_limited = torch.zeros_like(raw_ankle, dtype=torch.bool)

    # Generic target clamp (2026-12-22): the adapted standing policy held a
    # systematic post-stand bias (right_ankle_roll +0.52 rad, then
    # left_ankle_pitch past -0.724 once roll was clamped) that rode joints
    # out of their soft limits ~1 s after success. Clamping ALL targets to
    # the soft limits minus a margin removes every command-driven path to the
    # joint_soft_limit termination; PD lag keeps actual joints inside bounds.
    if getattr(self.cfg, "target_cap_enabled", True):
      t_lo = self._entity.data.soft_joint_pos_limits[:, self._target_ids, 0]
      t_hi = self._entity.data.soft_joint_pos_limits[:, self._target_ids, 1]
      m_t = float(getattr(self.cfg, "target_cap_margin", 0.012))
      target = torch.clamp(target, t_lo + m_t, t_hi - m_t)

    # Diagnostics for evaluate/diagnose (last processed control step).
    self.elbow_raw_target_last = raw_elbow.detach()
    self.elbow_safe_target_last = safe_elbow.detach()
    self.elbow_target_limited_last = limited.detach()
    self.ankle_raw_target_last = raw_ankle.detach()
    self.ankle_safe_target_last = safe_ankle.detach()
    self.ankle_target_limited_last = ankle_limited.detach()
    self.joint_target_last = target.detach()
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
