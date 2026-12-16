"""Q1 robot configuration with modifiable bear-part inertia parameters.

Re-uses ``src/assets/robots/q1_v3/q1_v3_constants.py`` from qyro_rl_mjlab:
robot config, actuator delays, action scale and default standing pose.

The modification values below are PLACEHOLDERS (not measured). They are
additive modifications expressed in the body-local frame and are intended to
be replaced by real weighing / COM / inertia measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mjlab.entity import EntityCfg

from src.assets.robots.q1_v3 import q1_v3_constants as q1v3


@dataclass
class BodyModCfg:
  """Additive modification for one rigid body (in the body-local frame)."""

  add_mass: float = 0.0
  """Added point mass (kg)."""
  com_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
  """Position of the added mass in the body-local frame (m)."""
  add_inertia: tuple[float, float, float] = (0.0, 0.0, 0.0)
  """Additional diagonal inertia about the added mass COM (kg m^2)."""


@dataclass
class ModParamsCfg:
  """Placeholder modification parameters for bear head / forearms / paws.

  ``calibrated=False`` means the numbers are placeholders and MUST NOT be
  treated as real measurements. Update this dataclass (or the YAML mirror in
  configs/body_mod_params.yaml) after weighing the physical parts.
  """

  calibrated: bool = False
  note: str = (
    "PLACEHOLDER values, NOT measured. Replace after weighing the real "
    "parts (mass / COM / inertia)."
  )
  head: BodyModCfg = field(
    default_factory=lambda: BodyModCfg(
      add_mass=0.20, com_offset=(0.0, 0.0, 0.03), add_inertia=(5e-4, 5e-4, 5e-4)
    )
  )
  left_forearm: BodyModCfg = field(
    default_factory=lambda: BodyModCfg(
      add_mass=0.10, com_offset=(0.0, 0.0, 0.02), add_inertia=(2e-4, 2e-4, 2e-4)
    )
  )
  right_forearm: BodyModCfg = field(
    default_factory=lambda: BodyModCfg(
      add_mass=0.10, com_offset=(0.0, 0.0, 0.02), add_inertia=(2e-4, 2e-4, 2e-4)
    )
  )
  left_paw: BodyModCfg = field(
    default_factory=lambda: BodyModCfg(
      add_mass=0.05, com_offset=(0.0, 0.0, 0.01), add_inertia=(5e-5, 5e-5, 5e-5)
    )
  )
  right_paw: BodyModCfg = field(
    default_factory=lambda: BodyModCfg(
      add_mass=0.05, com_offset=(0.0, 0.0, 0.01), add_inertia=(5e-5, 5e-5, 5e-5)
    )
  )

  def items(self) -> list[tuple[str, BodyModCfg]]:
    """Map config entries to Q1 body names (matched by name, not index)."""
    return [
      ("head_link", self.head),
      ("left_elbow_link", self.left_forearm),
      ("right_elbow_link", self.right_forearm),
      ("left_wrist_yaw_link", self.left_paw),
      ("right_wrist_yaw_link", self.right_paw),
    ]


def _parallel_axis_diag(d: np.ndarray, m: float) -> np.ndarray:
  """Diagonal of m * (|d|^2 I - d d^T)."""
  dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
  return np.array(
    [m * (dy * dy + dz * dz), m * (dx * dx + dz * dz), m * (dx * dx + dy * dy)],
    dtype=np.float64,
  )


def apply_body_mods(spec, mods: ModParamsCfg) -> None:
  """Apply additive mass / COM / inertia modifications to a Q1 MjSpec.

  Uses the parallel-axis theorem to combine the existing body inertia with
  the added point mass. ``iquat`` is left unchanged and ``inertia`` is the
  diagonal inertia in that frame (placeholder-level approximation).
  """
  for body_name, mod in mods.items():
    if (
      mod.add_mass == 0.0
      and tuple(mod.com_offset) == (0.0, 0.0, 0.0)
      and tuple(mod.add_inertia) == (0.0, 0.0, 0.0)
    ):
      continue
    body = spec.body(body_name)
    m0 = float(body.mass)
    p0 = np.array(body.ipos, dtype=np.float64)
    i0 = np.array(body.inertia, dtype=np.float64)
    dm = float(mod.add_mass)
    pc = np.array(mod.com_offset, dtype=np.float64)
    if dm > 0.0:
      total = m0 + dm
      com = (m0 * p0 + dm * pc) / total
      inertia = (
        i0
        + _parallel_axis_diag(p0 - com, m0)
        + _parallel_axis_diag(pc - com, dm)
        + np.array(mod.add_inertia, dtype=np.float64)
      )
      body.mass = total
      body.ipos = com.tolist()
      body.inertia = inertia.tolist()
    else:
      # Inertia-only modification about current COM.
      body.inertia = (i0 + np.array(mod.add_inertia, dtype=np.float64)).tolist()


def get_q1_robot_cfg_mod(mods: ModParamsCfg) -> EntityCfg:
  """Fresh Q1 robot EntityCfg with modified bear-part inertial parameters."""

  def _spec_fn():
    spec = q1v3.get_spec()
    apply_body_mods(spec, mods)
    return spec

  return EntityCfg(
    init_state=q1v3.HOME_KEYFRAME,
    collisions=(q1v3.FULL_COLLISION,),
    spec_fn=_spec_fn,
    articulation=q1v3.Q1_ARTICULATION,
  )


def q1_action_scale() -> dict[str, float]:
  """Action scale dict from q1_v3_constants (regex keys, 0.25)."""
  return dict(q1v3.Q1_ACTION_SCALE)
