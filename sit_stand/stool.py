"""Stool model configuration and MJCF construction for Q1-SitStand-Stool-v0.

The dimensions below are PLACEHOLDERS (待实物实测校准). They follow the
working geometry of ``D:\\Q1Sim\\sit_demo\\sit_demo.py`` (seat_top=0.24 m,
stool behind the robot at small -x distance) instead of the stale example
values in ``D:\\Q1Sim\\config\\scene.json`` (0.42 m seat / +0.85 m in front),
which put the seat top higher than Q1's standing pelvis (0.42 m) and were
never reachable without walking to the stool first.

``pos_x=-0.22`` is the closest placement behind the standing robot that
keeps the seat box / legs out of the knees, shins and pelvis at reset
(checked against the Q1 collision meshes), and puts the seat center roughly
under the pelvis when seated (pelvis shifts back about 0.22 m on the seat).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco

from mjlab.entity import EntityCfg


@dataclass
class StoolCfg:
  """Stool geometry and placement parameters (meters / radians).

  All values are placeholders pending real-world measurement (待实物校准).
  """

  seat_height: float = 0.21
  """Seat top height above the floor (m); sits ~0.18 m below the 0.42 m
  standing pelvis so the robot can actually lower itself onto it."""
  seat_width: float = 0.42
  """Seat width, y direction (m)."""
  seat_depth: float = 0.30
  """Seat depth, x direction (m). Lowered from 0.34 m on 2026-12-21 evening:
  with 0.34 m the knee-stool clearance along the IK sit/rise path was only
  1.6-2.0 cm (any 2 cm tracking error hits the seat, ``forbidden_leg_contact``);
  0.30 m moves the front edge back 2 cm and raises the clearance to 3.6-4.1 cm
  while the seated pelvis still sits 12 cm behind the front edge."""
  seat_thickness: float = 0.04
  """Seat slab thickness (m)."""
  leg_size: float = 0.04
  """Square cross-section of each leg (m)."""
  leg_inset: float = 0.02
  """Inset of leg outer face from seat edge (m)."""
  pos_x: float = -0.22
  """Stool center x relative to robot initial origin (m). Negative = behind
  the standing robot, so it can sit back onto the stool in place."""
  pos_y: float = 0.0
  """Stool center y relative to robot initial origin (m)."""
  yaw: float = 0.0
  """Stool yaw about z (rad)."""
  friction: float = 0.6
  """Sliding friction coefficient of the stool geoms (placeholder)."""


def make_stool_spec(cfg: StoolCfg) -> mujoco.MjSpec:
  """Build a fixed-base stool MJCF spec (mocap-wrapped later by mjlab)."""
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="stool", pos=[0.0, 0.0, 0.0])

  hx = cfg.seat_depth / 2.0
  hy = cfg.seat_width / 2.0
  hz = cfg.seat_thickness / 2.0
  seat_center_z = cfg.seat_height - hz

  seat = body.add_geom(
    name="seat_geom",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[hx, hy, hz],
    pos=[0.0, 0.0, seat_center_z],
  )
  seat.friction = [cfg.friction, 0.005, 0.0001]
  seat.rgba = [0.55, 0.36, 0.20, 1.0]

  leg_h = cfg.seat_height - cfg.seat_thickness
  if leg_h > 0.0 and cfg.leg_size > 0.0:
    lx = hx - cfg.leg_inset - cfg.leg_size / 2.0
    ly = hy - cfg.leg_inset - cfg.leg_size / 2.0
    leg_hz = leg_h / 2.0
    idx = 0
    for sx in (-1.0, 1.0):
      for sy in (-1.0, 1.0):
        idx += 1
        leg = body.add_geom(
          name=f"leg{idx}_geom",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=[cfg.leg_size / 2.0, cfg.leg_size / 2.0, leg_hz],
          pos=[sx * lx, sy * ly, leg_hz],
        )
        leg.friction = [cfg.friction, 0.005, 0.0001]
        leg.rgba = [0.36, 0.24, 0.14, 1.0]
  return spec


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
  """Quaternion (w, x, y, z) for a yaw rotation about z."""
  return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def get_stool_entity_cfg(cfg: StoolCfg) -> EntityCfg:
  """EntityCfg for the stool. It has no joints, so mjlab wraps it as a mocap body."""

  def _spec_fn() -> mujoco.MjSpec:
    return make_stool_spec(cfg)

  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(cfg.pos_x, cfg.pos_y, 0.0),
      rot=yaw_quat(cfg.yaw),
    ),
    spec_fn=_spec_fn,
  )
