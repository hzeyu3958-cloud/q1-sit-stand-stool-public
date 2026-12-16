"""Smooth squat / sit-down / stand-up reference path helpers.

The reference is defined in the stool (seat) frame:
  * pelvis local target moves from the standing pelvis point (measured at reset)
    to the seated point (``ReferenceCfg``: 6 cm in front of the seat centre,
    0.33 m above the floor, found by an IK scan with no forbidden contacts and
    ~1 mm seat penetration), then back for the rise phase.
  * leg joint targets interpolate between the Q1 home keyframe and the seated
    IK pose (hip_pitch, knee, ankle_pitch for both legs), all other joints keep
    the home value; optional ``arm_forward_rad`` sets both shoulder_pitch
    (negative swings the wrists forward, away from the stool behind). Note:
    arm_forward_rad changes the seated joint targets; the pelvis path stays
    governed by ReferenceCfg.seated_local_x / seated_pelvis_z, so keep those
    consistent with the IK pose used.

All curves use a smoothstep in time so the reference has zero velocity at the
standing / seated ends. The reference is time-driven (not state-driven) so a
policy that keeps standing still gradually loses the tracking reward.
"""

from __future__ import annotations

import torch

# Default seated IK pose relative to the robot root frame, in radians (from
# the IK scan of D:\WSL\scan_seated_pose.py: root x=-0.16, z=0.33, feet flat,
# 2 allowed seat contacts with ~1 mm penetration, no forbidden contact).
SEATED_HIP_PITCH = -1.1432     # -65.5 deg
SEATED_KNEE = 1.3439           # 77.0 deg
SEATED_ANKLE_PITCH = -0.2007   # -11.5 deg


def smoothstep(u: torch.Tensor) -> torch.Tensor:
  u = torch.clamp(u, 0.0, 1.0)
  return u * u * (3.0 - 2.0 * u)


def seated_joint_targets(robot, ref=None) -> torch.Tensor:
  """Default (home) joint positions with the seated pose applied.

  Returns [num_envs, num_joints] in the robot's joint order. Values are read
  from ``ReferenceCfg`` (``seated_hip_pitch``, ``seated_knee``,
  ``seated_ankle_pitch``, ``arm_forward_rad``) when provided, else defaults.
  """
  q = robot.data.default_joint_pos.clone()
  names = list(robot.joint_names)
  hp = float(getattr(ref, "seated_hip_pitch", SEATED_HIP_PITCH))
  kn = float(getattr(ref, "seated_knee", SEATED_KNEE))
  ap = float(getattr(ref, "seated_ankle_pitch", SEATED_ANKLE_PITCH))
  arm = float(getattr(ref, "arm_forward_rad", 0.0))
  overrides: dict[str, float] = {}
  for side in ("left", "right"):
    overrides[f"{side}_hip_pitch_joint"] = hp
    overrides[f"{side}_knee_joint"] = kn
    overrides[f"{side}_ankle_pitch_joint"] = ap
    if arm != 0.0:
      overrides[f"{side}_shoulder_pitch_joint"] = arm
    # Optional seated targets for the LATERAL joints. They are otherwise frozen
    # at the standing values, which leaves a permanent PD preload during the
    # hold (measured 1-5 deg) that slowly drags the feet sideways.
    for joint, attr in (
      ("hip_roll_joint", "seated_hip_roll"),
      ("hip_yaw_joint", "seated_hip_yaw"),
      ("ankle_roll_joint", "seated_ankle_roll"),
    ):
      v = getattr(ref, f"{attr}_{side}", None)
      if v is not None:
        overrides[f"{side}_{joint}"] = float(v)
  for joint_name, value in overrides.items():
    if joint_name in names:
      q[:, names.index(joint_name)] = value
  return q
