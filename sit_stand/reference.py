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
SEATED_HIP_PITCH = -1.6150     # -92.5 deg (seat 0.21 m)
SEATED_KNEE = 1.7470           # 100.1 deg (seat 0.21 m)
SEATED_ANKLE_PITCH = -0.2520   # -14.4 deg (seat 0.21 m)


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


# ---------------------------------------------------------------------------
# Planted-feet IK descent path (2026-12-21 audit).
#
# The single smoothstep home->seated interpolation moved the pelvis back while
# the legs unfolded linearly, which (a) pushed the feet up to 2.6 cm into the
# floor mid-descent, (b) left the CoM behind the heels ~0.4 s before the seat
# made contact (the policy compensated by hunching forward) and (c) passed the
# shin 2-5 cm from the seat front edge.  This table was solved with FK/IK on
# the Q1 collision model: at every sample the hip/knee/ankle pitch keep both
# feet flat and planted at their standing x-position, the pelvis squats above
# the feet (phase 1, u<=0.55), then slides back onto the seat (phase 2) with
# the butt touching the seat at u~0.83, 0.15 s after the CoM crosses the heel
# line.  Rows: (u, pelvis_local_x, pelvis_local_z, hip_pitch, knee, ankle).
# Table end (u=1) = consistent seated pose for seat_height=0.21 m:/n# pz=0.2387, hip=-1.615, knee=1.747, ankle=-0.252 (butt rests on the seat,
# feet flat at their standing x, CoM -0.127; knee-stool gap >= 1.9 cm all along).
# ---------------------------------------------------------------------------
IK_DOWN_PATH = [
  (0.0000, 0.2200, 0.4200, -0.0610, 0.1620, -0.1040),
  (0.0250, 0.2192, 0.4196, -0.0635, 0.1626, -0.1022),
  (0.0500, 0.2169, 0.4184, -0.1326, 0.2905, -0.1654),
  (0.0750, 0.2131, 0.4166, -0.1980, 0.4025, -0.2160),
  (0.1000, 0.2081, 0.4141, -0.2583, 0.4964, -0.2534),
  (0.1250, 0.2021, 0.4110, -0.3175, 0.5815, -0.2830),
  (0.1500, 0.1950, 0.4075, -0.3765, 0.6598, -0.3060),
  (0.1750, 0.1871, 0.4036, -0.4351, 0.7316, -0.3230),
  (0.2000, 0.1785, 0.3993, -0.4932, 0.7973, -0.3345),
  (0.2250, 0.1694, 0.3947, -0.5504, 0.8567, -0.3406),
  (0.2500, 0.1598, 0.3899, -0.6064, 0.9098, -0.3418),
  (0.2750, 0.1500, 0.3850, -0.6607, 0.9567, -0.3382),
  (0.3000, 0.1400, 0.3800, -0.7130, 0.9973, -0.3304),
  (0.3250, 0.1300, 0.3750, -0.7629, 1.0318, -0.3189),
  (0.3500, 0.1202, 0.3701, -0.8099, 1.0603, -0.3041),
  (0.3750, 0.1106, 0.3653, -0.8538, 1.0833, -0.2867),
  (0.4000, 0.1015, 0.3607, -0.8940, 1.1011, -0.2675),
  (0.4250, 0.0929, 0.3564, -0.9304, 1.1142, -0.2472),
  (0.4500, 0.0850, 0.3525, -0.9625, 1.1232, -0.2267),
  (0.4750, 0.0779, 0.3490, -0.9903, 1.1289, -0.2069),
  (0.5000, 0.0719, 0.3459, -1.0135, 1.1320, -0.1888),
  (0.5250, 0.0669, 0.3434, -1.0320, 1.1332, -0.1732),
  (0.5500, 0.0631, 0.3416, -1.0455, 1.1335, -0.1611),
  (0.5750, 0.0608, 0.3404, -1.0538, 1.1333, -0.1533),
  (0.6000, 0.0600, 0.3400, -1.0566, 1.1332, -0.1506),
  (0.6250, 0.0597, 0.3389, -1.0638, 1.1432, -0.1540),
  (0.6500, 0.0587, 0.3356, -1.0839, 1.1711, -0.1635),
  (0.6750, 0.0572, 0.3307, -1.1145, 1.2126, -0.1770),
  (0.7000, 0.0553, 0.3242, -1.1532, 1.2636, -0.1928),
  (0.7250, 0.0530, 0.3165, -1.1977, 1.3205, -0.2089),
  (0.7500, 0.0505, 0.3079, -1.2461, 1.3800, -0.2241),
  (0.7750, 0.0478, 0.2988, -1.2967, 1.4394, -0.2373),
  (0.8000, 0.0450, 0.2893, -1.3480, 1.4968, -0.2477),
  (0.8250, 0.0422, 0.2799, -1.3986, 1.5506, -0.2549),
  (0.8500, 0.0395, 0.2708, -1.4471, 1.5993, -0.2591),
  (0.8750, 0.0370, 0.2622, -1.4922, 1.6422, -0.2605),
  (0.9000, 0.0347, 0.2545, -1.5324, 1.6785, -0.2597),
  (0.9250, 0.0328, 0.2480, -1.5662, 1.7077, -0.2574),
  (0.9500, 0.0313, 0.2431, -1.5923, 1.7292, -0.2548),
  (0.9750, 0.0303, 0.2398, -1.6091, 1.7427, -0.2526),
  (1.0000, 0.0300, 0.2387, -1.6150, 1.7473, -0.2517),
]

_IK_DOWN_U = torch.tensor([row[0] for row in IK_DOWN_PATH], dtype=torch.float32)
_IK_DOWN_VALS = torch.tensor([row[1:] for row in IK_DOWN_PATH], dtype=torch.float32)


def ik_down_path_interp(u: torch.Tensor, device=None):
  """Linearly interpolate the planted-feet IK descent table at time fraction u.

  Returns (px, pz, hip, knee, ankle) each of shape [B] in the stool frame.
  """
  u = torch.clamp(u.float(), 0.0, 1.0)
  if device is not None:
    u = u.to(device)
  ut = _IK_DOWN_U.to(u.device)
  vals = _IK_DOWN_VALS.to(u.device)
  n = ut.numel()
  x = u * (n - 1)
  i0 = torch.clamp(torch.floor(x).long(), 0, n - 2)
  frac = (x - i0.float()).unsqueeze(-1)
  v = vals[i0] * (1.0 - frac) + vals[i0 + 1] * frac
  return v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4]
