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
# Table end (u=1) = consistent seated pose: pz=0.3125, hip=-1.2285,
# knee=1.2271, ankle=-0.0873 (butt rests on the seat, feet flat, CoM -0.129).
# ---------------------------------------------------------------------------
IK_DOWN_PATH = [
  (0.0000, 0.2200, 0.4200, -0.0610, 0.1620, -0.1040),
  (0.0250, 0.2197, 0.4196, -0.0617, 0.1620, -0.1033),
  (0.0500, 0.2190, 0.4184, -0.1260, 0.2892, -0.1704),
  (0.0750, 0.2177, 0.4166, -0.1845, 0.4018, -0.2281),
  (0.1000, 0.2161, 0.4141, -0.2356, 0.4972, -0.2754),
  (0.1250, 0.2141, 0.4111, -0.2841, 0.5851, -0.3178),
  (0.1500, 0.2118, 0.4076, -0.3308, 0.6676, -0.3566),
  (0.1750, 0.2092, 0.4037, -0.3760, 0.7456, -0.3922),
  (0.2000, 0.2065, 0.3996, -0.4199, 0.8193, -0.4250),
  (0.2250, 0.2036, 0.3952, -0.4622, 0.8889, -0.4551),
  (0.2500, 0.2006, 0.3906, -0.5029, 0.9544, -0.4825),
  (0.2750, 0.1975, 0.3860, -0.5419, 1.0156, -0.5075),
  (0.3000, 0.1944, 0.3814, -0.5789, 1.0726, -0.5300),
  (0.3250, 0.1914, 0.3768, -0.6139, 1.1251, -0.5502),
  (0.3500, 0.1885, 0.3724, -0.6464, 1.1732, -0.5680),
  (0.3750, 0.1858, 0.3683, -0.6764, 1.2165, -0.5836),
  (0.4000, 0.1832, 0.3644, -0.7035, 1.2550, -0.5970),
  (0.4250, 0.1809, 0.3609, -0.7274, 1.2884, -0.6083),
  (0.4500, 0.1789, 0.3579, -0.7479, 1.3166, -0.6175),
  (0.4750, 0.1773, 0.3554, -0.7645, 1.3391, -0.6248),
  (0.5000, 0.1760, 0.3536, -0.7769, 1.3558, -0.6300),
  (0.5250, 0.1753, 0.3524, -0.7846, 1.3661, -0.6332),
  (0.5500, 0.1750, 0.3520, -0.7873, 1.3697, -0.6343),
  (0.5750, 0.1737, 0.3516, -0.7927, 1.3715, -0.6312),
  (0.6000, 0.1700, 0.3506, -0.8078, 1.3765, -0.6223),
  (0.6250, 0.1643, 0.3491, -0.8311, 1.3834, -0.6077),
  (0.6500, 0.1567, 0.3470, -0.8610, 1.3908, -0.5875),
  (0.6750, 0.1477, 0.3445, -0.8959, 1.3971, -0.5618),
  (0.7000, 0.1374, 0.3418, -0.9341, 1.4011, -0.5307),
  (0.7250, 0.1263, 0.3387, -0.9740, 1.4016, -0.4947),
  (0.7500, 0.1145, 0.3355, -1.0140, 1.3977, -0.4541),
  (0.7750, 0.1025, 0.3322, -1.0529, 1.3891, -0.4099),
  (0.8000, 0.0905, 0.3290, -1.0893, 1.3755, -0.3631),
  (0.8250, 0.0787, 0.3258, -1.1223, 1.3575, -0.3148),
  (0.8500, 0.0676, 0.3227, -1.1512, 1.3359, -0.2668),
  (0.8750, 0.0573, 0.3200, -1.1755, 1.3119, -0.2206),
  (0.9000, 0.0483, 0.3175, -1.1951, 1.2873, -0.1781),
  (0.9250, 0.0407, 0.3154, -1.2099, 1.2642, -0.1414),
  (0.9500, 0.0350, 0.3139, -1.2203, 1.2449, -0.1126),
  (0.9750, 0.0313, 0.3129, -1.2265, 1.2318, -0.0939),
  (1.0000, 0.0300, 0.3125, -1.2285, 1.2271, -0.0873),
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
