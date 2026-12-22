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


# ---------------------------------------------------------------------------
# 3-phase sit-to-stand IK rise reference (2026-12-22, seat 0.21 m, depth 0.30 m).
# Row format: (u, px, pz, hip_pitch, knee, ankle_pitch, shoulder_pitch, pitch).
# 2026-12-22: pelvis/pitch columns start from the measured model_399 seated pose
# (x=0.086, z=0.2517, pitch=0.288); joint command columns are unchanged from the
# kinematically consistent IK table so t=0 input distribution is preserved.
# forward-lean phase 0..0.36 (0.8 s, torso lean 0 -> 0.55 rad, CoM crosses the
# heels at u~0.27 and is >=3 cm past the heel at u~0.43), lift-off 0.36..0.55,
# extension 0.55..1.0; feet stay flat & planted at their standing x; total 2.2 s.
# u=1 lands on the home standing keyframe.
# ---------------------------------------------------------------------------
IK_RISE_PATH = [
  (0.0000, 0.0859, 0.2517, -1.6150, 1.7470, -0.2514, -0.3000, 0.2880),
  (0.0227, 0.0870, 0.2526, -1.6442, 1.7496, -0.2591, -0.3443, 0.2964),
  (0.0455, 0.0881, 0.2536, -1.6739, 1.7523, -0.2669, -0.3901, 0.3061),
  (0.0682, 0.0894, 0.2546, -1.7041, 1.7552, -0.2749, -0.4373, 0.3169),
  (0.0909, 0.0907, 0.2556, -1.7349, 1.7581, -0.2830, -0.4859, 0.3287),
  (0.1136, 0.0921, 0.2567, -1.7662, 1.7611, -0.2911, -0.5358, 0.3413),
  (0.1364, 0.0937, 0.2578, -1.7983, 1.7643, -0.2995, -0.5880, 0.3553),
  (0.1591, 0.0954, 0.2590, -1.8318, 1.7676, -0.3085, -0.6441, 0.3715),
  (0.1818, 0.0973, 0.2603, -1.8659, 1.7710, -0.3175, -0.7019, 0.3892),
  (0.2045, 0.0992, 0.2614, -1.8998, 1.7744, -0.3261, -0.7588, 0.4075),
  (0.2273, 0.1011, 0.2624, -1.9325, 1.7780, -0.3337, -0.8124, 0.4255),
  (0.2500, 0.1027, 0.2632, -1.9643, 1.7817, -0.3401, -0.8618, 0.4426),
  (0.2727, 0.1040, 0.2635, -2.0007, 1.7864, -0.3448, -0.9163, 0.4618),
  (0.2955, 0.1053, 0.2637, -2.0381, 1.7914, -0.3487, -0.9710, 0.4816),
  (0.3182, 0.1066, 0.2639, -2.0708, 1.7959, -0.3526, -1.0183, 0.4996),
  (0.3409, 0.1081, 0.2645, -2.0933, 1.7990, -0.3576, -1.0504, 0.5133),
  (0.3636, 0.1099, 0.2657, -2.0999, 1.8000, -0.3648, -1.0600, 0.5207),
  (0.3864, 0.1123, 0.2676, -2.0960, 1.7994, -0.3754, -1.0587, 0.5250),
  (0.4091, 0.1151, 0.2700, -2.0872, 1.7980, -0.3879, -1.0559, 0.5282),
  (0.4318, 0.1179, 0.2724, -2.0750, 1.7959, -0.4002, -1.0517, 0.5299),
  (0.4545, 0.1205, 0.2751, -2.0559, 1.7908, -0.4113, -1.0430, 0.5287),
  (0.4773, 0.1239, 0.2799, -2.0164, 1.7753, -0.4236, -1.0195, 0.5219),
  (0.5000, 0.1282, 0.2862, -1.9616, 1.7520, -0.4370, -0.9853, 0.5110),
  (0.5227, 0.1329, 0.2933, -1.8981, 1.7243, -0.4509, -0.9461, 0.4975),
  (0.5455, 0.1374, 0.3002, -1.8327, 1.6956, -0.4650, -0.9072, 0.4829),
  (0.5682, 0.1419, 0.3069, -1.7664, 1.6670, -0.4795, -0.8707, 0.4666),
  (0.5909, 0.1467, 0.3139, -1.6917, 1.6354, -0.4951, -0.8316, 0.4453),
  (0.6136, 0.1519, 0.3212, -1.6101, 1.6000, -0.5105, -0.7903, 0.4204),
  (0.6364, 0.1575, 0.3285, -1.5234, 1.5602, -0.5244, -0.7471, 0.3931),
  (0.6591, 0.1631, 0.3361, -1.4337, 1.5157, -0.5358, -0.7023, 0.3651),
  (0.6818, 0.1689, 0.3437, -1.3427, 1.4658, -0.5434, -0.6563, 0.3379),
  (0.7045, 0.1744, 0.3518, -1.2476, 1.4050, -0.5434, -0.6078, 0.3096),
  (0.7273, 0.1797, 0.3605, -1.1468, 1.3316, -0.5349, -0.5565, 0.2792),
  (0.7500, 0.1850, 0.3693, -1.0424, 1.2484, -0.5193, -0.5033, 0.2480),
  (0.7727, 0.1902, 0.3779, -0.9365, 1.1581, -0.4983, -0.4495, 0.2173),
  (0.7955, 0.1953, 0.3859, -0.8310, 1.0636, -0.4733, -0.3961, 0.1881),
  (0.8182, 0.2004, 0.3931, -0.7281, 0.9677, -0.4459, -0.3441, 0.1619),
  (0.8409, 0.2054, 0.3997, -0.6240, 0.8646, -0.4131, -0.2922, 0.1389),
  (0.8636, 0.2101, 0.4060, -0.5160, 0.7492, -0.3714, -0.2390, 0.1177),
  (0.8864, 0.2142, 0.4111, -0.4107, 0.6297, -0.3246, -0.1871, 0.0976),
  (0.9091, 0.2172, 0.4147, -0.3146, 0.5147, -0.2764, -0.1389, 0.0781),
  (0.9318, 0.2189, 0.4171, -0.2343, 0.4124, -0.2306, -0.0969, 0.0584),
  (0.9545, 0.2198, 0.4183, -0.1670, 0.3219, -0.1877, -0.0605, 0.0386),
  (0.9773, 0.2202, 0.4190, -0.1088, 0.2384, -0.1459, -0.0281, 0.0191),
  (1.0000, 0.2200, 0.4200, -0.0610, 0.1620, -0.1040, 0.0000, -0.0000),
]
_IK_RISE_U = torch.tensor([row[0] for row in IK_RISE_PATH], dtype=torch.float32)
_IK_RISE_VALS = torch.tensor([row[1:] for row in IK_RISE_PATH], dtype=torch.float32)


def ik_rise_path_interp(u: torch.Tensor, device=None):
  """Interpolate the 3-phase rise table at time fraction u.

  Returns (px, pz, hip, knee, ankle, arm, pitch), each [B], in the stool frame.
  """
  u = torch.clamp(u.float(), 0.0, 1.0)
  if device is not None:
    u = u.to(device)
  ut = _IK_RISE_U.to(u.device)
  vals = _IK_RISE_VALS.to(u.device)
  n = ut.numel()
  x = u * (n - 1)
  i0 = torch.clamp(torch.floor(x).long(), 0, n - 2)
  frac = (x - i0.float()).unsqueeze(-1)
  v = vals[i0] * (1.0 - frac) + vals[i0 + 1] * frac
  return v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4], v[:, 5], v[:, 6]
