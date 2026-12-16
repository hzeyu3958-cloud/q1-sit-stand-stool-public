#!/usr/bin/env python
"""Reproduce the independent double-fist support trial (CPU MuJoCo).

Verbatim from D:\\Desktop\\DDC\\Q1_坐凳时序复核与双拳辅助试验.md appendix:
fixed scene from make_sit_stand_env_cfg("sit"), preset seated pose, fixed joint
targets, free base, no policy. Prints longest continuous valid-support time,
hip/hand/foot loads and pelvis-seat horizontal distance for stool shifted by
0 / -5 / +5 mm.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import numpy as np
import mujoco as mj
from mjlab.scene import Scene
from sit_stand.config import make_sit_stand_env_cfg

cfg = make_sit_stand_env_cfg("sit")
cfg.scene.num_envs = 1
m = Scene(cfg.scene, device="cpu").compile()
cfg.sim.mujoco.apply(m)
d = mj.MjData(m)
assert m.nmocap == 1 and m.nq == 29 and m.opt.timestep == 0.002
sides = ("left", "right")
leg = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
arm = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
names = [s + "_" + k for s in sides for k in leg] + ["waist_roll", "waist_yaw"]
names += [s + "_" + k for s in sides for k in arm]
assert [m.joint(i).name.split("/")[-1] for i in range(1, 23)] == [n + "_joint" for n in names]

# This seated initial condition and the fixed targets are simulation-only.
q = np.array([-.125, 0, .28996, .979767471, 0, .200139207, 0,
    -1.684707218, -.406032947, -.262152921, 1.568871105, -.275622826, .085385692,
    -1.684707218, .406032947, .262152921, 1.568871105, -.275622826, -.085385692,
    0, 0, -.10704147, .2088146, .00742798, 1.49833938,
    -.10704147, -.2088146, -.00742798, 1.49833938])
target = np.array([
    -1.581382408, -.379273512, -.281016102, 1.503231196, -.325696094, .085443738,
    -1.581350766, .379302889, .280947159, 1.503232736, -.325696024, -.085327646,
    -.000052890, -.000060130, -.108704620, .209630025, .007845862, 1.491557399,
    -.108703817, -.209628272, -.007842124, 1.491556512])
servo = m.actuator_gainprm[:, 0] > 1
indices = m.jnt_qposadr[m.actuator_trnid[servo, 0]] - 7
assert sorted(indices) == list(range(22))
limits = m.jnt_range[1:]
lo, hi = (.9 * limits + .1 * limits.mean(axis=1, keepdims=True)).T
assert np.all((target >= lo) & (target <= hi))
weight = m.body_subtreemass[m.body("robot/pelvis").id] * 9.81
seat = m.geom("stool/seat_geom").id
bodies = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]


def contacts():
  f = np.zeros(6)
  valid = True
  for j, c in enumerate(d.contact):
    a, b = c.geom
    if bodies[a].startswith("robot/"):
      a, b, sign = b, a, -1
    else:
      sign = 1
    name = bodies[b]
    normal = c.frame[:3] * sign
    if a == seat and "wrist_yaw_link" in name and normal[2] > .9:
      k = 0
    elif a == seat and "_hip_" in name and normal[2] > .8:
      k = 2
    elif "terrain" in m.geom(a).name and "_foot" in m.geom(b).name:
      k = 4
    else:
      valid = False
      continue
    if c.dist < -.005:
      valid = False
    wrench = np.zeros(6)
    mj.mj_contactForce(m, d, j, wrench)
    f[k + int("right" in name)] += sign * (wrench[:3] @ c.frame.reshape(3, 3))[2]
  return f, valid


def trial(dx_mm):
  mj.mj_resetData(m, d)
  d.mocap_pos[0] = [-.22 + dx_mm * .001, 0, 0]
  d.qpos[:] = q
  d.ctrl[servo] = target[indices]
  result, loads, distances, other = [], [], [], []
  for _ in range(1500):
    mj.mj_step(m, d)
    force, valid = contacts()
    loads.append(force)
    p = d.body("robot/pelvis").xpos
    dist = np.linalg.norm(p[:2] - d.mocap_pos[0, :2])
    upright = d.body("robot/torso_link").xmat[8] > np.cos(.45)
    within = np.all((d.qpos[7:] >= lo) & (d.qpos[7:] <= hi))
    contact_ok = (valid and upright and within and min(force) > 1
                  and force[2:4].sum() >= .20 * weight)
    distances.append(dist)
    other.append(contact_ok)
    result.append(contact_ok and dist < .10)
  longest = max((sum(g) for ok, g in itertools.groupby(result) if ok), default=0)
  print(dx_mm, "longest_s", round(longest * .002, 3),
        "first_2s_frames", sum(result[:1000]),
        "dxy_mm", np.round([min(distances) * 1000, max(distances) * 1000], 3),
        "all_except_xy", sum(other),
        "hand_hip_feet_N", np.mean(loads[:1000], axis=0).reshape(3, 2).sum(1).round(2))


print("weight_N", weight)
for dx_mm in (0, -5, 5):
  trial(dx_mm)
