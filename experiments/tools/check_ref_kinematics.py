#!/usr/bin/env python
"""Check kinematic consistency of the descent reference path (CPU, no GPU).

For s in [0, 1] along the 2 s smoothstep descent:
  * pelvis ref local (stool frame) interpolates stand_local -> seat_local
  * leg joints interpolate home -> seated (hip_pitch -1.329, knee 1.2791, ankle -0.24)
  * arms: shoulder_pitch -0.30, others home
Place the robot at that qpos, mj_forward, then measure:
  * foot sole lowest z (should be ~0 if the reference is kinematically consistent)
  * min surface distance of knee_link subtree (shin/foot) to stool boxes
  * whole-body CoM x relative to the feet support interval [min_x, max_x] on the floor
"""
import sys
import numpy as np
import mujoco

sys.path.insert(0, "/root/q1-training/q1-sit-stand-stool")
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")

from assets.robots.q1_v3 import q1_v3_constants as q1
from sit_stand.robot import ModParamsCfg, apply_body_mods

spec = q1.get_spec()
apply_body_mods(spec, ModParamsCfg())
m = spec.compile()
d = mujoco.MjData(m)

STOOL_X = -0.22
SEAT_X_LOCAL = 0.03
SEAT_Z_LOCAL = 0.267
STAND_X_LOCAL = 0.22   # 0 - (-0.22)
STAND_Z_LOCAL = None   # measured below from home pose

home = np.zeros(m.nq)
home[0:3] = [0.0, 0.0, 0.42]
home[3:7] = [1.0, 0.0, 0.0, 0.0]
for jn, v in q1.HOME_KEYFRAME.joint_pos.items():
    j = m.joint(jn)
    home[j.qposadr[0]] = float(v)
d.qpos[:] = home
mujoco.mj_forward(m, d)
STAND_Z_LOCAL = 0.42
print(f"home pelvis z = {STAND_Z_LOCAL:.4f}")

# joint addresses
def jadr(name):
    return m.joint(name).qposadr[0]

# body sets
body_names = [m.body(i).name for i in range(m.nbody)]
print("leg bodies:", [b for b in body_names if "knee" in b or "ankle" in b or "foot" in b])
print("all bodies:", body_names)

def subtree_bodies(root_name):
    root = m.body(root_name).id
    out = []
    for i in range(m.nbody):
        b = i
        while b != 0 and b != root:
            b = m.body_parentid[b]
        if b == root:
            out.append(i)
    return out

knee_bodies = subtree_bodies("left_knee_link") + subtree_bodies("right_knee_link")
foot_bodies = [m.body(b).id for b in body_names if ("foot" in b or "ankle_roll" in b)]
print("foot bodies:", [m.body(b).name for b in foot_bodies])

# stool boxes (world): (center, half)
hx, hy, hz = 0.34 / 2, 0.42 / 2, 0.04 / 2
boxes = [((STOOL_X, 0.0, 0.24 - hz), (hx, hy, hz))]
leg_h = 0.24 - 0.04
lx = hx - 0.02 - 0.04 / 2
ly = hy - 0.02 - 0.04 / 2
for sx in (-1, 1):
    for sy in (-1, 1):
        boxes.append(((STOOL_X + sx * lx, sy * ly, leg_h / 2), (0.02, 0.02, leg_h / 2)))

def geom_points(gid):
    """Sample surface points of a collision geom in world coords."""
    t = m.geom_type[gid]
    size = m.geom_size[gid]
    pos = d.geom_xpos[gid]
    R = d.geom_xmat[gid].reshape(3, 3)
    pts = []
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(pos + R @ (np.array([sx, sy, sz]) * size))
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        r, h = size[0], size[1]
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for zz in (-h, 0.0, h):
                pts.append(pos + R @ np.array([r * np.cos(a), r * np.sin(a), zz]))
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        r, h = size[0], size[1]
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for zz in (-h, h):
                pts.append(pos + R @ np.array([r * np.cos(a), r * np.sin(a), zz]))
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        r = size[0]
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for zz in (-r, 0, r):
                pts.append(pos + R @ np.array([r * np.cos(a), r * np.sin(a), zz]))
    else:
        pts.append(pos)
    return pts

def box_sdf(p, c, half):
    q = np.abs(p - np.array(c)) - np.array(half)
    outside = np.linalg.norm(np.maximum(q, 0.0))
    inside = min(max(q[0], q[1], q[2]), 0.0)
    return outside + inside

def min_stool_dist(gids):
    md = 1e9
    for g in gids:
        for p in geom_points(g):
            for c, h in boxes:
                md = min(md, box_sdf(p, c, h))
    return md

knee_gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] in knee_bodies and m.geom_contype[g] != 0]
foot_gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] in foot_bodies and m.geom_contype[g] != 0]
print("knee geoms:", [(m.geom(g).name, m.body(m.geom_bodyid[g]).name) for g in knee_gids])
print("foot geoms:", [(m.geom(g).name, m.body(m.geom_bodyid[g]).name) for g in foot_gids])

def set_state(s):
    q = home.copy()
    q[0] = STOOL_X + (STAND_X_LOCAL + s * (SEAT_X_LOCAL - STAND_X_LOCAL))
    q[1] = 0.0
    q[2] = STAND_Z_LOCAL + s * (SEAT_Z_LOCAL - STAND_Z_LOCAL)
    for side in ("left", "right"):
        q[jadr(f"{side}_hip_pitch_joint")] = (1 - s) * home[jadr(f"{side}_hip_pitch_joint")] + s * (-1.329)
        q[jadr(f"{side}_knee_joint")] = (1 - s) * home[jadr(f"{side}_knee_joint")] + s * 1.2791
        q[jadr(f"{side}_ankle_pitch_joint")] = (1 - s) * home[jadr(f"{side}_ankle_pitch_joint")] + s * (-0.24)
        q[jadr(f"{side}_shoulder_pitch_joint")] = (1 - s) * home[jadr(f"{side}_shoulder_pitch_joint")] + s * (-0.30)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)

print()
print(" s    pelvis_x  pelvis_z | foot_sole_z(min) | knee_stool_d | com_x  foot_x[min,max]  com_in_foot?")
for s in np.linspace(0, 1, 21):
    set_state(s)
    fz = min(p[2] for g in foot_gids for p in geom_points(g))
    kd = min_stool_dist(knee_gids)
    com = d.subtree_com[0]
    fxs = [p[0] for g in foot_gids for p in geom_points(g)]
    fxmin, fxmax = min(fxs), max(fxs)
    ok = fxmin <= com[0] <= fxmax
    print(f"{s:4.2f}  {d.qpos[0]-STOOL_X:+7.4f}  {d.qpos[2]:7.4f} | {fz:+8.4f}        | {kd:+8.4f}     | {com[0]:+6.3f} [{fxmin:+.3f},{fxmax:+.3f}] {ok}")
