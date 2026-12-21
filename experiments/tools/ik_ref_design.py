#!/usr/bin/env python
"""IK-solve a consistent seated reference pose and squat keyframes (CPU only).

Metrics on the Q1 model (stool at pos_x=-0.22, seat top 0.24, depth 0.34, width 0.42):
  * sole_min_z : lowest foot capsule point (should be 0 on the floor)
  * foot_pitch : foot forward axis tilt (0 = flat)
  * seat_gap   : min capsule surface SDF of pelvis/hip/knee subtrees to the seat box (0 = resting, <0 = penetration)
  * com_x      : whole-body CoM x (world)
"""
import sys
import numpy as np
import mujoco
from scipy.optimize import least_squares

sys.path.insert(0, "/root/q1-training/q1-sit-stand-stool")
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
from assets.robots.q1_v3 import q1_v3_constants as q1
from sit_stand.robot import ModParamsCfg, apply_body_mods

spec = q1.get_spec()
apply_body_mods(spec, ModParamsCfg())
m = spec.compile()
d = mujoco.MjData(m)

STOOL_X = -0.22
HOME = np.zeros(m.nq)
HOME[0:3] = [0, 0, 0.42]
HOME[3:7] = [1, 0, 0, 0]
for jn, v in q1.HOME_KEYFRAME.joint_pos.items():
    HOME[m.joint(jn).qposadr[0]] = float(v)

def jadr(n):
    return m.joint(n).qposadr[0]

def geom_pts(gid):
    t = m.geom_type[gid]; s = m.geom_size[gid]
    p = d.geom_xpos[gid]; R = d.geom_xmat[gid].reshape(3, 3)
    pts = []
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(p + R @ (np.array([sx, sy, sz]) * s))
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        r, h = s[0], s[1]
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for zz in (-h, 0, h):
                pts.append(p + R @ np.array([r * np.cos(a), r * np.sin(a), zz]))
        pts += [p + R @ np.array([0, 0, h + r]), p + R @ np.array([0, 0, -h - r])]
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        r, h = s[0], s[1]
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for zz in (-h, 0, h):
                pts.append(p + R @ np.array([r * np.cos(a), r * np.sin(a), zz]))
    else:
        pts.append(p)
    return pts

foot_gids = [g for g in range(m.ngeom) if m.geom_contype[g] != 0 and "ankle_roll" in m.body(m.geom_bodyid[g]).name]
touch_bodies = [m.body(b).id for b in [
    "pelvis", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link",
    "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link"]]
touch_gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] in touch_bodies and m.geom_contype[g] != 0]
knee_gids = [g for g in range(m.ngeom) if m.geom_contype[g] != 0 and "knee" in m.body(m.geom_bodyid[g]).name]
foot_body = m.body("left_ankle_roll_link").id

SEAT_C = np.array([STOOL_X, 0.0, 0.22])
SEAT_H = np.array([0.17, 0.21, 0.02])
LEGS = [(m.body("stool") if False else None, None)]
# stool legs boxes
LEG_BOXES = []
leg_h = 0.24 - 0.04
lx = 0.17 - 0.02 - 0.02
ly = 0.21 - 0.02 - 0.02
for sx in (-1, 1):
    for sy in (-1, 1):
        LEG_BOXES.append((np.array([STOOL_X + sx * lx, sy * ly, leg_h / 2]), np.array([0.02, 0.02, leg_h / 2])))

def box_sdf(p, c, h):
    q = np.abs(p - c) - h
    return np.linalg.norm(np.maximum(q, 0.0)) + min(max(q[0], q[1], q[2]), 0.0)

def stool_gap(pts_gids, include_legs=True):
    boxes = [(SEAT_C, SEAT_H)] + (LEG_BOXES if include_legs else [])
    return min(box_sdf(p, c, h) for g in pts_gids for p in geom_pts(g) for c, h in boxes)

def apply_pose(px_local, pz, hip, knee, ankle, pitch=0.0, roll=0.0, yaw=0.0):
    q = HOME.copy()
    q[0] = STOOL_X + px_local
    q[1] = 0.0
    q[2] = pz
    # orientation: yaw about z, then pitch about y, then roll about x (w,x,y,z)
    cy, sy_ = np.cos(yaw / 2), np.sin(yaw / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    qw, qx, qy, qz = cy * cp * cr + sy_ * sp * sr, cy * cp * sr - sy_ * sp * cr, cy * sp * cr + sy_ * cp * sr, sy_ * cp * cr - cy * sp * sr
    q[3:7] = [qw, qx, qy, qz]
    for side in ("left", "right"):
        q[jadr(f"{side}_hip_pitch_joint")] = hip
        q[jadr(f"{side}_knee_joint")] = knee
        q[jadr(f"{side}_ankle_pitch_joint")] = ankle
        q[jadr(f"{side}_shoulder_pitch_joint")] = -0.30
    d.qpos[:] = q
    mujoco.mj_forward(m, d)

def metrics():
    fz = min(p[2] for g in foot_gids for p in geom_pts(g))
    R = d.xmat[foot_body].reshape(3, 3)
    fpitch = np.arctan2(R[2, 0], R[0, 0])  # foot x-axis tilt (z component)
    sg = stool_gap(touch_gids)
    kg = stool_gap(knee_gids)
    return fz, fpitch, sg, kg, float(d.subtree_com[0][0]), float(d.subtree_com[0][2])

def solve_seated(px_local=0.03, pz=0.267, x0=(-1.329, 1.2791, -0.24)):
    def res(v):
        hip, knee, ankle = v
        apply_pose(px_local, pz, hip, knee, ankle)
        fz, fp, sg, kg, cx, cz = metrics()
        return [fz / 0.01, fp / 0.02, sg / 0.005, (hip - x0[0]) * 0.02, (knee - x0[1]) * 0.02, (ankle - x0[2]) * 0.02]
    r = least_squares(res, x0, xtol=1e-12, ftol=1e-12, max_nfev=200)
    apply_pose(px_local, pz, *r.x)
    return r.x, metrics(), r.cost

if __name__ == "__main__":
    print("== current measured seated values (upright) ==")
    apply_pose(0.03, 0.267, -1.329, 1.2791, -0.24)
    fz, fp, sg, kg, cx, cz = metrics()
    print(f"hip=-1.329 knee=1.2791 ankle=-0.24 | sole_z={fz:+.4f} foot_pitch={fp:+.4f} seat_gap={sg:+.4f} knee_gap={kg:+.4f} com=({cx:+.3f},{cz:.3f})")
    for pz_ in (0.267,):
        v, mt, cost = solve_seated(0.03, pz_)
        fz, fp, sg, kg, cx, cz = mt
        print(f"\n== IK seated at pelvis=(0.03, z={pz_}) ==")
        print(f"hip={v[0]:+.4f} knee={v[1]:+.4f} ankle={v[2]:+.4f}")
        print(f"sole_z={fz:+.4f} foot_pitch={fp:+.4f} seat_gap={sg:+.4f} knee_gap={kg:+.4f} com=({cx:+.3f},{cz:.3f}) cost={cost:.2e}")
