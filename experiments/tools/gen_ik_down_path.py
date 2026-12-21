#!/usr/bin/env python
"""Design + validate the planted-feet IK descent path; emit table for reference.py.

Path in stool frame (pelvis local x, z):
  phase 1 u in [0, 0.55]: (0.22, 0.42) -> (0.175, 0.352)  squat above feet
  phase 2 u in [0.55, 1.0]: (0.175, 0.352) -> (0.03, 0.3125)  slide pelvis back onto seat
IK per sample: hip_pitch, knee, ankle_pitch so that feet stay flat on the floor
at their standing x-position (3 eq, 3 unknowns). Symmetric.
"""
import itertools
import json
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/mnt/d/WSL")
import ik_ref_design as K

K.apply_pose(0.22, 0.42, -0.09, 0.22, -0.13)
_fx = [p[0] for g in K.foot_gids for p in K.geom_pts(g)]
HOME_FXC = 0.5 * (min(_fx) + max(_fx))
HOME_FX0, HOME_FX1 = min(_fx), max(_fx)

SOFT = {}
for jn in ("left_hip_pitch_joint", "left_knee_joint", "left_ankle_pitch_joint"):
    j = K.m.joint(jn)
    lo, hi = j.range
    c = 0.5 * (lo + hi); h = 0.5 * (hi - lo)
    SOFT[jn] = (c - 0.9 * h, c + 0.9 * h)


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def path_pelvis(u):
    if u <= 0.55:
        s = smoothstep(u / 0.55)
        return 0.22 + s * (0.175 - 0.22), 0.42 + s * (0.352 - 0.42)
    s = smoothstep((u - 0.55) / 0.45)
    return 0.175 + s * (0.03 - 0.175), 0.352 + s * (0.3125 - 0.352)


def solve(px, pz, warm=None):
    def res(v):
        hip, knee, ankle = v
        K.apply_pose(px, pz, hip, knee, ankle)
        fz, fp, sg, kg, cx, cz = K.metrics()
        fxx = [p[0] for g in K.foot_gids for p in K.geom_pts(g)]
        fxc = 0.5 * (min(fxx) + max(fxx))
        return [fz / 0.003, fp / 0.008, (fxc - HOME_FXC) / 0.003]

    starts = [warm] if warm is not None else []
    starts += [(-0.061, 0.162, -0.104), (-0.5, 1.1, -0.6), (-0.9, 1.6, -0.65), (-1.1, 1.4, -0.3), (-1.2, 1.25, -0.09)]
    best = None
    for x0 in starts:
        x0 = tuple(np.clip(x0, [-2.2, 0.03, -0.77], [-0.02, 2.42, 0.42]))
        r = least_squares(res, x0, bounds=([-2.3, 0.02, -0.78], [-0.01, 2.43, 0.43]),
                          xtol=1e-13, ftol=1e-13, max_nfev=250)
        if best is None or r.cost < best.cost:
            best = r
        if best.cost < 1e-12:
            break
    hip, knee, ankle = best.x
    K.apply_pose(px, pz, hip, knee, ankle)
    fz, fp, sg, kg, cx, cz = K.metrics()
    fxx = [p[0] for g in K.foot_gids for p in K.geom_pts(g)]
    return dict(hip=float(hip), knee=float(knee), ankle=float(ankle), fz=float(fz), fp=float(fp),
                sg=float(sg), kg=float(kg), cx=float(cx), fx0=float(min(fxx)), fx1=float(max(fxx)),
                cost=float(best.cost))


if __name__ == "__main__":
    N = 41
    us = np.linspace(0, 1, N)
    rows = []
    warm = (-0.061, 0.162, -0.104)
    print("  u     t(s)   px     pz    | hip     knee    ankle   | sole_z   fp     seat_gap knee_gap com_x   heel    com_out  ankle_margin cost")
    for i, u in enumerate(us):
        px, pz = path_pelvis(float(u))
        r = solve(px, pz, warm)
        warm = (r["hip"], r["knee"], r["ankle"])
        if i == 0:  # force exact home at u=0
            r = dict(hip=-0.061, knee=0.162, ankle=-0.104, fz=0.0, fp=0.0, sg=0.022, kg=0.022, cx=0.006, fx0=HOME_FX0, fx1=HOME_FX1, cost=0.0)
        margin = min(r["ankle"] - SOFT["left_ankle_pitch_joint"][0], SOFT["left_ankle_pitch_joint"][1] - r["ankle"],
                     r["knee"] - SOFT["left_knee_joint"][0], SOFT["left_knee_joint"][1] - r["knee"],
                     r["hip"] - SOFT["left_hip_pitch_joint"][0], SOFT["left_hip_pitch_joint"][1] - r["hip"])
        rows.append(dict(u=float(u), px=float(px), pz=float(pz), hip=r["hip"], knee=r["knee"], ankle=r["ankle"]))
        if i % 2 == 0 or i == N - 1:
            print(f"{u:5.2f} {2*u:5.2f}  {px:.3f}  {pz:.4f} | {r['hip']:+.3f}  {r['knee']:+.3f}  {r['ankle']:+.3f} | "
                  f"{r['fz']:+.4f} {r['fp']:+.4f} {r['sg']:+.4f}  {r['kg']:+.4f}  {r['cx']:+.3f}  {r['fx0']:+.3f}  {r['fx0']-r['cx']:+.3f}   {margin:+.3f}    {r['cost']:.1e}")
    with open("/mnt/d/WSL/ik_down_path.json", "w") as fh:
        json.dump(rows, fh)
    print("saved /mnt/d/WSL/ik_down_path.json rows=", len(rows))
