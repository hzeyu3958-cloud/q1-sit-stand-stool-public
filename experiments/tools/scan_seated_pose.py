import sys, math
import numpy as np
import mujoco
sys.path.insert(0, '/root/q1-training/qyro_rl_mjlab')
from src.assets.robots.q1_v3 import q1_v3_constants as qc

SEAT_X, SEAT_TOP, SEAT_D, SEAT_W, THICK = -0.22, 0.24, 0.34, 0.42, 0.04

def make_model():
    spec = qc.get_spec()
    body = spec.worldbody.add_body(name='stool', pos=[SEAT_X, 0.0, 0.0])
    seat = body.add_geom(name='seat_geom', type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=[SEAT_D/2, SEAT_W/2, THICK/2], pos=[0,0,SEAT_TOP-THICK/2])
    seat.friction=[0.6,0.005,0.0001]
    leg_h = SEAT_TOP - THICK
    lx = SEAT_D/2 - 0.02 - 0.02; ly = SEAT_W/2 - 0.02 - 0.02
    i=0
    for sx in (-1,1):
        for sy in (-1,1):
            i+=1
            g=body.add_geom(name=f'leg{i}_geom', type=mujoco.mjtGeom.mjGEOM_BOX,
                            size=[0.02,0.02,leg_h/2], pos=[sx*lx, sy*ly, leg_h/2])
            g.friction=[0.6,0.005,0.0001]
    return spec.compile()

m = make_model(); d = mujoco.MjData(m)
home = dict(qc.HOME_KEYFRAME.joint_pos)
jq = {n: m.jnt_qposadr[m.joint(n).id] for n in home}
foot_ids=[m.geom(n).id for n in ['left_foot1_collision','left_foot2_collision','left_foot3_collision','left_foot4_collision','left_foot5_collision','right_foot1_collision','right_foot2_collision','right_foot3_collision','right_foot4_collision','right_foot5_collision']]
stool_body = d.body('stool').id
robot_bodies = {d.body(n).id for n in d.body('pelvis').name} if False else None

def fk(rx, rz, hp, kn, ap, pitch=0.0):
    d.qpos[:]=0; d.qpos[0]=rx; d.qpos[1]=0; d.qpos[2]=rz
    d.qpos[3]=math.cos(pitch/2); d.qpos[4]=0; d.qpos[5]=math.sin(pitch/2); d.qpos[6]=0  # quat w,x,y,z: pitch about y
    for k,v in home.items(): d.qpos[jq[k]]=v
    for side in ('left','right'):
        d.qpos[jq[f'{side}_hip_pitch_joint']] = hp
        d.qpos[jq[f'{side}_knee_joint']] = kn
        d.qpos[jq[f'{side}_ankle_pitch_joint']] = ap
    mujoco.mj_forward(m, d)
    return d

def solve_ik(rx, rz, pitch=0.0):
    # solve hp, kn with ankle = -(hp+kn) so foot flat; target foot center x=0.02, min foot z=0
    best=None
    hp_grid = np.arange(-115, -30, 1.5)
    kn_grid = np.arange(35, 130, 1.5)
    for hp in hp_grid:
        for kn in kn_grid:
            ap = -(hp+kn)
            if not (-41 < ap < 21):  # deg, within ankle limit -0.724..0.375 rad
                continue
            fk(rx, rz, math.radians(hp), math.radians(kn), math.radians(ap), pitch)
            zs=[d.geom_xpos[i][2] for i in foot_ids]; xs=[d.geom_xpos[i][0] for i in foot_ids]
            err = abs(min(zs)) + abs(np.mean(xs)-0.02)
            if best is None or err < best[0]:
                best=(err, hp, kn, ap)
    return best

def contacts_report():
    stool_g = {i for i in range(m.ngeom) if m.geom_bodyid[i]==stool_body}
    allowed, forbidden = [], []
    for ci in range(d.ncon):
        c=d.contact[ci]; g1,g2=c.geom1,c.geom2
        if (g1 in stool_g) != (g2 in stool_g):
            other = g2 if g1 in stool_g else g1
            bname = m.body(m.geom_bodyid[other]).name
            # forbidden = torso subtree (waist_roll_link +) or knee subtree (knee_link +)
            if 'waist' in bname or 'torso' in bname or 'head' in bname or 'shoulder' in bname or 'elbow' in bname or 'wrist' in bname:
                forbidden.append((bname, round(float(c.dist),4)))
            elif 'knee' in bname or 'ankle' in bname or 'foot' in bname:
                forbidden.append((bname, round(float(c.dist),4)))
            else:
                allowed.append((bname, round(float(c.dist),4)))
    return allowed, forbidden

print('scan: root x, root z -> hip, knee, ankle(deg), foot_minz, foot_x, max_pen(allowed), forbidden, com_x, torso_contacts')
results=[]
for rx in np.arange(-0.28, -0.13, 0.01):
    for rz in np.arange(0.24, 0.36, 0.01):
        err, hp, kn, ap = solve_ik(rx, rz)
        if err > 0.004: continue
        fk(rx, rz, math.radians(hp), math.radians(kn), math.radians(ap))
        allowed, forbidden = contacts_report()
        zs=[d.geom_xpos[i][2] for i in foot_ids]; xs=[d.geom_xpos[i][0] for i in foot_ids]
        pen = max([-x[1] for x in allowed], default=0.0)
        results.append((rx, rz, hp, kn, ap, min(zs), np.mean(xs), pen, len(allowed), len(forbidden), float(d.subtree_com[d.body('pelvis').id][0]), [f[0] for f in forbidden][:3]))
# print feasible: no forbidden, pen < 0.012, foot ok
print('total poses:', len(results))
ok=[r for r in results if r[9]==0 and r[7] < 0.012 and abs(r[5])<0.004]
print('feasible (no forbidden, pen<12mm):', len(ok))
for r in ok:
    print('x=%.2f z=%.3f hp=%.1f kn=%.1f ap=%.1f footz=%.4f footx=%.3f pen=%.4f nallow=%d comx=%.3f' % (r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[10]))
print('--- sample with forbidden near ---')
bad=[r for r in results if r[9]>0][:10]
for r in bad:
    print('x=%.2f z=%.3f pen=%.4f forb=%s' % (r[0],r[1],r[7],r[11]))
