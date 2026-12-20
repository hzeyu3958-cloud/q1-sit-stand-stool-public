import sys
sys.path.insert(0, '/root/q1-training/q1-sit-stand-stool')
import torch
import sit_stand  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from sit_stand.config import apply_stage_defaults
from sit_stand.mdp.state import compute_metrics

cfg = load_env_cfg("Q1-SitStand-Stool-v0")
apply_stage_defaults(cfg, "full")
cfg.scene.num_envs = 1
cfg.seed = 42
for g in cfg.observations.values():
    g.enable_corruption = False

extra = (
    ContactSensorCfg(
        name="seat_support",
        primary=ContactMatch(mode="body", pattern=("pelvis", ".*_hip_pitch_link", ".*_hip_roll_link", ".*_hip_yaw_link"), entity="robot"),
        secondary=ContactMatch(mode="geom", pattern="seat_geom", entity="stool"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    ),
    ContactSensorCfg(
        name="lf_net",
        primary=ContactMatch(mode="geom", pattern=r"left_foot[1-5]_collision", entity="robot"),
        secondary=ContactMatch(mode="geom", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    ),
    ContactSensorCfg(
        name="seat_raw_dist",
        primary=ContactMatch(mode="body", pattern=("pelvis", ".*_hip_pitch_link", ".*_hip_roll_link", ".*_hip_yaw_link"), entity="robot"),
        secondary=ContactMatch(mode="geom", pattern="seat_geom", entity="stool"),
        fields=("found", "dist", "pos"),
        reduce="none",
        num_slots=1,
    ),
)
cfg.scene.sensors = tuple(cfg.scene.sensors) + extra
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
try:
    env.reset()
    model = env.sim.model
    print("body_mass shape:", tuple(model.body_mass.shape) if hasattr(model.body_mass, 'shape') else type(model.body_mass))
    bm = model.body_mass
    try:
        total = float(bm[0].sum().item())
    except Exception:
        total = float(torch.as_tensor(bm).sum().item())
    print("total model mass (all bodies) =", total)
    # robot bodies mass: use robot entity body indices?
    robot = env.scene["robot"]
    print("robot body_names[:5]", robot.body_names[:5], "n=", len(robot.body_names))
    # print first few body masses if indexing available
    try:
        print("bm[:, :8]", bm[0, :8].cpu().numpy())
    except Exception as e:
        print("bm inspect err", e)
    print("gravity:", getattr(env.sim.model, 'opt_gravity', 'n/a'))
    try:
        print("gravity arr:", env.sim.model.opt.gravity if hasattr(env.sim.model, 'opt') else 'n/a')
    except Exception as e:
        print(e)

    # step zero actions a couple of times to settle
    zero = torch.zeros((1, 22), device="cuda:0")
    for i in range(2):
        env.step(zero)
    for name in ("seat_contact", "seat_support", "seat_raw_dist", "left_foot_contact", "lf_net", "right_foot_contact"):
        s = env.scene[name]
        d = s.data
        print(f"--- {name}: found={None if d.found is None else d.found.cpu().numpy().tolist()} force={None if d.force is None else d.force.cpu().numpy().round(3).tolist()} dist={None if d.dist is None else d.dist.cpu().numpy().round(4).tolist()} pos={None if getattr(d,'pos',None) is None else d.pos.cpu().numpy().round(3).tolist()}")

    # Now place in seated IK pose: root (-0.22, 0, 0.27), hip -84deg, knee +84deg, ankle -6deg
    import math
    deg = math.pi / 180.0
    jn = robot.joint_names
    q = robot.data.default_joint_pos.clone()
    idx = {n: i for i, n in enumerate(jn)}
    for side in ("left", "right"):
        q[0, idx[f"{side}_hip_pitch_joint"]] = -84 * deg
        q[0, idx[f"{side}_knee_joint"]] = 84 * deg
        q[0, idx[f"{side}_ankle_pitch_joint"]] = -6 * deg
    root = torch.zeros((1, 13), device="cuda:0")
    root[0, 0] = -0.22; root[0, 1] = 0.0; root[0, 2] = 0.27; root[0, 3] = 1.0
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    env.scene.write_data_to_sim()
    env.sim.forward()
    for s in env.scene._sensors.values():
        s.update(0.0)
    print("\n=== seated static pose, after forward ===")
    for name in ("seat_contact", "seat_support", "seat_raw_dist", "left_foot_contact", "lf_net", "right_foot_contact"):
        s = env.scene[name]
        d = s.data
        print(f"--- {name}: found={None if d.found is None else d.found.cpu().numpy().tolist()} force={None if d.force is None else d.force.cpu().numpy().round(3).tolist()} dist={None if d.dist is None else d.dist.cpu().numpy().round(4).tolist()} pos={None if getattr(d,'pos',None) is None else d.pos.cpu().numpy().round(3).tolist()}")
    m = compute_metrics(env)
    print("metrics seat_contact", m["seat_contact"].item(), "dxy", m["dxy"].item(), "tilt", m["torso_tilt"].item(), "pelvis_z", m["pelvis_z"].item())

    # hold seated joint targets via action = (q - default)/0.25, step a few control steps
    act = (q - robot.data.default_joint_pos) / 0.25
    print("\n=== hold seated targets, stepping ===")
    for k in range(6):
        env.step(act)
        for s in env.scene._sensors.values():
            s.update(0.0)
        d = env.scene["seat_support"].data
        f = d.force.cpu().numpy().reshape(-1, 3)[0]
        dr = env.scene["seat_raw_dist"].data
        m = compute_metrics(env)
        print(f"step {k}: pelvis_z={m['pelvis_z'].item():.3f} tilt={m['torso_tilt'].item():.3f} seat_found={m['seat_contact'].item()} support_F={f.round(2).tolist()} dist={None if dr.dist is None else dr.dist.cpu().numpy().round(4).tolist()} both_feet={m['both_feet'].item()} pen={m['seat_penetration'].item():.4f}")
finally:
    env.close()
