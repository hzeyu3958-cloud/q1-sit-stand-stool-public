import sys, math
sys.path.insert(0, '/root/q1-training/q1-sit-stand-stool')
import torch
import sit_stand  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from sit_stand.config import apply_stage_defaults
from sit_stand.mdp.state import (
    compute_metrics, get_state, robot_weight, reset_reset_stats, get_reset_stats,
    _refresh_contacts,
)

cfg = load_env_cfg("Q1-SitStand-Stool-v0")
apply_stage_defaults(cfg, "full")
cfg.scene.num_envs = 1
cfg.seed = 42
for g in cfg.observations.values():
    g.enable_corruption = False
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
try:
    env.reset()
    robot = env.scene["robot"]
    w = robot_weight(env)
    print("robot_weight N:", w.cpu().numpy(), "mass kg:", (w/9.81).cpu().numpy())
    # geom friction indexing probe
    try:
        m = env.sim.model
        print("geom_friction shape:", tuple(m.geom_friction.shape))
        stool = env.scene["stool"]
        print("stool geom names:", getattr(stool, "geom_names", None))
        gids = stool.indexing.geom_ids
        print("stool geom_ids:", gids.cpu().numpy()[:10] if hasattr(gids, 'cpu') else gids)
        print("geom_friction[0, gids]:", m.geom_friction[0, gids][:6].cpu().numpy())
    except Exception as e:
        print("geom_friction probe err:", repr(e))

    deg = math.pi/180
    jn = list(robot.joint_names)
    idx = {n: i for i, n in enumerate(jn)}
    def place(rx, rz, hp, kn, ap, label):
        q = robot.data.default_joint_pos.clone()
        for side in ("left", "right"):
            q[0, idx[f"{side}_hip_pitch_joint"]] = hp
            q[0, idx[f"{side}_knee_joint"]] = kn
            q[0, idx[f"{side}_ankle_pitch_joint"]] = ap
        root = torch.zeros((1, 13), device="cuda:0")
        root[0, 0] = rx; root[0, 1] = 0.0; root[0, 2] = rz; root[0, 3] = 1.0
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        _refresh_contacts(env)
        m = compute_metrics(env)
        print(f"[{label}] rx={rx} rz={rz} hp={hp/deg:.1f} kn={kn/deg:.1f} ap={ap/deg:.1f} | "
              f"contact={bool(m['seat_contact'][0])} F={float(m['seat_support_force'][0]):.1f}N "
              f"frac={float(m['support_frac'][0]):.3f} support_ok={bool(m['support_ok'][0])} "
              f"forb_torso={bool(m['forbidden_torso_contact'][0])} forb_leg={bool(m['forbidden_leg_contact'][0])} "
              f"pen={float(m['seat_penetration'][0]):.4f} dxy={float(m['dxy'][0]):.3f} "
              f"both_feet={bool(m['both_feet'][0])} sit_ok={bool(m['sit_ok'][0])} tilt={float(m['torso_tilt'][0]):.3f}")

    # 1) hover (standing, no contact)
    place(0.0, 0.42, -0.09, 0.22, -0.13, "hover_standing")
    # 2) stable weight bearing candidate seated pose
    place(-0.16, 0.33, -65.5*deg, 77.0*deg, -11.5*deg, "seated_candidate")
    # 3) old deep seated pose -> knee/seat collision
    place(-0.22, 0.27, -84*deg, 84*deg, -6*deg, "deep_old_pose")
    # 4) edge rub candidates: slightly in front of seat edge with shallow contact
    place(-0.09, 0.36, -45*deg, 55*deg, -10*deg, "edge_rub_try1")
    place(-0.11, 0.345, -55*deg, 65*deg, -10*deg, "edge_rub_try2")
    place(-0.13, 0.34, -60*deg, 70*deg, -10*deg, "edge_rub_try3")

    # reset stats probe
    reset_reset_stats(env)
    for _ in range(5):
        env.reset()
    print("reset stats:", get_reset_stats(env))
finally:
    env.close()
