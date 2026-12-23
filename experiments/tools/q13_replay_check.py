"""Replay check (实验结论 2026-12-23 19:05, Q1 before regenerating pool).

Take states from a real m399 stand-start rollout at 0.30 stool depth, record a
full snapshot (qpos, qvel, root state, stool, clocks/counters, EMA, last action,
obs), restore via the EXISTING snapshot reset flow, then continue 1-2 s and
compare against the original trajectory.

Three arms:
  A) current snapshot reset flow (npz format + built-in spawn noise)
  B) same snapshot data but ZERO spawn noise (via _write_seated_snapshot_pose
     with noise overrides) + current clock restore
  C) full-state restore (B + time_frames, ref_pelvis_local, last action)

If A fails to replay but C matches the original, the mismatch is in the reset
restoration, not the policy / spawn pose.
"""
import sys, os, json
from pathlib import Path
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
os.chdir(REPO)
import tyro
from dataclasses import asdict
import evaluate_sit_stand as ev
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, compute_metrics, _write_seated_snapshot_pose

M399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"


def main(
    checkpoint: str = M399,
    seat_depth: float = 0.30,
    seed: int = 5,
    episodes: int = 4,
    take_step: int = 110,      # t=2.2 s (after sit-down, sit_ok held)
    replay_steps: int = 60,    # 1.2 s
    out: str = "eval_outputs/q13_replay_check.json",
):
    device = "cuda:0"
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    ev.apply_stage_defaults(cfg, "sit")
    d = ev._load_training_env_yaml(checkpoint, "")
    for key in ("stool", "thresholds"):
        src = d.get(key)
        if isinstance(src, dict):
            dst = getattr(cfg, key)
            for k, v in src.items():
                if hasattr(dst, k):
                    try: setattr(dst, k, v)
                    except Exception: pass
    cfg.stool.seat_depth = float(seat_depth)
    _rs = cfg.events["reset_sit_stand"]
    _rs.params["init_seated"] = False
    _rs.params["preset_sit_hold"] = True
    _rs.params.pop("seated_snapshot_file", None)
    _rs.params["stand_snapshot_frac"] = 0.0
    cfg.obs_extras = True
    cfg.wait_go_enabled = False
    ev.sync_reward_weights(cfg); ev.sync_obs_extras(cfg)
    for g in ("actor", "critic"):
        grp = cfg.observations.get(g)
        if grp is not None:
            for t in ("go_signal", "rise_u"):
                if t in grp.terms: del grp.terms[t]
    cfg.episode_length_s = 6.0
    cfg.scene.num_envs = int(episodes)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for grp in cfg.observations.values():
        grp.enable_corruption = False

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env_wrapped = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(
        env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
        "eval_outputs/_replay_tmp", device,
    )
    runner.load(checkpoint)
    policy = runner.alg.get_policy(); policy.eval()
    robot = env.scene["robot"]
    stool = env.scene["stool"]
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    names = list(robot.joint_names)

    def _capture():
        st = get_state(env)
        origins = env.scene.env_origins
        root = robot.data.root_link_pos_w.clone()
        quat = robot.data.root_link_quat_w.clone()
        linvel = robot.data.root_link_lin_vel_w.clone()
        angvel = robot.data.root_link_ang_vel_w.clone()
        qpos = robot.data.joint_pos.clone()
        qvel = robot.data.joint_vel.clone()
        stool_pos = stool.data.root_link_pos_w.clone() if hasattr(stool.data, "root_link_pos_w") else stool.data.object_pos_w.clone()
        snap = {
            "root_rel": (root - origins).cpu().numpy(),
            "quat": quat.cpu().numpy(),
            "linvel": linvel.cpu().numpy(),
            "angvel": angvel.cpu().numpy(),
            "qpos": qpos.cpu().numpy(),
            "qvel": qvel.cpu().numpy(),
            "stool_rel": (stool_pos - origins).cpu().numpy(),
            "phase_time": st.phase_time.cpu().numpy(),
            "sit_frames": st.sit_frames.cpu().numpy(),
            "long_sit_frames": st.long_sit_frames.cpu().numpy(),
            "pitch_ema": st.pitch_ema.cpu().numpy(),
            "seat_contact_time": st.seat_contact_time.cpu().numpy(),
            "time_frames": st.time_frames.cpu().numpy(),
        }
        return snap, st

    # ---- 1. original rollout ----
    obs, _ = env_wrapped.reset()
    orig = {"qpos": [], "qvel": [], "root": [], "obs": [], "act": [], "sit_ok": [], "ref": []}
    snap_take = None
    st_take = None
    obs_take = None
    for step in range(take_step + replay_steps):
        with torch.no_grad():
            actions = policy(obs)
        if step == take_step:
            snap_take, st_take = _capture()
            obs_take = obs["actor"].clone()
        orig["qpos"].append(robot.data.joint_pos.detach().cpu().clone())
        orig["qvel"].append(robot.data.joint_vel.detach().cpu().clone())
        orig["root"].append(robot.data.root_link_pos_w.detach().cpu().clone())
        orig["obs"].append(obs["actor"].detach().cpu().clone())
        orig["act"].append(env.action_manager.action.detach().cpu().clone())
        m = compute_metrics(env)
        orig["sit_ok"].append(m["sit_ok"].detach().cpu().clone())
        orig["ref"].append(get_state(env).ref_pelvis_local.detach().cpu().clone())
        obs, rew, dones, extras = env_wrapped.step(actions)
        if bool(dones.any()):
            print("ORIGINAL trajectory had a death before replay window")
            break

    # save snapshot npz in existing format
    snap_path = "eval_outputs/_replay_snap.npz"
    np.savez(snap_path, **snap_take)
    print("[capture] step=%d qpos=%s root_rel=%s long_sit=%s" % (
        take_step, np.round(snap_take["qpos"][0, :4], 4),
        np.round(snap_take["root_rel"][0], 4), snap_take["long_sit_frames"][:4]))

    # restore params after replay
    orig_params = dict(_rs.params)
    arms = {}

    def _restore_arm(arm_name, arm):
        nonlocal env, env_wrapped, robot, stool, obs
        if arm == "A_current":
            # EventManager copies event params at construction time: A must
            # build a fresh env with snapshot params set BEFORE construction.
            import copy as _copy
            cA = _copy.deepcopy(cfg)
            cA.events["reset_sit_stand"].params["init_seated"] = True
            cA.events["reset_sit_stand"].params["seated_snapshot_file"] = snap_path
            cA.events["reset_sit_stand"].params["stand_snapshot_frac"] = 0.0
            cA.seed = int(seed)
            env = ManagerBasedRlEnv(cfg=cA, device=device, render_mode=None)
            env_wrapped = RslRlVecEnvWrapper(env)
            obs, _ = env_wrapped.reset()
            robot = env.scene["robot"]
            stool = env.scene["stool"]
        else:
            env.reset()
        st = get_state(env)
        if arm in ("B_noise_free", "C_full_state"):
            # overwrite the built-in unconditional spawn noise with exact
            # recorded qpos/qvel/root velocities (zero noise)
            snap = {k: torch.tensor(v, device=device, dtype=torch.float32) for k, v in snap_take.items()}
            origins = env.scene.env_origins
            _write_seated_snapshot_pose(
                env, torch.arange(n, device=device), origins, robot, stool,
                torch.zeros(n, device=device), torch.zeros(n, device=device),
                torch.zeros(n, device=device), torch.zeros(n, device=device),
                torch.zeros(n, device=device), torch.zeros(n, device=device),
                float(cfg.events["reset_sit_stand"].params.get("stool_x", -0.22)),
                float(cfg.events["reset_sit_stand"].params.get("stool_y", 0.0)),
                float(cfg.events["reset_sit_stand"].params.get("stool_yaw", 0.0)),
                snap, 0.0, 0.0,
            )
            # zero out the unconditional root velocity noise and shoulder/elbow q noise
            root = torch.zeros((n, 13), device=device)
            root[:, 0:3] = origins[:, 0:3] + snap["root_rel"]
            root[:, 3:7] = snap["quat"]
            root[:, 7:10] = snap["linvel"]
            root[:, 10:13] = snap["angvel"]
            robot.write_root_state_to_sim(root, env_ids=torch.arange(n, device=device))
            robot.write_joint_state_to_sim(snap["qpos"], snap["qvel"], env_ids=torch.arange(n, device=device))
            env.sim.forward()
            st = get_state(env)
        if arm == "C_full_state":
            # restore missing clocks / ref / last-action
            st.time_frames[:] = torch.tensor(snap_take["time_frames"], device=device)
            st.ref_pelvis_local[:] = st_take.ref_pelvis_local
            # obs 'actions' term reads the action manager's last action; emulate by
            # feeding the recorded last action once (not available via public API,
            # so report residual difference)
            st.ref_joint_pos[:] = st_take.ref_joint_pos
            st.snap_seated_joint_pos[:] = st_take.snap_seated_joint_pos
            st.snap_seat_local[:] = st_take.snap_seat_local
            # obs['actions'] = env.action_manager.action (last_action). reset
            # zeroes it; restore the action that produced this state.
            env.action_manager.action[:] = torch.tensor(
                orig["act"][take_step - 1], device=device, dtype=env.action_manager.action.dtype
            )
            env.observation_manager._obs_buffer = None  # force obs recompute
        obs = env_wrapped.get_observations()
        d0 = {
            "qpos": float((robot.data.joint_pos - torch.tensor(snap_take["qpos"], device=device)).abs().mean()),
            "qvel": float((robot.data.joint_vel - torch.tensor(snap_take["qvel"], device=device)).abs().mean()),
            "root_xy": float((robot.data.root_link_pos_w[:, :2] - (env.scene.env_origins[:, :2] + torch.tensor(snap_take["root_rel"][:, :2], device=device))).abs().mean()),
            "root_z": float((robot.data.root_link_pos_w[:, 2] - torch.tensor(snap_take["root_rel"][:, 2], device=device)).abs().mean()),
            "obs": float((obs["actor"] - obs_take).abs().mean()),
        }
        print("[%s] t0 diff: %s" % (arm, {k: round(v, 5) for k, v in d0.items()}))
        _od = (obs["actor"][0] - obs_take[0]).abs().cpu().numpy()
        _tops = sorted(range(len(_od)), key=lambda k: -_od[k])[:8]
        print("[%s] top obs diff dims=%s" % (arm, [(int(k), round(float(_od[k]), 4)) for k in _tops]))
        print("[%s] qpos0 restored=%s orig=%s" % (arm, np.round(robot.data.joint_pos[0].detach().cpu().numpy()[:6], 4), np.round(snap_take["qpos"][0, :6], 4)))
        print("[%s] root0 restored=%s orig=%s" % (arm, np.round(robot.data.root_link_pos_w[0].detach().cpu().numpy(), 4), np.round(env.scene.env_origins[0].detach().cpu().numpy() + snap_take["root_rel"][0], 4)))
        # replay from policy (first action of replay is step take_step's action)
        obs_r = {k: v.clone() for k, v in obs.items()}
        rec = {"qpos": [], "obs": [], "act": [], "sit_ok": []}
        dead_step = None
        for k in range(replay_steps):
            with torch.no_grad():
                a = policy(obs_r)
            rec["qpos"].append(robot.data.joint_pos.detach().cpu().clone())
            rec["obs"].append(obs_r["actor"].detach().cpu().clone())
            rec["act"].append(a.detach().cpu().clone())
            rec["sit_ok"].append(compute_metrics(env)["sit_ok"].detach().cpu().clone())
            obs_r, _, dones, _ = env_wrapped.step(a)
            if bool(dones.any()):
                if dead_step is None:
                    dead_step = k + 1
                env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
                obs_r = env_wrapped.get_observations()
        base = take_step
        dq = [float((rec["qpos"][k] - orig["qpos"][base + k]).abs().mean()) for k in range(replay_steps)]
        do = [float((rec["obs"][k] - orig["obs"][base + k]).abs().mean()) for k in range(replay_steps)]
        da = [float((rec["act"][k] - orig["act"][base + k]).abs().mean()) for k in range(replay_steps)]
        sit_match = [float((rec["sit_ok"][k] == orig["sit_ok"][base + k]).float().mean()) for k in range(replay_steps)]
        arms[arm] = {
            "t0_diff": d0,
            "dq_mean_first5": round(float(np.mean(dq[:5])), 5),
            "dq_mean_all": round(float(np.mean(dq)), 5),
            "dq_max": round(float(np.max(dq)), 5),
            "dobs_mean_first5": round(float(np.mean(do[:5])), 5),
            "dact_mean_first5": round(float(np.mean(da[:5])), 5),
            "sit_ok_match_frac": round(float(np.mean(sit_match)), 3),
            "first_death_step": dead_step,
        }
        print("[%s] replay: %s" % (arm, {k: v for k, v in arms[arm].items() if k != "t0_diff"}))

    _restore_arm("A_current", "A_current")
    _restore_arm("B_noise_free", "B_noise_free")
    _restore_arm("C_full_state", "C_full_state")
    _rs.params.clear(); _rs.params.update(orig_params)
    env.close()
    result = {"seat_depth": seat_depth, "seed": seed, "take_step": take_step,
              "replay_steps": replay_steps, "arms": arms}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    tyro.cli(main)
