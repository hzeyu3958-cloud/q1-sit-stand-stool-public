"""Replay check v2 (实验结论 2026-12-23 19:42).

1) Noise floor: same initial state in 2 independent env slots, no reset flow,
   run both -> sit_ok agreement = reproducibility floor.
2) reset_fixed: the PATCHED reset_sit_stand flow (state.py 19:50) restores
   qpos/qvel/root + clocks + time_frames/ref_pelvis_local + last_action +
   ctrl + qacc_warmstart + sim.forward + obs cache clear, with zero spawn
   noise -> run -> sit_ok agreement vs 1) and vs original rollout, and deaths.
3) Later sample point t=5 s, replay 5 s (250 steps at 0.02 s).

New snapshot fields (also used for the new pool later):
  last_action, ref_pelvis_local, ctrl, qacc_warmstart
"""
import sys, os, json, copy as _copy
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
from sit_stand.mdp.state import get_state, compute_metrics

M399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"


def _build_cfg(checkpoint, seat_depth, seed, num_envs):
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
    cfg.episode_length_s = 30.0
    cfg.scene.num_envs = int(num_envs)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for grp in cfg.observations.values():
        grp.enable_corruption = False
    return cfg


def main(
    checkpoint: str = M399,
    seat_depth: float = 0.30,
    seed: int = 5,
    take_step: int = 250,     # t=5.0 s
    replay_steps: int = 250,  # 5.0 s
    out: str = "eval_outputs/q13_replay_check_v2.json",
):
    device = "cuda:0"
    n_steps = take_step + replay_steps

    # ---------- 1. original rollout ----------
    cfg1 = _build_cfg(checkpoint, seat_depth, seed, 1)
    env1 = ManagerBasedRlEnv(cfg=cfg1, device=device, render_mode=None)
    wr1 = RslRlVecEnvWrapper(env1)
    runner1 = MjlabOnPolicyRunner(wr1, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                  "eval_outputs/_rv2_tmp", device)
    runner1.load(checkpoint)
    pol1 = runner1.alg.get_policy(); pol1.eval()
    robot1 = env1.scene["robot"]

    obs, _ = wr1.reset()
    orig = {"sit_ok": [], "qpos": [], "act": []}
    snap_take = None
    for k in range(n_steps):
        with torch.no_grad():
            a = pol1(obs)
        if k == take_step:
            st = get_state(env1)
            o = env1.scene.env_origins
            snap_take = {
                "root_rel": (robot1.data.root_link_pos_w - o).detach().cpu().numpy().astype(np.float32),
                "quat": robot1.data.root_link_quat_w.detach().cpu().numpy().astype(np.float32),
                "linvel": robot1.data.root_link_lin_vel_w.detach().cpu().numpy().astype(np.float32),
                "angvel": robot1.data.root_link_ang_vel_w.detach().cpu().numpy().astype(np.float32),
                "qpos": robot1.data.joint_pos.detach().cpu().numpy().astype(np.float32),
                "qvel": robot1.data.joint_vel.detach().cpu().numpy().astype(np.float32),
                "stool_rel": (env1.scene["stool"].data.root_link_pos_w - o).detach().cpu().numpy().astype(np.float32),
                "phase_time": st.phase_time.detach().cpu().numpy().astype(np.float32),
                "sit_frames": st.sit_frames.detach().cpu().numpy().astype(np.float32),
                "long_sit_frames": st.long_sit_frames.detach().cpu().numpy().astype(np.float32),
                "long_sit_max_frames": st.long_sit_max_frames.detach().cpu().numpy().astype(np.float32),
                "pitch_ema": st.pitch_ema.detach().cpu().numpy().astype(np.float32),
                "seat_contact_time": st.seat_contact_time.detach().cpu().numpy().astype(np.float32),
                "time_frames": st.time_frames.detach().cpu().numpy().astype(np.float32),
                # new replay fields
                "last_action": env1.action_manager.action.detach().cpu().numpy().astype(np.float32),
                "ref_pelvis_local": st.ref_pelvis_local.detach().cpu().numpy().astype(np.float32),
                "ctrl": env1.sim.data.ctrl.detach().cpu().numpy().astype(np.float32),
                "qacc_warmstart": env1.sim.data.qacc_warmstart.detach().cpu().numpy().astype(np.float32),
            }
        m = compute_metrics(env1)
        orig["sit_ok"].append(m["sit_ok"].detach().cpu().clone())
        obs, _, dones, _ = wr1.step(a)
        if bool(dones.any()):
            print("[orig] died at step", k + 1)
            break
    env1.close()
    snap_path = "eval_outputs/_replay_snap_v2.npz"
    np.savez(snap_path, **snap_take)
    print("[capture] step=%d qpos[:4]=%s root_rel=%s long_sit=%s time_frames=%s" % (
        take_step, np.round(snap_take["qpos"][0, :4], 4), np.round(snap_take["root_rel"][0], 4),
        snap_take["long_sit_frames"], snap_take["time_frames"]))
    ref_ok = torch.stack(orig["sit_ok"][take_step:take_step + replay_steps])  # (T,1)
    ref_ok_np = ref_ok.squeeze(-1).detach().cpu().numpy()

    def _run_from_snap(cfg_factory, n_envs, label, use_reset):
        cfg = cfg_factory(n_envs)
        env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
        wr = RslRlVecEnvWrapper(env)
        runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                     "eval_outputs/_rv2_tmp", device)
        runner.load(checkpoint)
        pol = runner.alg.get_policy(); pol.eval()
        if use_reset:
            o, _ = wr.reset()
        else:
            wr.reset()
            # direct write of the SAME state into every slot (no reset flow)
            snap_t = {k: torch.tensor(v, device=device) for k, v in snap_take.items()}
            o_orig = env.scene.env_origins
            robot = env.scene["robot"]
            root = torch.zeros((n_envs, 13), device=device)
            root[:, 0:3] = o_orig[:, 0:3] + snap_t["root_rel"].repeat(n_envs, 1)
            root[:, 3:7] = snap_t["quat"].repeat(n_envs, 1)
            root[:, 7:10] = snap_t["linvel"].repeat(n_envs, 1)
            root[:, 10:13] = snap_t["angvel"].repeat(n_envs, 1)
            ids = torch.arange(n_envs, device=device)
            robot.write_root_state_to_sim(root, env_ids=ids)
            robot.write_joint_state_to_sim(snap_t["qpos"].repeat(n_envs, 1),
                                           snap_t["qvel"].repeat(n_envs, 1), env_ids=ids)
            # stool mocap
            moc = torch.zeros((n_envs, 7), device=device)
            stool_abs = o_orig[:, 0:3] + snap_t["stool_rel"].repeat(n_envs, 1)
            moc[:, 0:3] = stool_abs
            moc[:, 3] = 1.0
            env.scene["stool"].write_mocap_pose_to_sim(moc, env_ids=ids)
            env.sim.data.ctrl[:] = snap_t["ctrl"].repeat(n_envs, 1)
            env.sim.forward()
            env.sim.data.qacc_warmstart[:] = snap_t["qacc_warmstart"].repeat(n_envs, 1)
            st = get_state(env)
            st.phase[:] = 2; st.sit_achieved[:] = True
            st.phase_time[:] = snap_t["phase_time"]; st.phase_frames[:] = (snap_t["phase_time"] / 0.02).long()
            st.sit_frames[:] = snap_t["sit_frames"].long()
            st.long_sit_frames[:] = snap_t["long_sit_frames"].long()
            st.long_sit_max_frames[:] = snap_t["long_sit_max_frames"].long()
            st.pitch_ema[:] = snap_t["pitch_ema"]
            st.seat_contact_time[:] = snap_t["seat_contact_time"]
            st.time_frames[:] = snap_t["time_frames"].long()
            st.ref_pelvis_local[:] = snap_t["ref_pelvis_local"]
            env.action_manager.action[:] = snap_t["last_action"].repeat(n_envs, 1)
            env.observation_manager._obs_buffer = None
            o = wr.get_observations()
        ok_list = [[] for _ in range(n_envs)]
        qpos_list = [[] for _ in range(n_envs)]
        dead_step = None
        dead_terms = None
        first_obs = None
        _tm = env.termination_manager
        _tnames = list(getattr(_tm, "active_terms", None) or [])
        for k in range(replay_steps):
            if k == 0:
                first_obs = o["actor"].detach().cpu().clone()
            with torch.no_grad():
                a = pol(o)
            m = compute_metrics(env)
            for j in range(n_envs):
                ok_list[j].append(bool(m["sit_ok"][j]))
                qpos_list[j].append(env.scene["robot"].data.joint_pos[j].detach().cpu().clone())
            o, _, dones, _ = wr.step(a)
            if bool(dones.any()):
                if dead_step is None:
                    dead_step = k + 1
                    dead_terms = {}
                    for nm in _tnames:
                        try:
                            v = _tm.get_term(nm).bool()
                            if bool(v.any()):
                                dead_terms[nm] = [int(x) for x in torch.nonzero(v, as_tuple=False).flatten().tolist()]
                        except Exception:
                            pass
                env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
                o = wr.get_observations()
        if dead_terms:
            print("[%s] dead at step %s terms=%s" % (label, dead_step, dead_terms))
        env.close()
        return ok_list, qpos_list, dead_step, first_obs

    # ---------- 2. noise floor: 2 slots, same state, no reset ----------
    ok_nf, q_nf, dead_nf, _ = _run_from_snap(
        lambda ne: _build_cfg(checkpoint, seat_depth, seed, ne), 2, "noise_floor", use_reset=False)
    a0 = np.array(ok_nf[0]); a1 = np.array(ok_nf[1])
    nf_agree = float((a0 == a1).mean())
    nf_dq = float(np.mean([float((q_nf[0][k] - q_nf[1][k]).abs().mean()) for k in range(replay_steps)]))
    nf_vs_orig = float((a0 == ref_ok_np).mean())
    print("[noise_floor] slot0-vs-slot1 sit_ok agree=%.4f dq=%.6f dead=%s | vs orig agree=%.4f" % (
        nf_agree, nf_dq, dead_nf, nf_vs_orig))

    # ---------- 3. patched reset flow ----------
    def _cfg_reset(ne):
        c = _build_cfg(checkpoint, seat_depth, seed, ne)
        c.events["reset_sit_stand"].params["init_seated"] = True
        c.events["reset_sit_stand"].params["seated_snapshot_file"] = snap_path
        c.events["reset_sit_stand"].params["seated_q_noise"] = 0.0
        c.events["reset_sit_stand"].params["seated_qd_noise"] = 0.0
        c.events["reset_sit_stand"].params["seated_vel_noise"] = 0.0
        return c

    ok_rf, q_rf, dead_rf, first_obs = _run_from_snap(_cfg_reset, 2, "reset_fixed", use_reset=True)
    r0 = np.array(ok_rf[0]); r1 = np.array(ok_rf[1])
    rf_agree_nf = float((r0 == a0).mean())
    rf_agree_orig = float((r0 == ref_ok_np).mean())
    rf_dq = float(np.mean([float((q_rf[0][k] - q_nf[0][k]).abs().mean()) for k in range(replay_steps)]))
    print("[reset_fixed] vs noise_floor agree=%.4f vs orig agree=%.4f dq_vs_nf=%.6f dead=%s" % (
        rf_agree_nf, rf_agree_orig, rf_dq, dead_rf))

    result = {
        "seat_depth": seat_depth, "seed": seed, "take_step": take_step,
        "take_s": round(take_step * 0.02, 2), "replay_steps": replay_steps,
        "noise_floor": {"slot0_vs_slot1_sit_ok_agree": round(nf_agree, 4),
                        "dq": round(nf_dq, 6), "dead_step": dead_nf,
                        "vs_orig_agree": round(nf_vs_orig, 4)},
        "reset_fixed": {"vs_noise_floor_agree": round(rf_agree_nf, 4),
                        "vs_orig_agree": round(rf_agree_orig, 4),
                        "dq_vs_noise_floor": round(rf_dq, 6), "dead_step": dead_rf},
        "gate": "no death AND agree >= min(0.95, noise_floor - 0.01) (or == noise floor)",
    }
    print(json.dumps(result, indent=2))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    tyro.cli(main)
