"""Replay check v3 (实验结论 2026-12-23 19:54): adds delay-buffer state
(4 DelayedActuators, 0..10 physics-step stochastic lag) and RNG state restore
on top of the patched reset flow (state.py: last_action, time_frames,
ref_pelvis_local, ctrl, qacc_warmstart, delay buffers, forward, obs cache).

Arms:
  original rollout (m399, 0.30, stand start) -> capture at t=5.0 s
  reset_fixed run A / run B (1 env each, patched reset + rng restore)
  noise floor = A vs B sit_ok agreement (same state + same rng)
  pass = no death AND A-vs-orig agreement within noise-floor tolerance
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
from sit_stand.mdp.state import get_state, compute_metrics

M399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"


def _build_cfg(checkpoint, seat_depth, seed, num_envs):
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    ev.apply_stage_defaults(cfg, "sit")
    d = ev._load_training_env_yaml(checkpoint, "")
    for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating",
                "load_shaping", "reference", "thresholds", "wrist_clearance",
                "leg_clearance", "joint_soft_margin", "stool"):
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
    if isinstance(d.get("decimation"), (int, float)):
        cfg.decimation = int(d["decimation"])
    if "arm_waist_action_scale" in d:
        cfg.arm_waist_action_scale = float(d["arm_waist_action_scale"]); ev.sync_action_scale(cfg)
    if "arm_action_scale" in d:
        cfg.arm_action_scale = float(d["arm_action_scale"]); ev.sync_action_scale(cfg)
    if "pitch_ema_tau_s" in d:
        cfg.pitch_ema_tau_s = float(d["pitch_ema_tau_s"])
    if "stand_final_bias_enabled" in d:
        cfg.stand_final_bias_enabled = bool(d["stand_final_bias_enabled"])
    if "stand_final_ref_bias" in d:
        _b = d["stand_final_ref_bias"]; cfg.stand_final_ref_bias = dict(_b) if _b else {}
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


def _capture_delay(env):
    out = {}
    robot = env.scene["robot"]
    for di, a in enumerate(getattr(robot, "actuators", [])):
        dbs = getattr(a, "_delay_buffers", None)
        if not dbs:
            continue
        for db in dbs.values():
            cb = db._buffer
            k = "delay%d" % di
            if cb._buffer is not None:
                buf = cb._buffer[:, 0:1, :].detach().cpu().numpy().astype(np.float32)  # (max_len,1,dim)
                out[k + "_buf"] = buf.transpose(1, 0, 2)  # (1,max_len,dim)
            out[k + "_ptr"] = np.array([float(cb._pointer)], dtype=np.float32)
            out[k + "_num_pushes"] = cb._num_pushes[0:1].detach().cpu().numpy().astype(np.float32)
            out[k + "_lags"] = db._current_lags[0:1].detach().cpu().numpy().astype(np.float32)
            out[k + "_step_count"] = db._step_count[0:1].detach().cpu().numpy().astype(np.float32)
            out[k + "_phase"] = db._phase_offsets[0:1].detach().cpu().numpy().astype(np.float32)
    return out


def main(
    checkpoint: str = M399,
    seat_depth: float = 0.30,
    seed: int = 5,
    take_step: int = 250,
    replay_steps: int = 250,
    out: str = "eval_outputs/q13_replay_check_v3.json",
):
    device = "cuda:0"
    n_steps = take_step + replay_steps

    # ---------- 1. original rollout ----------
    cfg1 = _build_cfg(checkpoint, seat_depth, seed, 1)
    env1 = ManagerBasedRlEnv(cfg=cfg1, device=device, render_mode=None)
    wr1 = RslRlVecEnvWrapper(env1)
    r1 = MjlabOnPolicyRunner(wr1, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                             "eval_outputs/_rv3_tmp", device)
    r1.load(checkpoint)
    pol1 = r1.alg.get_policy(); pol1.eval()
    robot1 = env1.scene["robot"]

    obs, _ = wr1.reset()
    orig_ok = []
    snap_take = None
    rng_cpu = None
    rng_cuda = None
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
                "last_action": env1.action_manager.action.detach().cpu().numpy().astype(np.float32),
                "ref_pelvis_local": st.ref_pelvis_local.detach().cpu().numpy().astype(np.float32),
                "ctrl": env1.sim.data.ctrl.detach().cpu().numpy().astype(np.float32),
                "qacc_warmstart": env1.sim.data.qacc_warmstart.detach().cpu().numpy().astype(np.float32),
            }
            snap_take.update(_capture_delay(env1))
            rng_cpu = torch.get_rng_state().clone()
            rng_cuda = torch.cuda.get_rng_state(device).clone()
        m = compute_metrics(env1)
        orig_ok.append(bool(m["sit_ok"][0]))
        obs, _, dones, _ = wr1.step(a)
        if k < take_step and bool(dones.any()):
            print("[orig] died pre-capture at step", k + 1); break
        if k >= take_step and bool(dones.any()):
            print("[orig] died post-capture at step", k + 1); break
    env1.close()
    snap_path = "eval_outputs/_replay_snap_v3.npz"
    np.savez(snap_path, **snap_take)
    torch.save({"cpu": rng_cpu, "cuda": rng_cuda}, "eval_outputs/_replay_rng_v3.pt")
    ref_ok = np.array(orig_ok[take_step:take_step + replay_steps])
    print("[capture] step=%d qpos[:4]=%s long_sit=%s n_delay_keys=%d" % (
        take_step, np.round(snap_take["qpos"][0, :4], 4),
        snap_take["long_sit_frames"], sum(1 for kk in snap_take if kk.startswith("delay"))))

    def _run_reset(label):
        c = _build_cfg(checkpoint, seat_depth, seed, 1)
        c.events["reset_sit_stand"].params["init_seated"] = True
        c.events["reset_sit_stand"].params["seated_snapshot_file"] = snap_path
        c.events["reset_sit_stand"].params["seated_q_noise"] = 0.0
        c.events["reset_sit_stand"].params["seated_qd_noise"] = 0.0
        c.events["reset_sit_stand"].params["seated_vel_noise"] = 0.0
        env = ManagerBasedRlEnv(cfg=c, device=device, render_mode=None)
        wr = RslRlVecEnvWrapper(env)
        runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                     "eval_outputs/_rv3_tmp", device)
        runner.load(checkpoint)
        pol = runner.alg.get_policy(); pol.eval()
        o, _ = wr.reset()
        torch.set_rng_state(torch.load("eval_outputs/_replay_rng_v3.pt")["cpu"])
        torch.cuda.set_rng_state(torch.load("eval_outputs/_replay_rng_v3.pt")["cuda"], device)
        ok = []
        qs = []
        dead = None; dead_terms = None
        tm = env.termination_manager
        tn = list(getattr(tm, "active_terms", None) or [])
        for k in range(replay_steps):
            with torch.no_grad():
                a = pol(o)
            m = compute_metrics(env)
            ok.append(bool(m["sit_ok"][0]))
            qs.append(env.scene["robot"].data.joint_pos[0].detach().cpu().clone())
            o, _, dones, _ = wr.step(a)
            if bool(dones.any()):
                if dead is None:
                    dead = k + 1; dead_terms = {}
                    for nm in tn:
                        try:
                            v = tm.get_term(nm).bool()
                            if bool(v.any()): dead_terms[nm] = True
                        except Exception: pass
                env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
                o = wr.get_observations()
        env.close()
        return np.array(ok), qs, dead, dead_terms

    okA, qA, deadA, termsA = _run_reset("A")
    okB, qB, deadB, termsB = _run_reset("B")
    nf_agree = float((okA == okB).mean())
    nf_dq = float(np.mean([float((qA[k] - qB[k]).abs().mean()) for k in range(replay_steps)]))
    ag_orig = float((okA == ref_ok).mean())
    print("[reset_fixed] noise_floor A-vs-B sit_ok agree=%.4f dq=%.6f | vs orig agree=%.4f | dead A=%s %s B=%s" % (
        nf_agree, nf_dq, ag_orig, deadA, termsA, deadB))
    result = {
        "seat_depth": seat_depth, "seed": seed, "take_s": round(take_step * 0.02, 2),
        "replay_s": round(replay_steps * 0.02, 2),
        "noise_floor_A_vs_B_agree": round(nf_agree, 4),
        "noise_floor_dq": round(nf_dq, 6),
        "reset_fixed_vs_orig_agree": round(ag_orig, 4),
        "dead_A": deadA, "dead_A_terms": termsA, "dead_B": deadB,
        "gate": "no death && vs_orig >= min(0.95, noise_floor - 0.01)",
    }
    print(json.dumps(result, indent=2))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    tyro.cli(main)
