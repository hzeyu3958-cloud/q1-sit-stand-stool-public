"""Full-chain baseline: m399 real-time sit -> continuous sit_ok >= 15 s ->
m1245_go takeover at go=1 (实验结论 2026-12-24 15:19).

No snapshot spawn, no locked target.  The environment is m1245_go's training
config (stage=rise_a, 0.30 stool, 96-dim obs, wait_go gating); m399 sits using
its 94-dim obs (first 94 cols = same terms without rise_u/go_signal), while
st.go is held False and rise ref clock stays frozen at the seated frame.  At
handoff we set go=1, rise_frames=0 (phase stays PHASE_SIT, sit_achieved True),
keep the m399 last raw action in the action buffer (same action definition /
scale), and refresh the observation so go_signal=+1 on the first policy step.
"""
import sys, os, json
from collections import Counter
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

CK399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"
CK1245 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245_go.pt"
SEQ_S = 15.0


def build_cfg(n, seed, episode_length_s):
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    ev.apply_stage_defaults(cfg, "rise_a")
    d = ev._load_training_env_yaml(CK1245, "") or {}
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
    if isinstance(d.get("decimation"), (int, float)):
        cfg.decimation = int(d["decimation"])
    for k in ("arm_waist_action_scale", "arm_action_scale"):
        if k in d:
            setattr(cfg, k, float(d[k])); ev.sync_action_scale(cfg)
    if "pitch_ema_tau_s" in d:
        cfg.pitch_ema_tau_s = float(d["pitch_ema_tau_s"])
    if "stand_final_bias_enabled" in d:
        cfg.stand_final_bias_enabled = bool(d["stand_final_bias_enabled"])
    if "stand_final_ref_bias" in d:
        _b = d["stand_final_ref_bias"]; cfg.stand_final_ref_bias = dict(_b) if _b else {}
    cfg.obs_extras = True
    cfg.wait_go_enabled = True
    cfg.wait_go_fixed_s = 1.0e6  # manual handoff; go kept False explicitly
    cfg.wait_go_pre_rise_frac = 0.0
    cfg.sit_rewards_stop_on_go = True
    rs = cfg.events["reset_sit_stand"]
    rs.params["init_seated"] = False       # standing start, m399 sits in real time
    rs.params["preset_sit_hold"] = True
    rs.params.pop("seated_snapshot_file", None)
    rs.params["stand_snapshot_frac"] = 0.0
    # nominal scene like m399 native sit eval (check3): no stool/robot offsets
    for _k in ("stool_dx", "stool_dy", "stool_z", "robot_yaw", "robot_xy"):
        rs.params[_k] = (0.0, 0.0)
    import inspect as _insp
    _fp = _insp.signature(rs.func).parameters if hasattr(rs, "func") else {}
    for _k in ("seated_q_noise", "seated_qd_noise", "seated_vel_noise",
               "stand_q_noise", "stand_qd_noise"):
        if _k in _fp:
            rs.params[_k] = 0.0
    ev.sync_reward_weights(cfg); ev.sync_obs_extras(cfg)
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.num_envs = int(n)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for grp in cfg.observations.values():
        grp.enable_corruption = False
    return cfg


def load_m399_policy(device):
    """m399 expects 94-dim obs; build a tiny 94-dim dummy env just to load it."""
    c = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    ev.apply_stage_defaults(c, "sit")
    d = ev._load_training_env_yaml(CK399, "") or {}
    for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating",
                "load_shaping", "reference", "thresholds", "wrist_clearance",
                "leg_clearance", "joint_soft_margin", "stool"):
        src = d.get(key)
        if isinstance(src, dict):
            dst = getattr(c, key)
            for k, v in src.items():
                if hasattr(dst, k):
                    try: setattr(dst, k, v)
                    except Exception: pass
    if isinstance(d.get("decimation"), (int, float)):
        c.decimation = int(d["decimation"])
    for k in ("arm_waist_action_scale", "arm_action_scale"):
        if k in d:
            setattr(c, k, float(d[k])); ev.sync_action_scale(c)
    if "pitch_ema_tau_s" in d:
        c.pitch_ema_tau_s = float(d["pitch_ema_tau_s"])
    c.obs_extras = True
    ev.sync_reward_weights(c); ev.sync_obs_extras(c)
    for g in ("actor", "critic"):
        grp = c.observations.get(g)
        if grp is not None:
            for t in ("go_signal", "rise_u"):
                if t in grp.terms:
                    del grp.terms[t]
    c.scene.num_envs = 1
    c.episode_length_s = 2.0
    c.auto_reset = False
    c.seed = 5
    for grp in c.observations.values():
        grp.enable_corruption = False
    env1 = ManagerBasedRlEnv(cfg=c, device=device, render_mode=None)
    wr1 = RslRlVecEnvWrapper(env1)
    r1 = MjlabOnPolicyRunner(wr1, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                             "eval_outputs/_fc_r1", device)
    r1.load(CK399)
    p1 = r1.alg.get_policy(); p1.eval()
    return p1, env1, wr1, r1


def main(seed: int = 5, episodes: int = 64, episode_length_s: float = 30.0, out: str = "", rise_ckpt: str = "", support_filter: bool = True):
    device = "cuda:0"
    import sit_stand.mdp.state as _stmod
    _stmod.SUPPORT_FILTER_ENABLED = bool(support_filter)
    # evaluation fixes the RNG (delay lag sampling draws from global torch RNG)
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    cfg = build_cfg(episodes, seed, episode_length_s)
    n = int(episodes)
    p1, dummy_env, dummy_wr, _r1 = load_m399_policy(device)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner2 = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                  "eval_outputs/_fc_r2", device)
    runner2.load(rise_ckpt if rise_ckpt else CK1245)
    p2 = runner2.alg.get_policy(); p2.eval()

    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False
    st.go_frames[:] = 10 ** 9
    st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()
    go_col_before = obs["actor"][:, -1].min().item(), obs["actor"][:, -1].max().item()
    riseu_col_before = obs["actor"][:, -2].min().item(), obs["actor"][:, -2].max().item()

    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    seq_frames = int(round(SEQ_S / dt))
    handed = torch.zeros(n, dtype=torch.bool, device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    success_t = [-1.0] * n
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    handoff_t = [-1.0] * n
    handoff_sit_ok = [False] * n
    handoff_snaps = []
    # success-verification metrics (post-go continuous stand_ok + final frame)
    post_stand_run = torch.zeros(n, dtype=torch.long, device=device)
    post_stand_max = torch.zeros(n, dtype=torch.long, device=device)
    final_stand_ok = [False] * n
    final_seat_contact = [True] * n
    final_left_seat = [False] * n
    final_stand_frames = [0] * n
    final_phase = [0] * n
    final_pelvis_z = [0.0] * n
    final_t = [-1.0] * n
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    a1_last = torch.zeros(n, 22, device=device)

    for k in range(steps):
        t = (k + 1) * dt
        with torch.no_grad():
            a1 = p1({"actor": obs["actor"][:, :94]})
            a2 = p2(obs)
        a = torch.where(handed.unsqueeze(1), a2, a1)
        a1_last = a1
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        fresh = dones & ~finished
        st = get_state(env)
        m = compute_metrics(env)
        _ok = m["stand_ok"].bool()
        _active = handed & ~finished
        post_stand_run = torch.where(
            _active, torch.where(_ok, post_stand_run + 1, torch.zeros_like(post_stand_run)), post_stand_run
        )
        post_stand_max = torch.where(_active, torch.maximum(post_stand_max, post_stand_run), post_stand_max)
        cand = (~handed) & (~finished) & (st.long_sit_frames >= seq_frames)
        ids_t = torch.nonzero(cand, as_tuple=False).flatten()
        if ids_t.numel() > 0:
            ids = ids_t.tolist()
            handed[ids_t] = True
            st.go[ids_t] = True
            st.rise_frames[ids_t] = 0
            for i in ids:
                handoff_t[i] = round(t, 2)
                handoff_sit_ok[i] = bool(m["sit_ok"][i])
            la_diff = float((env.action_manager.action[ids_t] - a1[ids_t]).abs().max().item())
            env.observation_manager._obs_buffer = None
            obs = wr.get_observations()
            handoff_snaps.append({
                "envs": ids,
                "t": round(t, 2),
                "phase": [int(st.phase[i]) for i in ids],
                "sit_achieved": [bool(st.sit_achieved[i]) for i in ids],
                "go": [bool(st.go[i]) for i in ids],
                "rise_frames": [int(st.rise_frames[i]) for i in ids],
                "sit_frames": [int(st.sit_frames[i]) for i in ids],
                "phase_time": [round(float(st.phase_time[i]), 2) for i in ids],
                "time_frames": [int(st.time_frames[i]) for i in ids],
                "sit_ok": [handoff_sit_ok[i] for i in ids],
                "go_sig_obs": [round(float(x), 2) for x in obs["actor"][ids_t, -1].tolist()],
                "rise_u_obs": [round(float(x), 3) for x in obs["actor"][ids_t, -2].tolist()],
                "last_action_maxdiff": la_diff,
            })
        for i in torch.nonzero(st.success & ~finished, as_tuple=False).flatten().tolist():
            if success_t[i] < 0:
                success_t[i] = round(t, 2)
        if bool(fresh.any()):
            for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
                final_stand_ok[i] = bool(m["stand_ok"][i])
                final_seat_contact[i] = bool(m["seat_contact"][i])
                final_left_seat[i] = bool(st.left_seat[i])
                final_stand_frames[i] = int(st.stand_frames[i])
                final_phase[i] = int(st.phase[i])
                final_pelvis_z[i] = round(float(m["pelvis_z"][i]), 4)
                final_t[i] = round(t, 2)
            for nm in tn:
                try:
                    v = tm.get_term(nm).bool() & fresh
                except Exception:
                    continue
                for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
                    if term_reason[i] == "running":
                        term_reason[i] = nm
                        term_time[i] = round(t, 2)
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
        finished = finished | fresh
    env.close()
    try:
        dummy_env.close()
    except Exception:
        pass

    per = []
    n_handed = n_rise = 0
    for i in range(n):
        reached = bool(handed[i])
        passed = bool(reached and success_t[i] > 0 and term_reason[i] in ("running", "time_out"))
        n_handed += int(reached)
        n_rise += int(passed)
        per.append({
            "env": i, "reached_handoff": reached, "handoff_t": handoff_t[i],
            "handoff_sit_ok": handoff_sit_ok[i],
            "success_s": success_t[i], "term_reason": term_reason[i],
            "term_time_s": term_time[i], "RISE_PASS": passed,
            "post_go_max_stand_ok_frames": int(post_stand_max[i]),
            "final_stand_ok": final_stand_ok[i],
            "final_seat_contact": final_seat_contact[i],
            "final_left_seat": final_left_seat[i],
            "final_stand_frames": final_stand_frames[i],
            "final_phase": final_phase[i],
            "final_pelvis_z": final_pelvis_z[i],
            "final_t": final_t[i],
        })
    ht = [e["handoff_t"] for e in per if e["reached_handoff"]]
    handed_per = [e for e in per if e["reached_handoff"]]
    _msf = [e["post_go_max_stand_ok_frames"] for e in handed_per]
    _msf_s = [round(v * dt, 3) for v in _msf]
    succ_verify = {
        "n_handed": len(handed_per),
        "final_stand_ok_count": sum(int(e["final_stand_ok"]) for e in handed_per),
        "final_stand_ok_rate": round(sum(int(e["final_stand_ok"]) for e in handed_per) / max(1, len(handed_per)), 4),
        "final_left_seat_count": sum(int(e["final_left_seat"]) for e in handed_per),
        "final_left_seat_rate": round(sum(int(e["final_left_seat"]) for e in handed_per) / max(1, len(handed_per)), 4),
        "final_seat_contact_false_count": sum(int(not e["final_seat_contact"]) for e in handed_per),
        "final_seat_contact_false_rate": round(sum(int(not e["final_seat_contact"]) for e in handed_per) / max(1, len(handed_per)), 4),
        "post_go_max_stand_ok_frames": {"min": int(min(_msf)) if _msf else None,
                                        "median": float(np.median(_msf)) if _msf else None,
                                        "max": int(max(_msf)) if _msf else None},
        "post_go_max_stand_ok_s": {"min": min(_msf_s) if _msf_s else None,
                                   "median": float(np.median(_msf_s)) if _msf_s else None,
                                   "max": max(_msf_s) if _msf_s else None},
        "stand_hold_requirement_s": 0.8,
        "post_go_max_stand_ok_frames_sorted": sorted(_msf),
    }
    reasons_handed = Counter(e["term_reason"] for e in per if e["reached_handoff"])
    reasons_not = Counter(e["term_reason"] for e in per if not e["reached_handoff"])
    # handoff check aggregates
    hchecks = {
        "n_events": sum(len(s["envs"]) for s in handoff_snaps),
        "all_go_sig_plus1": all(all(abs(v - 1.0) < 1e-6 for v in s["go_sig_obs"]) for s in handoff_snaps),
        "all_rise_u_zero": all(all(abs(v) < 1e-6 for v in s["rise_u_obs"]) for s in handoff_snaps),
        "all_phase_sit": all(all(v == 2 for v in s["phase"]) for s in handoff_snaps),
        "all_sit_achieved": all(all(s["sit_achieved"]) for s in handoff_snaps),
        "all_rise_frames_zero": all(all(v == 0 for v in s["rise_frames"]) for s in handoff_snaps),
        "all_sit_ok_at_handoff": all(all(s["sit_ok"]) for s in handoff_snaps),
        "max_last_action_diff": max((s["last_action_maxdiff"] for s in handoff_snaps), default=-1.0),
    }
    res = {
        "seed": seed, "episodes": n, "seq_s": SEQ_S, "episode_length_s": episode_length_s,
        "support_filter": bool(support_filter),
        "go_col_before": go_col_before, "riseu_col_before": riseu_col_before,
        "handoff_count": n_handed, "arrival_rate": round(n_handed / n, 3),
        "rise_pass_handed": n_rise,
        "rise_rate_of_handed": round(n_rise / max(1, n_handed), 3),
        "rise_rate_of_all": round(n_rise / n, 3),
        "handoff_t": {"min": min(ht) if ht else None,
                      "median": float(np.median(ht)) if ht else None,
                      "max": max(ht) if ht else None},
        "success_verification": succ_verify,
        "term_reasons_handed": dict(reasons_handed),
        "term_reasons_not_handed": dict(reasons_not),
        "handoff_checks": hchecks,
        "handoff_snaps": handoff_snaps[:5],
        "per_episode": per,
    }
    outp = out or f"eval_outputs/q13_fullchain_m399_to_m1245go_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[fullchain] %s" % json.dumps({k: v for k, v in res.items() if k not in ("per_episode", "handoff_snaps")}))

if __name__ == "__main__":
    tyro.cli(main)
