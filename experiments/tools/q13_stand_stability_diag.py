"""Zero-training diagnostic 1: post-rise stand_ok stability for model_1314.

Runs the filtered seq15 full-chain (m399 sit -> handoff -> model_1314) on
seed5 64 episodes and records, after handoff:
  - stand_ok frame fraction (post-go and inside PHASE_STAND_FINAL)
  - failure reason breakdown of each sub-condition
  - consecutive stand_ok-break length distribution, per cause
  - per-episode max continuous stand_ok
"""
import sys, os, json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
sys.path.insert(0, REPO + "/experiments/tools")
os.chdir(REPO)

import tyro
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, compute_metrics, robot_weight, PHASE_STAND_FINAL
from q13_fullchain_baseline import build_cfg, load_m399_policy, SEQ_S

CK1314 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-25_13-27-32_s1a_DP1b/model_1314.pt"


def main(seed: int = 5, episodes: int = 64, episode_length_s: float = 30.0,
         rise_ckpt: str = CK1314, out: str = "eval_outputs/q13_stand_stability_diag.json"):
    device = "cuda:0"
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    n = int(episodes)
    cfg = build_cfg(n, seed, episode_length_s)
    p1, dummy_env, dummy_wr, _r1 = load_m399_policy(device)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner2 = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                  "eval_outputs/_stab_r2", device)
    runner2.load(rise_ckpt)
    p2 = runner2.alg.get_policy(); p2.eval()

    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False
    st.go_frames[:] = 10 ** 9
    st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()

    th = cfg.thresholds
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    seq_frames = int(round(SEQ_S / dt))
    handed = torch.zeros(n, dtype=torch.bool, device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    success_t = [-1.0] * n
    term_reason = ["running"] * n
    final_stand_ok = [False] * n
    final_left_seat = [False] * n

    # per-env frame logs (lists of tuples/dicts)
    frames_log = [[] for _ in range(n)]  # entries: (phase, stand_ok, fail_cause, all_fail_mask, t)
    fail_names = ["seat_free", "both_feet", "tilt", "height", "forb_torso", "forb_leg", "foot_load"]
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    handed_t = [-1.0] * n
    success_frame_idx = [-1] * n
    frame_idx_global = 0

    for k in range(steps):
        t = (k + 1) * dt
        with torch.no_grad():
            a1 = p1({"actor": obs["actor"][:, :94]})
            a2 = p2(obs)
        a = torch.where(handed.unsqueeze(1), a2, a1)
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        fresh = dones & ~finished
        st = get_state(env)
        m = compute_metrics(env)
        cand = (~handed) & (~finished) & (st.long_sit_frames >= seq_frames)
        ids_t = torch.nonzero(cand, as_tuple=False).flatten()
        if ids_t.numel() > 0:
            handed[ids_t] = True
            st.go[ids_t] = True
            st.rise_frames[ids_t] = 0
            for i in ids_t.tolist():
                handed_t[i] = round(t, 2)
            env.observation_manager._obs_buffer = None
            obs = wr.get_observations()
            # re-fetch metrics/state after obs refresh? state same; metrics same frame
        # record per-env frame state for active (handed) envs
        W = torch.clamp(robot_weight(env), min=1.0)
        seat_free = ~m["seat_contact"].bool()
        both_feet = m["both_feet"].bool()
        tilt_ok = m["torso_tilt"] < float(th.stand_tilt_max)
        height_ok = m["pelvis_z"] >= float(th.stand_height - th.stand_height_tol)
        forb_t = ~m["forbidden_torso_contact"].bool()
        forb_l = ~m["forbidden_leg_contact"].bool()
        fl_min = float(getattr(th, "stand_foot_load_min", 0.0))
        foot_load_ok = (m["left_foot_force"] >= fl_min * W) & (m["right_foot_force"] >= fl_min * W)
        ok = m["stand_ok"].bool()
        # priority-based single cause label (only when not ok)
        cause_list = []
        for i in range(n):
            if not bool(handed[i]) or bool(finished[i]):
                cause_list.append("")
                continue
            if bool(ok[i]):
                cause_list.append("ok")
            else:
                if not bool(tilt_ok[i]):
                    cause_list.append("tilt")
                elif not bool(both_feet[i]):
                    cause_list.append("foot_lift")
                elif not bool(height_ok[i]):
                    cause_list.append("height")
                elif not bool(seat_free[i]):
                    cause_list.append("seat_contact")
                elif not bool(forb_t[i]) or not bool(forb_l[i]):
                    cause_list.append("forbidden")
                elif not bool(foot_load_ok[i]):
                    cause_list.append("foot_load_only")
                else:
                    cause_list.append("other")
        for i in range(n):
            if not bool(handed[i]) or bool(finished[i]):
                continue
            mask = (not bool(seat_free[i]), not bool(both_feet[i]), not bool(tilt_ok[i]),
                    not bool(height_ok[i]), not bool(forb_t[i]), not bool(forb_l[i]),
                    not bool(foot_load_ok[i]))
            frames_log[i].append({
                "t": round(t, 2), "phase": int(st.phase[i]), "ok": bool(ok[i]),
                "cause": cause_list[i], "fails": mask,
                "success": bool(st.success[i]),
                "tilt": round(float(m["torso_tilt"][i]), 4),
                "pz": round(float(m["pelvis_z"][i]), 4),
                "lf": round(float(m["left_foot_force"][i] / W[i]), 4),
                "rf": round(float(m["right_foot_force"][i] / W[i]), 4),
            })
            if success_frame_idx[i] < 0 and bool(st.success[i]):
                success_frame_idx[i] = len(frames_log[i]) - 1
        for i in torch.nonzero(st.success & ~finished, as_tuple=False).flatten().tolist():
            if success_t[i] < 0:
                success_t[i] = round(t, 2)
        if bool(fresh.any()):
            for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
                final_stand_ok[i] = bool(ok[i])
                final_left_seat[i] = bool(st.left_seat[i])
            for nm in tn:
                try:
                    v = tm.get_term(nm).bool() & fresh
                except Exception:
                    continue
                for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
                    if term_reason[i] == "running":
                        term_reason[i] = nm
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
        finished = finished | fresh
    env.close()
    try:
        dummy_env.close()
    except Exception:
        pass

    # aggregate
    per = []
    all_post = 0
    all_post_ok = 0
    all_final = 0
    all_final_ok = 0
    all_succ = 0
    all_succ_ok = 0
    fail_counts = Counter()
    cause_breaks = defaultdict(list)  # cause -> break lengths (in PHASE_STAND_FINAL)
    cause_break_eps = Counter()
    total_breaks = 0
    break_len_all = []
    max_runs = []
    final_stand_ok_rate_phase4 = []
    post_go_ok_rate = []
    p4_tilt_max = []
    p4_pz_min = []
    p4_pz_max = []
    p4_minfoot_p10 = []
    p4_footload_fail_vals = []
    for i in range(n):
        fl = frames_log[i]
        if not fl:
            continue
        ok_seq = [f["ok"] for f in fl]
        max_runs.append(max((sum(1 for _ in g) for k, g in __import__("itertools").groupby(ok_seq) if k), default=0))
        post_ok = sum(ok_seq)
        all_post += len(fl); all_post_ok += post_ok
        post_go_ok_rate.append(post_ok / len(fl))
        # phase 4 frames
        p4 = [f for f in fl if f["phase"] == PHASE_STAND_FINAL]
        if p4:
            p4ok = sum(1 for f in p4 if f["ok"])
            all_final += len(p4); all_final_ok += p4ok
            final_stand_ok_rate_phase4.append(p4ok / len(p4))
            p4_tilt_max.append(max(f["tilt"] for f in p4))
            p4_pz_min.append(min(f["pz"] for f in p4))
            p4_pz_max.append(max(f["pz"] for f in p4))
            p4_minfoot_p10.append(float(np.percentile([min(f["lf"], f["rf"]) for f in p4], 10)))
            for f in p4:
                if f["cause"] == "foot_load_only":
                    p4_footload_fail_vals.append(min(f["lf"], f["rf"]))
        # after success
        si = success_frame_idx[i]
        if si >= 0:
            aft = fl[si:]
            all_succ += len(aft); all_succ_ok += sum(1 for f in aft if f["ok"])
        # fail counts over all post-go frames (only handed frames)
        for f in fl:
            for nm, bad in zip(fail_names, f["fails"]):
                if bad:
                    fail_counts[nm] += 1
        # breaks inside phase 4: consecutive non-ok runs, cause = majority/first frame cause
        run = []
        run_start = None
        for idx, f in enumerate(p4):
            if not f["ok"]:
                if not run:
                    run_start = idx
                run.append(f)
            else:
                if run:
                    L = len(run)
                    total_breaks += 1
                    break_len_all.append(L)
                    cs = Counter(x["cause"] for x in run)
                    main_cause = cs.most_common(1)[0][0]
                    cause_breaks[main_cause].append(L)
                    cause_break_eps[main_cause] += 1
                    run = []
        if run:
            L = len(run); total_breaks += 1; break_len_all.append(L)
            cs = Counter(x["cause"] for x in run)
            main_cause = cs.most_common(1)[0][0]
            cause_breaks[main_cause].append(L); cause_break_eps[main_cause] += 1
        per.append({
            "env": i, "handoff_t": handed_t[i], "success_t": success_t[i],
            "term_reason": term_reason[i],
            "post_go_frames": len(fl), "post_go_stand_ok_frames": post_ok,
            "post_go_stand_ok_rate": round(post_ok / max(1, len(fl)), 4),
            "phase4_frames": len(p4), "phase4_stand_ok_rate": round(sum(1 for f in p4 if f["ok"]) / max(1, len(p4)), 4),
            "max_stand_ok_frames": max_runs[-1],
            "final_stand_ok": final_stand_ok[i],
            "final_left_seat": final_left_seat[i],
        })
    def stats(v):
        if not v:
            return None
        return {"min": float(min(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(max(v)), "mean": float(np.mean(v))}
    res = {
        "seed": seed, "episodes": n, "checkpoint": rise_ckpt,
        "post_go_stand_ok_rate_overall": round(all_post_ok / max(1, all_post), 4),
        "phase4_stand_ok_rate_overall": round(all_final_ok / max(1, all_final), 4),
        "post_success_stand_ok_rate_overall": round(all_succ_ok / max(1, all_succ), 4),
        "post_go_stand_ok_rate_per_episode": stats(post_go_ok_rate),
        "phase4_stand_ok_rate_per_episode": stats(final_stand_ok_rate_phase4),
        "max_stand_ok_frames_per_episode": stats(max_runs),
        "max_stand_ok_s_per_episode": {k: round(v * dt, 3) for k, v in stats(max_runs).items()},
        "post_go_frame_total": all_post,
        "phase4_frame_total": all_final,
        "post_go_fail_counts": dict(fail_counts),
        "phase4_break_total": total_breaks,
        "phase4_break_len_frames": stats(break_len_all),
        "phase4_break_len_s": {k: round(v * dt, 3) for k, v in stats(break_len_all).items()} if break_len_all else None,
        "phase4_breaks_by_cause": {
            k: {"n_breaks": len(v), "len_frames": stats(v),
                "len_s": {kk: round(vv * dt, 3) for kk, vv in stats(v).items()}}
            for k, v in sorted(cause_breaks.items())
        },
        "phase4_break_counts_by_len": dict(Counter(break_len_all)),
        "phase4_torso_tilt_max_per_episode": stats(p4_tilt_max),
        "phase4_pelvis_z_min_per_episode": stats(p4_pz_min),
        "phase4_pelvis_z_max_per_episode": stats(p4_pz_max),
        "phase4_min_foot_load_p10_per_episode": stats(p4_minfoot_p10),
        "phase4_footload_fail_min_foot_load": stats(p4_footload_fail_vals),
        "per_episode": per,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[stab]", json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=2))


if __name__ == "__main__":
    tyro.cli(main)
