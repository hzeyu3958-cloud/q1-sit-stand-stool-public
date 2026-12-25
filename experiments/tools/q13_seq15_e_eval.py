"""seq15 continuity check for E checkpoints (实验结论 2026-12-24 13:04).

Protocol: go fires when the continuous sit_ok timer (st.long_sit_frames,
reset on any sit_ok loss) reaches 15 s; env backstop = 18 s. Backstop-triggered
episodes do NOT count as continuous 15 s.

Reports per episode: longest continuous sit_ok achieved (s), whether go came
from seq15 or the 18 s backstop, flicker count, death reasons, and the
strict pass rate under seq15 (wait gate + rise/stand to 30 s).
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

NEW_POOL = "logs/stage1a/seated_snapshots_sit030_v2.npz"
SEQ_S = 15.0
BACKSTOP_S = 18.0


def main(
    checkpoint: str,
    seed: int = 5,
    episodes: int = 64,
    episode_length_s: float = 30.0,
    settle_grace_s: float = 0.5,
    out: str = "",
):
    device = "cuda:0"
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    ev.apply_stage_defaults(cfg, "rise_a")
    d = ev._load_training_env_yaml(checkpoint, "") or {}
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
    cfg.wait_go_fixed_s = float(BACKSTOP_S)  # env's own go = 18 s backstop
    cfg.wait_go_pre_rise_frac = 0.0
    cfg.sit_rewards_stop_on_go = True
    _rs = cfg.events["reset_sit_stand"]
    _rs.params["init_seated"] = True
    _rs.params["preset_sit_hold"] = True
    _rs.params["seated_snapshot_file"] = NEW_POOL
    _rs.params["stand_snapshot_frac"] = 0.0
    import inspect as _insp
    _fp = _insp.signature(_rs.func).parameters if hasattr(_rs, "func") else {}
    for _k in ("seated_q_noise", "seated_qd_noise", "seated_vel_noise"):
        if _k in _fp:
            _rs.params[_k] = 0.0
    ev.sync_reward_weights(cfg); ev.sync_obs_extras(cfg)
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.num_envs = int(episodes)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for grp in cfg.observations.values():
        grp.enable_corruption = False

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_seq_e_tmp", device)
    runner.load(checkpoint)
    pol = runner.alg.get_policy(); pol.eval()
    st = get_state(env)
    n = int(episodes)
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    grace_frames = int(round(settle_grace_s / dt))
    seq_frames = int(round(SEQ_S / dt))
    backstop_frames = int(round(BACKSTOP_S / dt))

    obs, _ = wr.reset()
    finish = torch.zeros(n, dtype=torch.bool, device=env.device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    succ_t = [-1.0] * n
    go_t = [-1.0] * n
    go_by_seq = [False] * n
    cont_at_go = [False] * n
    sitok_first = [-1.0] * n
    n_flick = [0] * n
    last_flick_t = [-1.0] * n
    last_flick_why = [""] * n
    seat_left = [None] * n
    max_long = torch.zeros(n, device=env.device)
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])

    for step in range(steps):
        t = (step + 1) * dt
        with torch.no_grad():
            a = pol(obs)
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        fresh = dones & ~finish
        st = get_state(env)
        m = compute_metrics(env)
        alive = ~finish
        max_long = torch.maximum(max_long, torch.where(alive, st.long_sit_frames.float(), torch.zeros_like(max_long)))
        for i in torch.nonzero(st.success & ~finish, as_tuple=False).flatten().tolist():
            if succ_t[i] < 0:
                succ_t[i] = round(t, 2)
        # flicker bookkeeping (after settle grace)
        if step >= grace_frames:
            so = m["sit_ok"]
            for i in range(n):
                if finish[i]:
                    continue
                if sitok_first[i] < 0 and bool(so[i]):
                    sitok_first[i] = round(t, 2)
                if sitok_first[i] >= 0 and not bool(so[i]):
                    last_flick_t[i] = round(t, 2)
                    n_flick[i] += 1
                    why = []
                    if not bool(m["support_ok"][i]):
                        why.append("seat_contact" if not bool(m["seat_contact"][i]) else "support_ok")
                    if not bool(m["both_feet"][i]):
                        why.append("both_feet")
                    if not (float(m["torso_tilt"][i]) < float(getattr(cfg.thresholds, "sit_tilt_max", 9e9))):
                        why.append("tilt")
                    if not (float(m["dxy"][i]) < float(getattr(cfg.thresholds, "sit_xy_max", 9e9))):
                        why.append("dxy")
                    last_flick_why[i] = "+".join(why) or "unknown"
                if seat_left[i] is None and not bool(m["seat_contact"][i]):
                    seat_left[i] = round(t, 2)
        # sequential go: pre-fire st.go when continuous sit timer reaches 15 s
        ready = (~st.go) & (st.long_sit_frames >= seq_frames)
        if bool(ready.any()):
            ids = torch.nonzero(ready, as_tuple=False).flatten().tolist()
            st.go[torch.tensor(ids, device=env.device)] = True
            for i in ids:
                if go_t[i] < 0:
                    go_t[i] = round(t, 2)
                    go_by_seq[i] = True
                    cont_at_go[i] = True
        # 18 s backstop go (env's own st.go flip)
        bstop = (~finish) & st.go & (st.time_frames >= backstop_frames - 1)
        for i in torch.nonzero(bstop, as_tuple=False).flatten().tolist():
            if go_t[i] < 0:
                go_t[i] = round(t, 2)
                go_by_seq[i] = False
                cont_at_go[i] = bool(float(st.long_sit_frames[i]) * dt >= SEQ_S - 1e-6)
        if bool(fresh.any()):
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
        finish = finish | fresh
    env.close()

    per = []
    nseq = nwait = nbackstop = 0
    for i in range(n):
        died = term_reason[i] not in ("running", "time_out")
        gt = go_t[i]
        pre_go_death = died and (0 < term_time[i] <= (gt if gt > 0 else BACKSTOP_S))
        post_go_death = died and gt > 0 and term_time[i] > gt
        wait_ok = (gt > 0 and cont_at_go[i] and seat_left[i] is None and not pre_go_death)
        post_ok = succ_t[i] > 0 and term_reason[i] in ("running", "time_out") and not post_go_death
        passed = bool(wait_ok and post_ok)
        nseq += int(passed)
        nwait += int(wait_ok)
        nbackstop += int(gt > 0 and not go_by_seq[i])
        per.append({
            "env": i,
            "max_cont_sit_s": round(float(max_long[i].item()) * dt, 2),
            "sitok_first_s": sitok_first[i],
            "n_flickers": n_flick[i],
            "last_flicker_s": last_flick_t[i],
            "last_flicker_why": last_flick_why[i],
            "seat_left_s": seat_left[i],
            "go_s": gt,
            "go_by_seq": go_by_seq[i],
            "cont_at_go": cont_at_go[i],
            "success_s": succ_t[i],
            "term_reason": term_reason[i],
            "term_time_s": term_time[i],
            "pre_go_death": pre_go_death,
            "post_go_death": post_go_death,
            "wait_seq_pass": bool(wait_ok),
            "PASS_seq15": passed,
        })
    maxlist = [e["max_cont_sit_s"] for e in per]
    res = {
        "checkpoint": checkpoint,
        "seed": seed,
        "episodes": n,
        "protocol": "seq15: go when continuous sit_ok>=15s; backstop 18s; backstop not counted as full 15s",
        "strict_pass_seq15": nseq,
        "wait_seq_pass": nwait,
        "go_by_seq_count": n - nbackstop,
        "go_by_backstop_count": nbackstop,
        "episodes_max_cont_ge_15": int(sum(1 for x in maxlist if x >= 15.0 - 1e-6)),
        "max_cont_sit_s": {"min": min(maxlist), "median": float(np.median(maxlist)), "mean": round(float(np.mean(maxlist)), 2), "max": max(maxlist)},
        "flicker": {
            "episodes_with_flicker": int(sum(1 for e in per if e["n_flickers"] > 0)),
            "total_flickers": int(sum(e["n_flickers"] for e in per)),
            "last_flicker_within_3s": int(sum(1 for e in per if 0 < e["last_flicker_s"] <= 3.0)),
            "why_hist": dict(Counter([e["last_flicker_why"] for e in per if e["last_flicker_why"]])),
        },
        "term_reasons": dict(Counter(e["term_reason"] for e in per)),
        "per_episode": per,
    }
    outp = out or f"eval_outputs/q13_seq15_e_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=2, ensure_ascii=False))
    for e in per:
        print("  env%3d maxCont=%5.2f go=%5.2f(%s) seqPass=%s wait=%s succ=%-5s term=%-20s@%-5s flick=%d last@%5.2f %s"
              % (e["env"], e["max_cont_sit_s"], e["go_s"], "seq" if e["go_by_seq"] else "bst",
                 "P" if e["PASS_seq15"] else "F", "P" if e["wait_seq_pass"] else "F",
                 str(e["success_s"]), e["term_reason"], str(e["term_time_s"]),
                 e["n_flickers"], e["last_flicker_s"], e["last_flicker_why"]))


if __name__ == "__main__":
    tyro.cli(main)
