"""Reward accounting: good (model_1615) vs collapsed (model_1701) at T=9s.

Same spawn states (same seed, restored pool, zero spawn noise), same cfg.
Compares discounted post-go returns per reward term, failures included.
Also records success rate, death reasons, post-go alive steps, and checks
that per-term sum matches the env's returned reward.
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
from dataclasses import asdict
import evaluate_sit_stand as ev
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, compute_metrics

NEW_POOL = "logs/stage1a/seated_snapshots_sit030_v2.npz"
GOOD = "logs/rsl_rl/q1_sit_stand_stool/2026-12-24_11-57-02_s1a_Eh_r1/model_1615.pt"
BAD = "logs/rsl_rl/q1_sit_stand_stool/2026-12-24_12-14-08_s1a_Eh_r5/model_1701.pt"
WAIT_S = 9.0
N = 64
SEED = 5
GAMMA = 0.995


def build_cfg(checkpoint):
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
    # training reward weights
    for k, v in (d.get("reward_weights") or {}).items():
        try: setattr(cfg.reward_weights, k, float(v))
        except Exception: pass
    cfg.obs_extras = True
    cfg.wait_go_enabled = True
    cfg.wait_go_fixed_s = float(WAIT_S)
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
    cfg.episode_length_s = 30.0
    cfg.scene.num_envs = N
    cfg.auto_reset = False
    cfg.seed = SEED
    for grp in cfg.observations.values():
        grp.enable_corruption = False
    return cfg


def run(tag, checkpoint):
    device = "cuda:0"
    cfg = build_cfg(checkpoint)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_e_acct_tmp", device)
    runner.load(checkpoint)
    pol = runner.alg.get_policy(); pol.eval()
    rm = env.reward_manager
    terms = list(rm.active_terms)
    weights = {t: float(rm.cfg[t].weight) for t in terms}
    dt = float(env.step_dt)
    steps = int(round(30.0 / dt))
    obs, _ = wr.reset()
    init_q = env.scene["robot"].data.joint_pos.detach().cpu().clone()
    finished = torch.zeros(N, dtype=torch.bool, device=env.device)
    tnew = torch.ones(N, device=env.device)          # discount factor from go
    post_ret_disc = torch.zeros(N, len(terms), device=env.device)
    post_ret_undisc = torch.zeros(N, len(terms), device=env.device)
    post_steps = torch.zeros(N, device=env.device)
    success_t = [-1.0] * N
    reason = ["running"] * N
    term_time = [-1.0] * N
    rew_scale_err = 0.0
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    for step in range(steps):
        t = (step + 1) * dt
        with torch.no_grad():
            a = pol(obs)
        obs, rew, dones, _ = wr.step(a)
        sr = rm._step_reward.detach().clone()          # unscaled rate (raw*weight)
        st = get_state(env)
        active = st.go.bool() & ~finished
        if bool(active.any()):
            contrib = (sr * dt) * tnew.unsqueeze(1)
            post_ret_disc[active] += contrib[active]
            post_ret_undisc[active] += (sr * dt)[active]
            post_steps[active] += 1.0
            # sanity: env-returned reward vs per-term scaled sum
            rew_scale_err = max(rew_scale_err,
                                float((rew - (sr * dt).sum(1)).abs().max().item()))
        tnew = torch.where(st.go.bool() & ~finished, tnew * GAMMA, tnew)
        for i in torch.nonzero(st.success & ~finished, as_tuple=False).flatten().tolist():
            if success_t[i] < 0:
                success_t[i] = round(t, 2)
        dones = dones.bool()
        fresh = dones & ~finished
        if bool(fresh.any()):
            for nm in tn:
                try:
                    v = tm.get_term(nm).bool() & fresh
                except Exception:
                    continue
                for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
                    if reason[i] == "running":
                        reason[i] = nm
                        term_time[i] = round(t, 2)
        finished = finished | fresh
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
    env.close()

    # aggregate (all episodes including failures)
    mean_disc = post_ret_disc.mean(0).detach().cpu().numpy()
    mean_undisc = post_ret_undisc.mean(0).detach().cpu().numpy()
    nsucc = sum(1 for i in range(N) if success_t[i] > 0 and reason[i] in ("running", "time_out"))
    rows = []
    for j, tname in enumerate(terms):
        rows.append((tname, weights[tname], float(mean_undisc[j]), float(mean_disc[j])))
    rows.sort(key=lambda r: r[3])
    return {
        "tag": tag,
        "checkpoint": checkpoint,
        "success": nsucc,
        "term_reasons": dict(Counter(reason)),
        "mean_post_steps": float(post_steps.mean().item()),
        "mean_total_disc_post_go": float(post_ret_disc.sum(1).mean().item()),
        "mean_total_undisc_post_go": float(post_ret_undisc.sum(1).mean().item()),
        "terms": {r[0]: {"weight": r[1], "mean_undisc": round(r[2], 4), "mean_disc": round(r[3], 4)} for r in rows},
        "rew_scale_err": rew_scale_err,
    }, init_q


def main():
    res = {}
    inits = {}
    for tag, ck in (("good_1615", GOOD), ("collapsed_1701", BAD)):
        r, q = run(tag, ck)
        res[tag] = r
        inits[tag] = q
    dq = float((inits["good_1615"] - inits["collapsed_1701"]).abs().max().item())
    print("spawn_init_qpos_maxdiff = %.6f" % dq)
    for tag in ("good_1615", "collapsed_1701"):
        r = res[tag]
        print("\n=== %s success=%d/%d reasons=%s post_steps=%.1f disc_total=%.3f undisc_total=%.3f rew_scale_err=%.5f ===" % (
            tag, r["success"], N, r["term_reasons"], r["mean_post_steps"],
            r["mean_total_disc_post_go"], r["mean_total_undisc_post_go"], r["rew_scale_err"]))
        for nm, v in r["terms"].items():
            if abs(v["mean_disc"]) > 1e-5 or abs(v["weight"]) > 0:
                print("  %-26s w=%+7.4f  disc=%+9.3f  undisc=%+9.3f" % (nm, v["weight"], v["mean_disc"], v["mean_undisc"]))
    Path("eval_outputs/q13_reward_acct_1615_vs_1701.json").write_text(
        json.dumps({"wait_s": WAIT_S, "seed": SEED, "n": N, "gamma": GAMMA,
                    "spawn_init_qpos_maxdiff": dq, "results": res}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print("\nWROTE eval_outputs/q13_reward_acct_1615_vs_1701.json")


if __name__ == "__main__":
    main()
