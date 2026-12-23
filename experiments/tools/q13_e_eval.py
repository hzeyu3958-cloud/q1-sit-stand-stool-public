"""E mid-check eval (记录 E spec): E checkpoint from the NEW 0.30 pool
(restored state) with wait_go fixed at `wait_s` seconds (training-aligned),
pre-rise frac 0, then rise+stand to 30 s.

Reports:
  wait_pass : reached go alive (no termination before go), fraction
  rise_pass : success after go and no termination, to 30 s (strict rise+stand)
  both      : wait_pass & rise_pass (strict full chain for this wait_s)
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


def main(
    checkpoint: str,
    wait_s: float = 1.0,
    seed: int = 5,
    episodes: int = 64,
    episode_length_s: float = 30.0,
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
    cfg.wait_go_fixed_s = float(wait_s)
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
                                 "eval_outputs/_e_eval_tmp", device)
    runner.load(checkpoint)
    pol = runner.alg.get_policy(); pol.eval()
    st = get_state(env)
    n = episodes
    dt = float(env.step_dt)
    obs, _ = wr.reset()
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    go_fired = [False] * n
    wait_dead = [False] * n
    succ = [-1.0] * n
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    steps = int(round(episode_length_s / dt))
    for k in range(steps):
        t = (k + 1) * dt
        with torch.no_grad():
            a = pol(obs)
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        fresh = dones & ~finished
        st = get_state(env)
        for i in torch.nonzero(st.success & ~finished, as_tuple=False).flatten().tolist():
            if succ[i] < 0:
                succ[i] = round(t, 2)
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
        finished = finished | fresh
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
    env.close()
    per = []
    nw = nr = nb = 0
    for i in range(n):
        died = term_reason[i] not in ("running", "time_out")
        wt = died and term_time[i] <= wait_s + 1e-6
        wp = not wt
        rp = bool(succ[i] > 0 and term_reason[i] in ("running", "time_out"))
        both = bool(wp and rp)
        nw += wp; nr += rp; nb += both
        per.append({"env": i, "wait_pass": wp, "rise_pass": rp, "both": both,
                    "success_s": succ[i], "term_reason": term_reason[i], "term_time_s": term_time[i]})
    res = {"checkpoint": checkpoint, "wait_s": wait_s, "seed": seed, "episodes": n,
           "wait_pass": nw, "wait_rate": round(nw / n, 3),
           "rise_pass": nr, "rise_rate": round(nr / n, 3),
           "both": nb, "both_rate": round(nb / n, 3),
           "term_reasons": dict(Counter([e["term_reason"] for e in per]))}
    outp = out or f"eval_outputs/q13_E_eval_w{wait_s:g}_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps({**res, "per_episode": per}, indent=2), encoding="utf-8")
    print("[E_eval] " + json.dumps(res))


if __name__ == "__main__":
    tyro.cli(main)
