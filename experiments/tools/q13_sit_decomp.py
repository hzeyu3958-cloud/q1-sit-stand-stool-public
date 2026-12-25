"""Zero-training diagnostic 2: decompose sit_ok sub-conditions for
stool_dx=-0.02 m and stool_z=+0.01 m (m399 live sitting, 30 s, n=20).

Configs use fixed friction 0.65 and fixed lag 3 (same as the disturbance
sweep rows that gave arrival 0/20).
"""
import sys, os, json
from pathlib import Path
from collections import Counter
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
sys.path.insert(0, REPO + "/experiments/tools")
os.chdir(REPO)

import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from sit_stand.mdp.state import get_state, compute_metrics, PHASE_SIT
from q13_fullchain_baseline import build_cfg, load_m399_policy
from q13_batch_probe import fix_lag


def run_cfg(env, wr, p1, n, seed, name):
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False
    st.go_frames[:] = 10 ** 9
    st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()
    th = env.cfg.thresholds
    dt = float(env.step_dt)
    steps = int(round(30.0 / dt))
    # accumulators
    rec = [dict(phase=Counter(), seat=0, support_ok=0, both_feet=0, tilt_ok=0, dxy_ok=0,
                sit_ok=0, n=0, dxy_seat=[], sf_seat=[], tilt_seat=[], max_long=0,
                max_run=0, term="time_out") for _ in range(n)]
    run = [0] * n
    max_run = [0] * n
    max_long = [0] * n
    term_reason = ["running"] * n
    finished = [False] * n
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    for k in range(steps):
        with torch.no_grad():
            a1 = p1({"actor": obs["actor"][:, :94]})
        obs, rew, dones, _ = wr.step(a1)
        dones = dones.bool()
        st = get_state(env)
        m = compute_metrics(env)
        for nm in tn:
            try:
                v = tm.get_term(nm).bool() & dones
                for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
                    if term_reason[i] == "running":
                        term_reason[i] = nm
            except Exception:
                pass
        for i in range(n):
            if finished[i]:
                continue
            r = rec[i]
            r["n"] += 1
            r["phase"][int(st.phase[i])] += 1
            seat = bool(m["seat_contact"][i])
            sok = bool(m["support_ok"][i])
            feet = bool(m["both_feet"][i])
            tok = bool(m["torso_tilt"][i] < float(th.sit_tilt_max))
            dok = bool(m["dxy"][i] < float(th.sit_xy_max))
            sit = bool(m["sit_ok"][i])
            if seat:
                r["seat"] += 1
                r["dxy_seat"].append(float(m["dxy"][i]))
                r["sf_seat"].append(float(m["support_frac"][i]))
                r["tilt_seat"].append(float(m["torso_tilt"][i]))
            r["support_ok"] += int(sok)
            r["both_feet"] += int(feet)
            r["tilt_ok"] += int(tok)
            r["dxy_ok"] += int(dok)
            r["sit_ok"] += int(sit)
            lf = int(st.long_sit_frames[i])
            if lf > max_long[i]:
                max_long[i] = lf
            if sit:
                run[i] += 1
                if run[i] > max_run[i]:
                    max_run[i] = run[i]
            else:
                run[i] = 0
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
            for i in torch.nonzero(dones, as_tuple=False).flatten().tolist():
                finished[i] = True
    per = []
    for i in range(n):
        r = rec[i]
        ds = np.array(r["dxy_seat"]) if r["dxy_seat"] else np.array([np.nan])
        sf = np.array(r["sf_seat"]) if r["sf_seat"] else np.array([np.nan])
        tl = np.array(r["tilt_seat"]) if r["tilt_seat"] else np.array([np.nan])
        per.append({
            "env": i, "term": term_reason[i], "n": r["n"],
            "phase_counts": dict(r["phase"]),
            "seat_contact_frac": round(r["seat"] / max(1, r["n"]), 3),
            "support_ok_frac": round(r["support_ok"] / max(1, r["n"]), 3),
            "both_feet_frac": round(r["both_feet"] / max(1, r["n"]), 3),
            "tilt_ok_frac": round(r["tilt_ok"] / max(1, r["n"]), 3),
            "dxy_ok_frac": round(r["dxy_ok"] / max(1, r["n"]), 3),
            "sit_ok_frac": round(r["sit_ok"] / max(1, r["n"]), 3),
            "max_long_sit_s": round(max_long[i] * dt, 2),
            "max_consecutive_sit_ok_s": round(max_run[i] * dt, 2),
            "dxy_seat_median": round(float(np.nanmedian(ds)), 4),
            "dxy_seat_p10": round(float(np.nanpercentile(ds, 10)), 4),
            "dxy_seat_p90": round(float(np.nanpercentile(ds, 90)), 4),
            "dxy_seat_max": round(float(np.nanmax(ds)), 4),
            "dxy_over_limit_frac_seated": round(float(np.mean(ds >= float(th.sit_xy_max))), 3) if r["dxy_seat"] else None,
            "sf_seat_median": round(float(np.nanmedian(sf)), 4),
            "sf_seat_p10": round(float(np.nanpercentile(sf, 10)), 4),
            "tilt_seat_median": round(float(np.nanmedian(tl)), 4),
        })
    # aggregate
    def agg(key):
        vals = [p[key] for p in per if isinstance(p[key], (int, float))]
        return {"min": min(vals), "median": float(np.median(vals)), "max": max(vals)} if vals else None
    summary = {
        "config": name, "episodes": n, "seed": seed,
        "terminations": dict(Counter(term_reason)),
        "max_long_sit_s": agg("max_long_sit_s"),
        "max_consecutive_sit_ok_s": agg("max_consecutive_sit_ok_s"),
        "sit_ok_frac": agg("sit_ok_frac"),
        "seat_contact_frac": agg("seat_contact_frac"),
        "support_ok_frac": agg("support_ok_frac"),
        "dxy_ok_frac": agg("dxy_ok_frac"),
        "dxy_seat_median": agg("dxy_seat_median"),
        "dxy_over_limit_frac_seated": agg("dxy_over_limit_frac_seated"),
        "sf_seat_median": agg("sf_seat_median"),
        "per_episode": per,
    }
    print("[sitdecomp] %s %s" % (name, json.dumps({k: v for k, v in summary.items() if k != "per_episode"})), flush=True)
    return summary


def main(seed: int = 5, episodes: int = 20,
         out: str = "eval_outputs/q13_sit_decomp.json"):
    device = "cuda:0"
    n = int(episodes)
    p1, dummy_env, dummy_wr, _r1 = load_m399_policy(device)
    cfg = build_cfg(n, seed, 30.0)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    fix_lag(env, 3)
    rc = env.event_manager.get_term_cfg("reset_sit_stand")
    fc = env.event_manager.get_term_cfg("seat_friction")
    configs = [
        ("nominal_fixedlag3", dict(dx=0.0, dz=0.0, fr=0.65)),
        ("stool_dx_-0.02", dict(dx=-0.02, dz=0.0, fr=0.65)),
        ("stool_z_+0.01", dict(dx=0.0, dz=0.01, fr=0.65)),
    ]
    results = {}
    for name, kw in configs:
        rc.params["stool_dx"] = (kw["dx"], kw["dx"])
        rc.params["stool_dy"] = (0.0, 0.0)
        rc.params["stool_z"] = (kw["dz"], kw["dz"])
        fc.params["ranges"] = (kw["fr"], kw["fr"])
        results[name] = run_cfg(env, wr, p1, n, seed, name)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"seed": seed, "episodes": n, "results": results}, indent=2), encoding="utf-8")
    env.close()
    try:
        dummy_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    tyro.cli(main)
