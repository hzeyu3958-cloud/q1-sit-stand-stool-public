"""Flicker diagnostic for m399 sitting (实验结论 2026-12-24 18:29).

m399 standing start -> sits in real time (fullchain cfg: 0.30 stool, 96-dim env,
m399 policy reads first 94 dims).  No handoff.  Records per-step sit_ok and its
sub-conditions for every env, then reports:
  - how many sit_ok breaks (True -> False transitions after first True) per env
  - which sub-condition(s) fail at the break frame, and break durations
  - whether the pose actually moved during the break (pelvis displacement)
  - arrival (max consecutive sit_ok >= 15 s)
  - contact-buffer usage (nacon / naconmax / ncollision) per step
Runs for a given num_envs (e.g. 20 vs 64) to test batch dependence.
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
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from sit_stand.mdp.state import get_state, compute_metrics
from experiments.tools.q13_fullchain_baseline import build_cfg, load_m399_policy


def run(n: int, seed: int = 5, episode_length_s: float = 30.0, out: str = ""):
    device = "cuda:0"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = build_cfg(n, seed, episode_length_s)
    th = cfg.thresholds
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    p1, d_env, _, _ = load_m399_policy(device)
    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False
    st.go_frames[:] = 10 ** 9
    st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()

    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    wd = env.sim.wp_data
    naconmax = int(wd.naconmax)

    # record tensors (CPU by writing into numpy directly)
    R = {k: np.zeros((steps, n), dtype=np.float32) for k in (
        "sit_ok", "seat_contact", "support_frac", "both_feet", "torso_tilt", "dxy",
        "seat_penetration", "support_ok", "pelvis_x", "pelvis_y", "pelvis_z",
    )}
    dead_step = np.full((n,), steps, dtype=np.int64)
    nacon = np.zeros(steps, dtype=np.int64)
    ncoll = np.zeros(steps, dtype=np.int64)
    done = torch.zeros(n, dtype=torch.bool, device=device)

    for k in range(steps):
        with torch.no_grad():
            a1 = p1({"actor": obs["actor"][:, :94]})
        obs, rew, dones, _ = wr.step(a1)
        m = compute_metrics(env)
        sit = m["sit_ok"].bool() & ~done
        R["sit_ok"][k] = sit.float().cpu().numpy()
        R["seat_contact"][k] = m["seat_contact"].float().cpu().numpy()
        R["support_frac"][k] = m["support_frac"].float().cpu().numpy()
        R["both_feet"][k] = m["both_feet"].float().cpu().numpy()
        R["torso_tilt"][k] = m["torso_tilt"].float().cpu().numpy()
        R["dxy"][k] = m["dxy"].float().cpu().numpy()
        R["seat_penetration"][k] = m["seat_penetration"].float().cpu().numpy()
        R["support_ok"][k] = m["support_ok"].float().cpu().numpy()
        pl = m["pelvis_pos"].float().cpu().numpy()
        R["pelvis_x"][k] = pl[:, 0]; R["pelvis_y"][k] = pl[:, 1]; R["pelvis_z"][k] = pl[:, 2]
        try:
            nacon[k] = int(wd.nacon.numpy()[0])
            ncoll[k] = int(wd.ncollision.numpy()[0])
        except Exception:
            nacon[k] = -1; ncoll[k] = -1
        dones = dones.bool()
        if bool(dones.any()):
            ids = torch.nonzero(dones, as_tuple=False).flatten()
            for i in ids.tolist():
                dead_step[i] = k
            done = done | dones
            env.reset(env_ids=ids)
            obs = wr.get_observations()
    env.close()
    try:
        d_env.close()
    except Exception:
        pass

    th_tilt = float(th.sit_tilt_max)
    th_dxy = float(th.sit_xy_max)
    th_sf = float(th.support_frac_min)
    th_pen = float(th.max_seat_penetration)
    seq_frames = int(round(15.0 / dt))

    per_env = []
    cause_counter = Counter()
    dur_hist = Counter()
    combined_counter = Counter()
    max_long_list = []
    for i in range(n):
        L = int(dead_step[i])
        sit = R["sit_ok"][:L, i] > 0.5
        idx = np.where(sit)[0]
        if len(idx) == 0:
            per_env.append({"env": i, "alive_frames": L, "first_sit_ok_s": None,
                            "max_consec_s": 0.0, "n_breaks": 0, "arrived": False,
                            "breaks": []})
            max_long_list.append(0.0)
            continue
        first = int(idx[0])
        # max consecutive true
        max_run = 0; run_len = 0; runs = []
        for v in sit[first:L]:
            if v:
                run_len += 1
            elif run_len > 0:
                runs.append(run_len); max_run = max(max_run, run_len); run_len = 0
        if run_len > 0:
            runs.append(run_len); max_run = max(max_run, run_len)
        max_long_list.append(max_run * dt)
        # breaks: True -> False transitions after first True
        breaks = []
        t = first + 1
        while t < L:
            if sit[t - 1] and not sit[t]:
                b0 = t
                b1 = t
                while b1 < L and not sit[b1]:
                    b1 += 1
                dur = b1 - b0
                dur_hist[dur] += 1
                # sub-condition at break frame b0
                sc = bool(R["seat_contact"][b0, i] > 0.5)
                sf = float(R["support_frac"][b0, i])
                bf = bool(R["both_feet"][b0, i] > 0.5)
                tl = float(R["torso_tilt"][b0, i])
                dx = float(R["dxy"][b0, i])
                pen = float(R["seat_penetration"][b0, i])
                bad = []
                if not sc: bad.append("seat_contact")
                if sf < th_sf: bad.append("support_frac")
                if not bf: bad.append("both_feet")
                if tl >= th_tilt: bad.append("tilt")
                if dx >= th_dxy: bad.append("dxy")
                if pen > th_pen: bad.append("penetration")
                for c in bad:
                    cause_counter[c] += 1
                combined_counter["+".join(bad) if bad else "unknown"] += 1
                # pose motion during the break (max pelvis displacement from break frame)
                px = R["pelvis_x"][b0:b1, i]; py = R["pelvis_y"][b0:b1, i]
                disp = float(np.sqrt((px - R["pelvis_x"][b0, i]) ** 2 + (py - R["pelvis_y"][b0, i]) ** 2).max()) if dur > 0 else 0.0
                breaks.append({"t": round(b0 * dt, 2), "dur_frames": int(dur), "dur_s": round(dur * dt, 2),
                               "cause": "+".join(bad) if bad else "unknown",
                               "seat_contact": sc, "support_frac": round(sf, 3), "both_feet": bf,
                               "torso_tilt": round(tl, 4), "dxy": round(dx, 4),
                               "penetration": round(pen, 4), "pelvis_disp_m": round(disp, 4),
                               "recovered": bool(b1 < L and sit[b1])})
                t = b1
            else:
                t += 1
        per_env.append({"env": i, "alive_frames": L, "first_sit_ok_s": round(first * dt, 2),
                        "max_consec_s": round(max_run * dt, 2), "n_breaks": len(breaks),
                        "arrived": bool(max_run >= seq_frames), "breaks": breaks})

    arrived = sum(1 for e in per_env if e["arrived"])
    n_breaks_total = sum(e["n_breaks"] for e in per_env)
    all_breaks = [b for e in per_env for b in e["breaks"]]
    dur_frames_all = [b["dur_frames"] for b in all_breaks]
    disp_all = [b["pelvis_disp_m"] for b in all_breaks]
    summary = {
        "n_envs": n, "seed": seed, "steps": steps, "dt": dt,
        "thresholds": {"sit_tilt_max": th_tilt, "sit_xy_max": th_dxy,
                       "support_frac_min": th_sf, "max_seat_penetration": th_pen},
        "arrived": arrived, "arrival_rate": round(arrived / n, 3),
        "max_consec_s": {"min": round(min(max_long_list), 2), "median": round(float(np.median(max_long_list)), 2),
                         "mean": round(float(np.mean(max_long_list)), 2), "max": round(max(max_long_list), 2)},
        "n_breaks_total": n_breaks_total,
        "breaks_per_env": {"mean": round(n_breaks_total / n, 2),
                           "median": float(np.median([e["n_breaks"] for e in per_env]))},
        "breaks_dur_frames_hist": dict(sorted(dur_hist.items())),
        "breaks_dur_s": {"median": round(float(np.median(dur_frames_all)) * dt, 2) if dur_frames_all else None,
                         "p90": round(float(np.percentile(dur_frames_all, 90)) * dt, 2) if dur_frames_all else None},
        "cause_counts": dict(cause_counter),
        "cause_combo_top": combined_counter.most_common(12),
        "pelvis_disp_during_break_m": {
            "median": round(float(np.median(disp_all)), 4) if disp_all else None,
            "p90": round(float(np.percentile(disp_all, 90)), 4) if disp_all else None,
            "max": round(float(np.max(disp_all)), 4) if disp_all else None,
        },
        "nacon": {"max": int(nacon.max()), "mean": round(float(nacon.mean()), 1), "naconmax": naconmax,
                  "ever_overflow": bool((nacon >= naconmax).any())},
        "ncollision": {"max": int(ncoll.max()), "mean": round(float(ncoll.mean()), 1)},
        "env_id_vs_maxlong": [[i, round(x, 2)] for i, x in enumerate(max_long_list)],
        "term_step_examples": [int(x) for x in np.where(dead_step < steps)[0][:10]],
    }
    res = {"summary": summary, "per_env": per_env}
    outp = out or f"eval_outputs/q13_flicker_diag_n{n}_s{seed}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(res, indent=2), encoding="utf-8")
    s2 = dict(summary); s2.pop("env_id_vs_maxlong", None)
    print("[flicker] %s" % json.dumps(s2))


if __name__ == "__main__":
    tyro.cli(run)
