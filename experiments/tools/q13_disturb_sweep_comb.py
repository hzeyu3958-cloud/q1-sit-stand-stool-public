"""Combined-model disturbance sweep: one env holds 2*n envs, first half uses
iter60 policy and second half uses iter70 policy after handoff, so both models
are evaluated in a single 1500-step pass per disturbance row.

Reuses the same row definitions as q13_disturb_sweep.py; supports
--rows-sel and --shard/--num-shards and writes partial results per row.
"""
import sys, os, json, time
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
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, compute_metrics
import sit_stand.mdp.state as _stmod
from q13_fullchain_baseline import load_m399_policy, SEQ_S
from q13_batch_probe import fix_lag
from q13_disturb_sweep import make_cfg, CK_A, CK_B


def run_eval_both(env, wr, p1, pA, pB, n_half, seed):
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    n2 = 2 * n_half
    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False
    st.go_frames[:] = 10 ** 9
    st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()
    dt = float(env.step_dt)
    steps = int(round(30.0 / dt))
    seq_frames = int(round(SEQ_S / dt))
    dev = "cuda:0"
    handed = torch.zeros(n2, dtype=torch.bool, device=dev)
    finished = torch.zeros(n2, dtype=torch.bool, device=dev)
    first = torch.zeros(n2, dtype=torch.bool, device=dev)
    first[:n_half] = True
    success_t = [-1.0] * n2
    term_reason = ["running"] * n2
    handoff_t = [-1.0] * n2
    post_run = torch.zeros(n2, dtype=torch.long, device=dev)
    post_max = torch.zeros(n2, dtype=torch.long, device=dev)
    final_stand_ok = [False] * n2
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    for k in range(steps):
        t = (k + 1) * dt
        with torch.no_grad():
            a1 = p1({"actor": obs["actor"][:, :94]})
            aA = pA(obs)
            aB = pB(obs)
        a = torch.where((handed & first).unsqueeze(1), aA, a1)
        a = torch.where((handed & ~first).unsqueeze(1), aB, a)
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        fresh = dones & ~finished
        st = get_state(env)
        m = compute_metrics(env)
        ok = m["stand_ok"].bool()
        active = handed & ~finished
        post_run = torch.where(active, torch.where(ok, post_run + 1, torch.zeros_like(post_run)), post_run)
        post_max = torch.where(active, torch.maximum(post_max, post_run), post_max)
        cand = (~handed) & (~finished) & (st.long_sit_frames >= seq_frames)
        ids_t = torch.nonzero(cand, as_tuple=False).flatten()
        if ids_t.numel() > 0:
            handed[ids_t] = True
            st.go[ids_t] = True
            st.rise_frames[ids_t] = 0
            for i in ids_t.tolist():
                handoff_t[i] = round(t, 2)
            env.observation_manager._obs_buffer = None
            obs = wr.get_observations()
        for i in torch.nonzero(st.success & ~finished, as_tuple=False).flatten().tolist():
            if success_t[i] < 0:
                success_t[i] = round(t, 2)
        if bool(fresh.any()):
            for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
                final_stand_ok[i] = bool(ok[i])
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

    out = {}
    for mname, lo, hi in (("iter60", 0, n_half), ("iter70", n_half, n2)):
        n_handed = n_pass = 0
        per = []
        for i in range(lo, hi):
            reached = bool(handed[i])
            passed = bool(reached and success_t[i] > 0 and term_reason[i] in ("running", "time_out"))
            n_handed += int(reached)
            n_pass += int(passed)
            per.append({"reached": reached, "pass": passed, "term": term_reason[i],
                        "max_stand_frames": int(post_max[i]), "final_stand_ok": final_stand_ok[i],
                        "handoff_t": handoff_t[i]})
        passed_eps = [e for e in per if e["pass"]]
        msf = [e["max_stand_frames"] for e in passed_eps]
        out[mname] = {
            "episodes": n_half, "arrival": n_handed, "pass": n_pass,
            "pass_rate": round(n_pass / n_half, 3),
            "term_handed": dict(Counter(e["term"] for e in per if e["reached"])),
            "max_stand_frames_min": int(min(msf)) if msf else None,
            "max_stand_frames_median": float(np.median(msf)) if msf else None,
            "final_stand_ok_rate": round(sum(int(e["final_stand_ok"]) for e in passed_eps) / max(1, len(passed_eps)), 3),
        }
    return out


def main(episodes: int = 20, seed: int = 5, out: str = "eval_outputs/q13_disturb_sweep_comb.json",
         ck_a: str = CK_A, ck_b: str = CK_B, rows_sel: str = "", shard: int = 0, num_shards: int = 1):
    device = "cuda:0"
    _stmod.SUPPORT_FILTER_ENABLED = True
    n_half = int(episodes)
    p1, dummy_env, dummy_wr, _r1 = load_m399_policy(device)

    rows = [("nominal_randomlag", dict(lag=None, dx=0.0, dy=0.0, dz=0.0, fr=0.65, mass=1.0))]
    for v in (-0.02, 0.02):
        rows.append((f"stool_dx_{v:+.2f}", dict(lag=3, dx=v, dy=0.0, dz=0.0, fr=0.65, mass=1.0)))
    for v in (-0.02, 0.02):
        rows.append((f"stool_dy_{v:+.2f}", dict(lag=3, dx=0.0, dy=v, dz=0.0, fr=0.65, mass=1.0)))
    for v in (-0.01, 0.01):
        rows.append((f"stool_z_{v:+.2f}", dict(lag=3, dx=0.0, dy=0.0, dz=v, fr=0.65, mass=1.0)))
    for fr in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        rows.append((f"friction_{fr:.2f}", dict(lag=3, dx=0.0, dy=0.0, dz=0.0, fr=fr, mass=1.0)))
    for lg in range(0, 11):
        rows.append((f"lag_{lg}", dict(lag=lg, dx=0.0, dy=0.0, dz=0.0, fr=0.65, mass=1.0)))
    for ms in (0.9, 1.1):
        rows.append((f"mass_{ms:.2f}", dict(lag=3, dx=0.0, dy=0.0, dz=0.0, fr=0.65, mass=ms)))
    if rows_sel:
        keep = set(rows_sel.split(","))
        rows = [r for r in rows if r[0] in keep]
    if int(num_shards) > 1:
        rows = [r for i, r in enumerate(rows) if i % int(num_shards) == int(shard)]
    print("[comb] rows:", [r[0] for r in rows], flush=True)

    results = {}
    t0 = time.time()
    for mass_val in (1.0, 0.9, 1.1):
        sub = [r for r in rows if abs(r[1]["mass"] - mass_val) < 1e-9]
        if not sub:
            continue
        cfg = make_cfg(2 * n_half, seed, mass_val)
        env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
        wr = RslRlVecEnvWrapper(env)
        rA = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_swc_a", device)
        rA.load(ck_a)
        pA = rA.alg.get_policy(); pA.eval()
        rB = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_swc_b", device)
        rB.load(ck_b)
        pB = rB.alg.get_policy(); pB.eval()
        rc = env.event_manager.get_term_cfg("reset_sit_stand")
        fc = env.event_manager.get_term_cfg("seat_friction")
        for rname, kw in sub:
            rc.params["stool_dx"] = (float(kw["dx"]),) * 2
            rc.params["stool_dy"] = (float(kw["dy"]),) * 2
            rc.params["stool_z"] = (float(kw["dz"]),) * 2
            fc.params["ranges"] = (float(kw["fr"]),) * 2
            if kw["lag"] is not None:
                fix_lag(env, int(kw["lag"]))
            res = run_eval_both(env, wr, p1, pA, pB, n_half, seed)
            for mname, r in res.items():
                r.update({"model": mname, "ckpt": ck_a if mname == "iter60" else ck_b,
                          "row": rname, "lag": kw["lag"], "dx": kw["dx"], "dy": kw["dy"],
                          "dz": kw["dz"], "friction": kw["fr"], "mass": mass_val})
                results.setdefault(mname, []).append(r)
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps({"episodes": n_half, "seed": seed,
                                             "models": {"iter60": ck_a, "iter70": ck_b},
                                             "results": results}, indent=2), encoding="utf-8")
            print(f"[comb] {rname}: iter60={res['iter60']['pass']}/{n_half} arr={res['iter60']['arrival']} "
                  f"iter70={res['iter70']['pass']}/{n_half} arr={res['iter70']['arrival']} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
        env.close()
    try:
        dummy_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    tyro.cli(main)
