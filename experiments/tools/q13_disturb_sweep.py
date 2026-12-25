"""Disturbance sweep (evaluation only) for DP1b iter60 (model_1304) and
iter70 (model_1314) under the filtered seq15 full-chain gate.

One-factor-at-a-time around nominal (fixed lag=3 unless lag itself is swept):
  - stool_dx: -0.02, +0.02 m
  - stool_dy: -0.02, +0.02 m
  - stool_z:  -0.01, +0.01 m
  - seat_friction: 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
  - robot mass scale: 0.9, 1.1 (all robot bodies mass+inertia scaled)
  - fixed actuator lag: 0..10 (physics steps)
Also runs nominal with default stochastic lag.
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
import evaluate_sit_stand as ev
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, compute_metrics
import sit_stand.mdp.state as _stmod
from q13_fullchain_baseline import build_cfg, load_m399_policy, SEQ_S
from q13_batch_probe import fix_lag

CK_A = "logs/rsl_rl/q1_sit_stand_stool/2026-12-25_13-27-32_s1a_DP1b/model_1304.pt"  # iter60
CK_B = "logs/rsl_rl/q1_sit_stand_stool/2026-12-25_13-27-32_s1a_DP1b/model_1314.pt"  # iter70


def make_cfg(n, seed, mass_scale=1.0):
    cfg = build_cfg(n, seed, 30.0)
    if abs(mass_scale - 1.0) > 1e-9:
        ent = cfg.scene.entities["robot"]
        orig = ent.spec_fn
        def _sf(orig=orig, ms=float(mass_scale)):
            spec = orig()
            for b in spec.bodies:
                m = float(b.mass)
                if m > 0.0:
                    b.mass = m * ms
                    b.inertia = [float(x) * ms for x in b.inertia]
            return spec
        ent.spec_fn = _sf
    return cfg


def run_eval(env, wr, p1, p2, n, seed):
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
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
    handed = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    finished = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    success_t = [-1.0] * n
    term_reason = ["running"] * n
    handoff_t = [-1.0] * n
    post_run = torch.zeros(n, dtype=torch.long, device="cuda:0")
    post_max = torch.zeros(n, dtype=torch.long, device="cuda:0")
    final_stand_ok = [False] * n
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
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
    per = []
    n_handed = n_pass = 0
    for i in range(n):
        reached = bool(handed[i])
        passed = bool(reached and success_t[i] > 0 and term_reason[i] in ("running", "time_out"))
        n_handed += int(reached)
        n_pass += int(passed)
        per.append({"reached": reached, "pass": passed, "term": term_reason[i],
                    "max_stand_frames": int(post_max[i]), "final_stand_ok": final_stand_ok[i],
                    "handoff_t": handoff_t[i]})
    passed_eps = [e for e in per if e["pass"]]
    msf = [e["max_stand_frames"] for e in passed_eps]
    return {
        "episodes": n, "arrival": n_handed, "pass": n_pass,
        "pass_rate": round(n_pass / n, 3),
        "term_handed": dict(Counter(e["term"] for e in per if e["reached"])),
        "max_stand_frames_min": int(min(msf)) if msf else None,
        "max_stand_frames_median": float(np.median(msf)) if msf else None,
        "final_stand_ok_rate": round(sum(int(e["final_stand_ok"]) for e in passed_eps) / max(1, len(passed_eps)), 3),
    }


def main(episodes: int = 20, seed: int = 5, out: str = "eval_outputs/q13_disturb_sweep.json",
         ck_a: str = CK_A, ck_b: str = CK_B, shard: int = 0, num_shards: int = 1,
         rows_sel: str = ""):
    device = "cuda:0"
    _stmod.SUPPORT_FILTER_ENABLED = True
    n = int(episodes)
    p1, dummy_env, dummy_wr, _r1 = load_m399_policy(device)
    models = {"iter60": ck_a, "iter70": ck_b}

    # row definitions: name, kwargs; mass handled by separate envs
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
    if int(num_shards) > 1:
        rows = [r for i, r in enumerate(rows) if i % int(num_shards) == int(shard)]
    if rows_sel:
        keep = set(rows_sel.split(","))
        rows = [r for r in rows if r[0] in keep]

    results = {}
    t0 = time.time()
    for mass_val in (1.0, 0.9, 1.1):
        sub = [r for r in rows if abs(r[1]["mass"] - mass_val) < 1e-9]
        if not sub:
            continue
        cfg = make_cfg(n, seed, mass_val)
        env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
        wr = RslRlVecEnvWrapper(env)
        runner2 = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                      "eval_outputs/_sw_r2", device)
        rc = env.event_manager.get_term_cfg("reset_sit_stand")
        fc = env.event_manager.get_term_cfg("seat_friction")
        for mname, mck in models.items():
            runner2.load(mck)
            p2 = runner2.alg.get_policy(); p2.eval()
            for rname, kw in sub:
                rc.params["stool_dx"] = (float(kw["dx"]),) * 2
                rc.params["stool_dy"] = (float(kw["dy"]),) * 2
                rc.params["stool_z"] = (float(kw["dz"]),) * 2
                fc.params["ranges"] = (float(kw["fr"]),) * 2
                if kw["lag"] is not None:
                    fix_lag(env, int(kw["lag"]))
                res = run_eval(env, wr, p1, p2, n, seed)
                res.update({"model": mname, "ckpt": mck, "row": rname,
                            "lag": kw["lag"], "dx": kw["dx"], "dy": kw["dy"],
                            "dz": kw["dz"], "friction": kw["fr"], "mass": mass_val})
                results.setdefault(mname, []).append(res)
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                Path(out).write_text(json.dumps({"episodes": n, "seed": seed, "models": models,
                                                 "results": results}, indent=2), encoding="utf-8")
                print(f"[sweep] {mname} {rname}: pass={res['pass']}/{n} arrival={res['arrival']} "
                      f"terms={res['term_handed']} minStand={res['max_stand_frames_min']} "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)
        env.close()
    # summary
    summary = {}
    for mname, lst in results.items():
        worst = min(lst, key=lambda r: r["pass"])
        summary[mname] = {
            "episodes_per_row": n, "seed": seed,
            "min_pass": worst["pass"], "worst_row": worst["row"],
            "rows": {r["row"]: r["pass"] for r in lst},
        }
    outd = {"episodes": n, "seed": seed, "models": models,
            "results": results, "summary": summary}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(outd, indent=2), encoding="utf-8")
    print("[sweep-summary]", json.dumps(summary))
    try:
        dummy_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    tyro.cli(main)
