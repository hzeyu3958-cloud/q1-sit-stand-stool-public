"""Batch-size arrival sweep (实验结论 2026-12-24 18:29 release gate).

Same config (m399 real-time sit in fullchain cfg, 0.30 stool, 30 s episodes,
arrival = continuous sit_ok >= 15 s = long_sit_frames >= 750), run with
num_envs = 8, 20, 64 until 64 episodes are collected per size.  RNG seed is
re-seeded per round (5 + 1000*round) so rounds are independent.

Reports arrival rate per batch size and the per-round breakdown; also records
max contact counts (nacon/naconmax) to confirm no contact-buffer overflow.
"""
import sys, os, json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import tyro

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
os.chdir(REPO)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from sit_stand.mdp.state import get_state
from experiments.tools.q13_fullchain_baseline import build_cfg, load_m399_policy


def run_round(n, seed_round, p1, steps, seq_frames):
    device = "cuda:0"
    torch.manual_seed(seed_round)
    torch.cuda.manual_seed_all(seed_round)
    cfg = build_cfg(n, seed_round, 30.0)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False
    st.go_frames[:] = 10 ** 9
    st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()
    arr = torch.zeros(n, dtype=torch.bool, device=device)
    done_mask = torch.zeros(n, dtype=torch.bool, device=device)
    term = ["running"] * n
    tm = env.termination_manager
    tnames = list(getattr(tm, "active_terms", None) or [])
    nacon_max = 0
    for k in range(steps):
        with torch.no_grad():
            a1 = p1({"actor": obs["actor"][:, :94]})
        obs, _, dones, _ = wr.step(a1)
        st = get_state(env)
        arr = arr | ((~arr) & (~done_mask) & (st.long_sit_frames >= seq_frames))
        if k % 50 == 0:
            try:
                nacon_max = max(nacon_max, int(env.sim.wp_data.nacon.numpy()[0]))
            except Exception:
                pass
        done = dones.bool()
        fresh = done & ~done_mask
        if bool(fresh.any()):
            for nm in tnames:
                try:
                    v = tm.get_term(nm).bool() & fresh
                except Exception:
                    continue
                for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
                    if term[i] == "running":
                        term[i] = nm
            done_mask = done_mask | done
            env.reset(env_ids=torch.nonzero(done, as_tuple=False).flatten())
            obs = wr.get_observations()
    naconmax = int(env.sim.wp_data.naconmax)
    env.close()
    return arr.cpu().tolist(), term, nacon_max, naconmax


def main(sizes: str = "8,20,64", target_episodes: int = 64, seed: int = 5,
         out_dir: str = "eval_outputs"):
    device = "cuda:0"
    p1, d_env, _, _ = load_m399_policy(device)
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    seq_frames = 750
    steps = 1500
    all_res = {}
    for n in [int(x) for x in sizes.split(",")]:
        n_rounds = int(np.ceil(target_episodes / n))
        eps = []
        rounds = []
        for r in range(n_rounds):
            s_r = seed + 1000 * r
            arr, term, nmax, naconmax = run_round(n, s_r, p1, steps, seq_frames)
            need = target_episodes - len(eps)
            keep = arr[:need] if need < n else arr
            eps.extend(keep)
            rounds.append({"round": r, "seed": s_r, "arrived": int(sum(arr)), "n": n,
                           "nacon_max": nmax, "naconmax": naconmax})
            print("[sweep] n=%d round=%d seed=%d arrived=%d/%d (total %d/%d)" % (
                n, r, s_r, sum(arr), n, sum(eps), len(eps)), flush=True)
        rate = sum(eps) / len(eps)
        all_res[str(n)] = {"n_envs": n, "episodes": len(eps), "arrived": int(sum(eps)),
                           "arrival_rate": round(rate, 3), "rounds": rounds}
        print("[sweep] N=%d arrival=%d/%d=%.3f" % (n, sum(eps), len(eps), rate), flush=True)
    rates = [all_res[k]["arrival_rate"] for k in all_res]
    spread = round(max(rates) - min(rates), 3) if rates else 0.0
    summary = {"sizes": all_res, "max_min_spread": spread,
               "gate_le_10pp": bool(spread <= 0.10),
               "gate_all_ge_90pct": bool(min(rates) >= 0.90) if rates else False}
    fp = od / "q13_batch_sweep.json"
    fp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[sweep] SUMMARY %s" % json.dumps({k: v for k, v in summary.items() if k != "sizes"}))
    try:
        d_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    tyro.cli(main)
