"""Offline recompute with the causal support_frac filter (实验结论 2026-12-25 00:25).

Criterion (causal, current + previous 4 frames, majority >= 3/5):
  sf_ok_filt[t] = ( sum(sf>=0.2 over t-4..t) > 2 )
  other_ok[t]   = seat_contact & both_feet & tilt<sit_tilt_max & dxy<sit_xy_max
                  & penetration<=max_seat_penetration & alive
  sit_ok_filt[t] = sf_ok_filt[t] & other_ok[t]
  arrived = longest consecutive run of sit_ok_filt >= 750 frames (15 s @ 50 Hz)

Runs the same per-size rounds as q13_batch_sweep (8 rounds for N=8, 4 for N=20,
1 for N=64, seeds 5 + 1000*r) and reports BOTH the original criterion (control)
and the filtered criterion per round / per size.

Env is REUSED across rounds (wr.reset() with a fresh torch seed) unless
--fresh each round is passed; reuse was validated against the sweep output.
"""
import sys, os, json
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
from sit_stand.mdp.state import get_state, compute_metrics
from experiments.tools.q13_fullchain_baseline import build_cfg, load_m399_policy


def support_ok_filtered(sf, thr=0.2, win=5):
    ok = np.vstack([np.zeros((win - 1, sf.shape[1]), dtype=bool), sf >= thr])
    return np.lib.stride_tricks.sliding_window_view(ok, win, axis=0).sum(-1) > win // 2


def longest_run(x):
    run = best = np.zeros(x.shape[1], dtype=np.int64)
    for row in x:
        run = (run + 1) * row
        best = np.maximum(best, run)
    return best


class Runner:
    def __init__(self, n, seed, fresh=False):
        self.n = n
        self.seed = seed
        self.fresh = fresh

    def one_round(self, r, p1, steps=1500):
        """Returns dict of per-env metrics for n envs in round r."""
        n = self.n
        sr = self.seed + 1000 * r
        if self.fresh:
            torch.manual_seed(sr); torch.cuda.manual_seed_all(sr)
            cfg = build_cfg(n, sr, 30.0)
            env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
            wr = RslRlVecEnvWrapper(env)
            need_close = True
        else:
            if not hasattr(self, "env"):
                torch.manual_seed(sr); torch.cuda.manual_seed_all(sr)
                cfg = build_cfg(n, sr, 30.0)
                self.env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
                self.wr = RslRlVecEnvWrapper(self.env)
            else:
                torch.manual_seed(sr); torch.cuda.manual_seed_all(sr)
            env, wr = self.env, self.wr
            need_close = False
        obs, _ = wr.reset()
        st = get_state(env)
        st.go[:] = False; st.go_frames[:] = 10 ** 9; st.rise_frames[:] = 0
        env.observation_manager._obs_buffer = None
        obs = wr.get_observations()
        T = steps
        SF = np.zeros((T, n), dtype=np.float32)
        SEAT = np.zeros((T, n), dtype=bool)
        FEET = np.zeros((T, n), dtype=bool)
        TILT = np.zeros((T, n), dtype=np.float32)
        DXY = np.zeros((T, n), dtype=np.float32)
        PEN = np.zeros((T, n), dtype=np.float32)
        dead_step = np.full(n, T, dtype=np.int64)
        done_mask = torch.zeros(n, dtype=torch.bool, device="cuda:0")
        for k in range(T):
            with torch.no_grad():
                a1 = p1({"actor": obs["actor"][:, :94]})
            obs, _, dones, _ = wr.step(a1)
            m = compute_metrics(env)
            SF[k] = m["support_frac"].float().cpu().numpy()
            SEAT[k] = m["seat_contact"].bool().cpu().numpy()
            FEET[k] = m["both_feet"].bool().cpu().numpy()
            TILT[k] = m["torso_tilt"].float().cpu().numpy()
            DXY[k] = m["dxy"].float().cpu().numpy()
            PEN[k] = m["seat_penetration"].float().cpu().numpy()
            done = dones.bool()
            fresh = done & ~done_mask
            if bool(fresh.any()):
                for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
                    dead_step[i] = k
                done_mask = done_mask | done
                env.reset(env_ids=torch.nonzero(done, as_tuple=False).flatten())
                obs = wr.get_observations()
        if need_close:
            env.close()
        cfg = env.cfg
        th = cfg.thresholds
        alive = np.arange(T)[:, None] < dead_step[None, :]           # (T,n)
        seat = SEAT & alive
        feet = FEET & alive
        tilt_ok = (TILT < float(th.sit_tilt_max)) & alive
        dxy_ok = (DXY < float(th.sit_xy_max)) & alive
        pen_ok = (PEN <= float(th.max_seat_penetration)) & alive
        sf_raw_ok = (SF >= float(th.support_frac_min)) & alive
        other_ok = seat & feet & tilt_ok & dxy_ok & pen_ok
        sit_orig = sf_raw_ok & other_ok
        sf_filt = support_ok_filtered(np.where(alive, SF, 0.0),
                                      thr=float(th.support_frac_min), win=5)
        sf_filt = sf_filt & alive
        sit_filt = sf_filt & other_ok
        r_orig = longest_run(sit_orig)
        r_filt = longest_run(sit_filt)
        seq = 750
        # also: longest run of filtered-only (support part only) for diagnostics
        out = {
            "round": r, "seed": sr,
            "arrived_orig": (r_orig >= seq).astype(int).tolist(),
            "arrived_filt": (r_filt >= seq).astype(int).tolist(),
            "maxrun_orig_s": np.round(r_orig * 0.02, 2).tolist(),
            "maxrun_filt_s": np.round(r_filt * 0.02, 2).tolist(),
            "dead_step": dead_step.tolist(),
            "sf_min": float(th.support_frac_min),
        }
        return out

    def close(self):
        if not self.fresh and hasattr(self, "env"):
            try:
                self.env.close()
            except Exception:
                pass


def main(sizes: str = "8,20,64", target_episodes: int = 64, seed: int = 5,
         fresh: bool = True, out_dir: str = "eval_outputs"):
    device = "cuda:0"
    p1, d_env, _, _ = load_m399_policy(device)
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    res = {}
    for n in [int(x) for x in sizes.split(",")]:
        n_rounds = int(np.ceil(target_episodes / n))
        runner = Runner(n, seed, fresh=fresh)
        eps_orig, eps_filt = [], []
        rounds = []
        for r in range(n_rounds):
            o = runner.one_round(r, p1)
            ao, af = o["arrived_orig"], o["arrived_filt"]
            need = target_episodes - len(eps_orig)
            eps_orig.extend(ao[:need]); eps_filt.extend(af[:need])
            rounds.append({k: (v[:need] if k in ("arrived_orig", "arrived_filt") else v)
                           for k, v in o.items()})
            print("[fr] N=%d r=%d seed=%d orig=%d/%d filt=%d/%d (cum filt %d/%d)" % (
                n, r, o["seed"], sum(ao), len(ao), sum(af), len(af),
                sum(eps_filt), len(eps_filt)), flush=True)
        runner.close()
        res[str(n)] = {
            "n_envs": n, "episodes": len(eps_filt),
            "orig_arrived": int(sum(eps_orig)), "orig_rate": round(float(np.mean(eps_orig)), 3),
            "filt_arrived": int(sum(eps_filt)), "filt_rate": round(float(np.mean(eps_filt)), 3),
            "rounds": rounds,
        }
        print("[fr] N=%d SUMMARY orig=%d/%d=%.3f filt=%d/%d=%.3f" % (
            n, sum(eps_orig), len(eps_orig), np.mean(eps_orig),
            sum(eps_filt), len(eps_filt), np.mean(eps_filt)), flush=True)
    rates = [res[k]["filt_rate"] for k in res]
    rates_o = [res[k]["orig_rate"] for k in res]
    summary = {
        "criterion": "causal 5-frame majority (>2) on support_frac>=0.2 & other sit_ok conds; longest run >=750 frames",
        "sizes": res,
        "spread_orig": round(max(rates_o) - min(rates_o), 3),
        "spread_filt": round(max(rates) - min(rates), 3),
        "gate_filt_le_10pp": bool(max(rates) - min(rates) <= 0.10),
        "gate_filt_all_ge_90": bool(min(rates) >= 0.90),
    }
    fp = od / "q13_filter_recheck.json"
    fp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[fr] SUMMARY %s" % json.dumps({k: v for k, v in summary.items() if k != "sizes"}))
    try:
        d_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    tyro.cli(main)
