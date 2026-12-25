"""Zero-training replay check for batch effect on seat contact (实验结论 2026-12-25 12:57).

Record at N=8 (m399 sits, fixed lag=3, 1500 steps).  Replay the recorded action
sequences:
  arm A1 : N=8 env, actions of the 8 recorded envs           (replay 1)
  arm A2 : N=8 env, same actions again                       (noise baseline)
  arm B  : N=64 env, env i gets recorded sequence (i % 8)    (batch spread)
Then compare PRE-FILTER support_frac jitter, fraction of frames < 0.2, and qpos:
  - N=64 vs N=8 jitter ratio (gate: not more than ~2x)
  - qpos difference N=64 env i vs N=8 env (i % 8) (gate: < 0.02 rad)
Also reports support_frac median / P10 over the seated (filtered sit_ok) frames.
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
from experiments.tools.q13_batch_probe import fix_lag
from experiments.tools.q13_filter_recheck import support_ok_filtered, longest_run


def _setup(n, seed, lag):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    cfg = build_cfg(n, seed, 30.0)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False; st.go_frames[:] = 10 ** 9; st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()
    if lag is not None:
        fix_lag(env, lag)
    return env, wr, obs, cfg


def record_pass(n, seed, steps, lag, p1):
    env, wr, obs, cfg = _setup(n, seed, lag)
    ACT = np.zeros((steps, n, 22), dtype=np.float32)
    SF = np.zeros((steps, n), dtype=np.float32)
    dead = np.full(n, steps, dtype=np.int64)
    done_mask = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    for k in range(steps):
        with torch.no_grad():
            a = p1({"actor": obs["actor"][:, :94]})
        ACT[k] = a.detach().cpu().numpy().astype(np.float32)
        obs, _, dones, _ = wr.step(a)
        SF[k] = compute_metrics(env)["support_frac"].float().cpu().numpy()
        done = dones.bool()
        fresh = done & ~done_mask
        if bool(fresh.any()):
            for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
                dead[i] = k
            done_mask = done_mask | done
            env.reset(env_ids=torch.nonzero(done, as_tuple=False).flatten())
            obs = wr.get_observations()
    env.close()
    return dict(ACT=ACT, SF=SF, dead=dead)


def replay_pass(n, seed, steps, lag, actions):
    env, wr, obs, cfg = _setup(n, seed, lag)
    T = steps
    SF = np.zeros((T, n), dtype=np.float32)
    QPOS = np.zeros((T, n, 22), dtype=np.float32)
    dead = np.full(n, steps, dtype=np.int64)
    done_mask = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    robot = env.scene["robot"]
    for k in range(T):
        a = actions[k] if actions[k].shape[0] == n else actions[k][torch.arange(n) % 8]
        a = torch.from_numpy(a).to("cuda:0")
        obs, _, dones, _ = wr.step(a)
        m = compute_metrics(env)
        SF[k] = m["support_frac"].float().cpu().numpy()
        QPOS[k] = robot.data.joint_pos.detach().cpu().numpy()
        done = dones.bool()
        fresh = done & ~done_mask
        if bool(fresh.any()):
            for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
                dead[i] = k
            done_mask = done_mask | done
            env.reset(env_ids=torch.nonzero(done, as_tuple=False).flatten())
    env.close()
    return dict(SF=SF, QPOS=QPOS, dead=dead)


def stats_arm(SF, dead, start_step=100):
    """Pre-filter support_frac jitter / low-frac / seated median-P10."""
    T, n = SF.shape
    alive = np.arange(T)[:, None] < dead[None, :]                     # (T,n)
    sel = alive & (np.arange(T)[:, None] >= start_step)
    sf = SF.astype(np.float64)
    # per-env jitter: median |dSF| over consecutive alive frames, t>=start
    jit = []
    lowf = []
    for i in range(n):
        L = int(dead[i])
        s = sf[start_step:L, i]
        if len(s) < 10:
            continue
        d = np.abs(np.diff(s))
        jit.append(float(np.median(d)))
        lowf.append(float((s < 0.2).mean()))
    # seated frames: filtered sit_ok offline (same formula) true & alive
    sf_filt = support_ok_filtered(np.where(alive, SF, 0.0), thr=0.2, win=5) & alive
    seat_mask = sf_filt  # support part only (no other_ok available here)
    vals = sf[seat_mask]
    return {
        "n": int(n),
        "jitter_med_per_env": {"median": float(np.median(jit)), "p90": float(np.percentile(jit, 90)),
                               "max": float(np.max(jit)), "all": [round(x, 4) for x in jit]},
        "low_frac_lt_02": {"mean": float(np.mean(lowf)), "median": float(np.median(lowf)),
                           "max": float(np.max(lowf))},
        "seated_sf": {"median": float(np.median(vals)), "p10": float(np.percentile(vals, 10)),
                      "p5": float(np.percentile(vals, 5)), "n_frames": int(vals.size)},
    }


def main(seed: int = 5, steps: int = 1500, lag: int = 3, out: str = ""):
    p1, d_env, _, _ = load_m399_policy("cuda:0")
    rec = record_pass(8, seed, steps, lag, p1)
    ACT8 = rec["ACT"]
    # tile to 64
    ACT64 = ACT8[:, np.arange(64) % 8, :]
    a1 = replay_pass(8, seed, steps, lag, ACT8)
    a2 = replay_pass(8, seed, steps, lag, ACT8)
    b = replay_pass(64, seed, steps, lag, ACT64)
    s_rec = stats_arm(rec["SF"], rec["dead"])
    s_a1 = stats_arm(a1["SF"], a1["dead"])
    s_a2 = stats_arm(a2["SF"], a2["dead"])
    s_b = stats_arm(b["SF"], b["dead"])

    # qpos compare
    q_a1 = a1["QPOS"]; q_a2 = a2["QPOS"]; q_b = b["QPOS"]
    def qdiff(qA, qB, tile=False):
        T, nA, J = qA.shape
        nB = qB.shape[1]
        vals = []
        for i in range(nB):
            ref = qA[:, i % 8, :] if tile else qA[:, i, :]
            d = np.abs(qB[:, i, :] - ref)
            vals.append(float(d.max()))
        return {"max": float(np.max(vals)), "median": float(np.median(vals)),
                "per_env_max": [round(x, 5) for x in vals]}
    q_A1_vs_A2 = qdiff(q_a1, q_a2)
    q_A1_vs_B = qdiff(q_a1, q_b, tile=True)
    # also qpos diff at end of episode (drift)
    end_diff = []
    for i in range(64):
        end_diff.append(float(np.abs(q_b[-1, i] - q_a1[-1, i % 8]).max()))
    jitA = s_a1["jitter_med_per_env"]["median"]
    jitB = s_b["jitter_med_per_env"]["median"]
    ratio = jitB / max(jitA, 1e-9)
    res = {
        "seed": seed, "steps": steps, "lag": lag,
        "record_N8": s_rec, "replayN8_run1": s_a1, "replayN8_run2": s_a2,
        "replayN64": s_b,
        "jitter_ratio_B_vs_A1": round(ratio, 3),
        "qpos_diff_N8run1_vs_run2": q_A1_vs_A2,
        "qpos_diff_B_vs_N8": q_A1_vs_B,
        "qpos_end_diff_B_vs_N8_median": float(np.median(end_diff)),
        "qpos_end_diff_B_vs_N8_max": float(np.max(end_diff)),
    }
    outp = out or f"eval_outputs/q13_replay_batch_check_s{seed}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(res, indent=2), encoding="utf-8")
    short = {k: v for k, v in res.items() if k not in ("replayN64", "replayN8_run1", "replayN8_run2", "record_N8")}
    print("[rbc] %s" % json.dumps(short))
    for nm in ("record_N8", "replayN8_run1", "replayN8_run2", "replayN64"):
        print("[rbc] %s jitter_med=%.4f low_frac=%.4f seated_med=%.3f seated_p10=%.3f" % (
            nm, res[nm]["jitter_med_per_env"]["median"], res[nm]["low_frac_lt_02"]["mean"],
            res[nm]["seated_sf"]["median"], res[nm]["seated_sf"]["p10"]))
    try:
        d_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    tyro.cli(main)
