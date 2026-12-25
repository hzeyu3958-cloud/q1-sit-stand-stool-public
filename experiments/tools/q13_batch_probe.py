"""Fixed-batch probe (实验结论 2026-12-24 18:29).

Zero training.  Compare env0 between N=4 and N=64 under identical effective cfg:
  arm A: same m399 policy on both batches, delay lag FIXED to a constant (3).
  arm B: zero action on both batches, delay lag FIXED to 3 (pure physics/sensor).
  arm C: same m399 policy, default random lag (what the evaluation actually does).
Also dumps effective cfg diff and the reset-time obs diff by observation term.
Records per step for env0: obs(96), action(22), qpos(22), qvel(22), ctrl(44),
sit_ok + sub-conditions, lag, nacon/naconmax.
"""
import sys, os, json
from dataclasses import fields, is_dataclass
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

SKIP_KEYS = {"num_envs", "device"}


def flatten(obj, prefix="", depth=0, out=None):
    if out is None:
        out = {}
    if depth > 6:
        return out
    if obj is None or isinstance(obj, (int, float, str, bool)):
        out[prefix] = obj
        return out
    if isinstance(obj, (list, tuple)):
        if len(obj) <= 16 and all(isinstance(v, (int, float, str, bool)) or v is None for v in obj):
            out[prefix] = list(obj)
        else:
            for i, v in enumerate(obj[:16]):
                flatten(v, f"{prefix}[{i}]", depth + 1, out)
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), depth + 1, out)
        return out
    if is_dataclass(obj):
        for f in fields(obj):
            try:
                v = getattr(obj, f.name)
            except Exception:
                continue
            flatten(v, f"{prefix}.{f.name}" if prefix else f.name, depth + 1, out)
        return out
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        for k, v in vars(obj).items():
            if k.startswith("__"):
                continue
            flatten(v, f"{prefix}.{k}" if prefix else k, depth + 1, out)
        return out
    return out


def cfg_diff(a, b):
    """Return list of differing keys between flattened configs (ignoring sim-only env count)."""
    diff = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, "<absent>"), b.get(k, "<absent>")
        if va != vb:
            diff.append([k, repr(va)[:80], repr(vb)[:80]])
    return diff


def fix_lag(env, lag):
    """Force every DelayBuffer to a constant lag (bypass random sampling)."""
    robot = env.scene["robot"]
    n = 0
    for a in robot.actuators:
        dbs = getattr(a, "_delay_buffers", None)
        if not dbs:
            continue
        for db in dbs.values():
            db._current_lags[:] = int(lag)
            def _const(mask, db=db, lag=int(lag)):
                return torch.full((db.batch_size,), lag, dtype=torch.long, device=db.device)
            db._sample_lags = _const
            n += 1
    return n


def make_env(n, seed, lag=None):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = build_cfg(n, seed, 30.0)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    obs, _ = wr.reset()
    st = get_state(env)
    st.go[:] = False
    st.go_frames[:] = 10 ** 9
    st.rise_frames[:] = 0
    env.observation_manager._obs_buffer = None
    obs = wr.get_observations()
    nfix = 0
    if lag is not None:
        nfix = fix_lag(env, lag)
    return env, wr, obs, cfg, nfix


def obs_term_ranges(env):
    om = env.observation_manager
    dims = om.group_obs_term_dim["actor"]  # list aligned with active_terms
    out = []
    c = 0
    for t, d in zip(om.active_terms["actor"], dims):
        k = int(np.prod(d)) if len(d) > 0 else 1
        out.append([t, c, c + k])
        c += k
    return out


def top_diff_dims(a, b, ranges, k=6):
    d = np.abs(a - b)
    idx = np.argsort(-d)[:k]
    out = []
    for i in idx:
        i = int(i)
        tname = "?"
        for nm, lo, hi in ranges:
            if lo <= i < hi:
                tname = nm
                break
        out.append([i, tname, float(d[i])])
    return out


def run_arm(name, n_small, n_big, seed, steps, lag, use_policy, policy, pout, out_dir):
    envs = {}
    for tag, n in (("s", n_small), ("b", n_big)):
        env, wr, obs, cfg, nfix = make_env(n, seed, lag)
        envs[tag] = dict(env=env, wr=wr, obs=obs, cfg=cfg, nfix=nfix, n=n)
    rec = {tag: {k: [] for k in ("obs", "act", "qpos", "qvel", "ctrl", "sit_ok",
                                 "sub", "lag", "nacon")} for tag in ("s", "b")}
    # record step 0 pre-step obs
    for tag in ("s", "b"):
        rec[tag]["obs"].append(envs[tag]["obs"]["actor"][0].detach().cpu().numpy().copy())
    th = envs["s"]["cfg"].thresholds
    for k in range(steps):
        for tag in ("s", "b"):
            d = envs[tag]
            with torch.no_grad():
                if use_policy:
                    a = policy({"actor": d["obs"]["actor"][:, :94]})
                    if tag == "b" and ("a_s" in locals()) and same_action:
                        a = a.clone(); a[0] = a_s[0]
                else:
                    a = torch.zeros(d["n"], 22, device="cuda:0")
            if tag == "s":
                a_s = a.clone()
            d["obs"], _, dones, _ = d["wr"].step(a)
            m = compute_metrics(d["env"])
            rob = d["env"].scene["robot"]
            rec[tag]["act"].append(a[0].detach().cpu().numpy().copy())
            rec[tag]["qpos"].append(rob.data.joint_pos[0].detach().cpu().numpy().copy())
            rec[tag]["qvel"].append(rob.data.joint_vel[0].detach().cpu().numpy().copy())
            try:
                rec[tag]["ctrl"].append(d["env"].sim.data.ctrl[0].detach().cpu().numpy().copy())
            except Exception:
                rec[tag]["ctrl"].append(np.zeros(1, dtype=np.float32))
            rec[tag]["obs"].append(d["obs"]["actor"][0].detach().cpu().numpy().copy())
            rec[tag]["sit_ok"].append(float(m["sit_ok"][0]))
            rec[tag]["sub"].append(np.array([
                float(m["seat_contact"][0]), float(m["support_frac"][0]),
                float(m["both_feet"][0]), float(m["torso_tilt"][0]),
                float(m["dxy"][0]), float(m["seat_penetration"][0]),
                float(m["support_ok"][0]),
            ], dtype=np.float32))
            try:
                acts = rob.actuators
                lg = []
                for aa in acts:
                    dbs = getattr(aa, "_delay_buffers", None)
                    if dbs:
                        for db in dbs.values():
                            lg.append(int(db._current_lags[0]))
                rec[tag]["lag"].append(lg[0] if lg else -1)
            except Exception:
                rec[tag]["lag"].append(-1)
            try:
                rec[tag]["nacon"].append(int(d["env"].sim.wp_data.nacon.numpy()[0]))
            except Exception:
                rec[tag]["nacon"].append(-1)
            if bool(dones.any()):
                ids = torch.nonzero(dones, as_tuple=False).flatten()
                if k + 1 >= steps:
                    pass
                d["env"].reset(env_ids=ids)
                d["obs"] = d["wr"].get_observations()
    out = {"arm": name, "n_small": n_small, "n_big": n_big, "steps": steps, "lag": lag,
           "use_policy": use_policy, "same_action_on_big_env0": bool(use_policy and same_action)}
    ranges = obs_term_ranges(envs["s"]["env"])
    out["obs_terms"] = ranges
    # first divergence per field
    firsts = {}
    for key in ("obs", "act", "qpos", "qvel", "ctrl", "sub"):
        A = np.stack(rec["s"][key]); B = np.stack(rec["b"][key])
        if A.shape != B.shape:
            out.setdefault("shape_mismatch", {})[key] = [list(A.shape), list(B.shape)]
            continue
        d = np.abs(A - B)
        dmax = d.reshape(d.shape[0], -1).max(axis=1)
        tol = 1e-6
        idx = int(np.argmax(dmax > tol)) if (dmax > tol).any() else -1
        firsts[key] = {"first_step": idx, "first_maxdiff": float(dmax[idx]) if idx >= 0 else 0.0,
                       "final_maxdiff": float(dmax[-1]),
                       "step0_maxdiff": float(dmax[0])}
        if key == "obs":
            out["obs_step0_top_diff"] = top_diff_dims(A[0], B[0], ranges)
            if idx >= 0:
                out["obs_first_step_top_diff"] = top_diff_dims(A[idx], B[idx], ranges)
        if key == "act" and idx >= 0:
            da = d[idx]
            j = int(np.argmax(da))
            out["act_first_step_argmax_dim"] = j
        if key == "qpos":
            # show growth trace at some checkpoints
            tr = {}
            for stp in (0, 1, 5, 10, 25, 50, 100, 200, 300, 400, 500, steps):
                if stp <= steps:
                    tr[str(stp)] = float(dmax[min(stp, steps - 1)])
            out["qpos_diff_trace"] = tr
    sitA = np.array(rec["s"]["sit_ok"]); sitB = np.array(rec["b"]["sit_ok"])
    out["sit_ok_first_divergence_step"] = int(np.argmax(sitA != sitB)) if (sitA != sitB).any() else -1
    out["sit_ok_frames_true"] = [int(sitA.sum()), int(sitB.sum())]
    out["sit_ok_pattern_first30"] = ["".join(str(int(x)) for x in sitA[:30]), "".join(str(int(x)) for x in sitB[:30])]
    out["lag_records_first20"] = [rec["s"]["lag"][:20], rec["b"]["lag"][:20]]
    out["nacon"] = {"max_s": int(max(rec["s"]["nacon"])), "max_b": int(max(rec["b"]["nacon"])),
                    "naconmax": int(envs["s"]["env"].sim.wp_data.naconmax)}
    out["firsts"] = firsts
    out["nfix"] = [envs["s"]["nfix"], envs["b"]["nfix"]]
    out["cfg_diff"] = cfg_diff(flatten(envs["s"]["cfg"]), flatten(envs["b"]["cfg"]))
    for tag in ("s", "b"):
        try:
            envs[tag]["env"].close()
        except Exception:
            pass
    fp = out_dir / f"q13_batch_probe_{name}.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[probe] %s -> %s" % (name, json.dumps({k: out[k] for k in (
        "arm", "n_small", "n_big", "steps", "lag", "use_policy", "same_action_on_big_env0",
        "sit_ok_first_divergence_step", "sit_ok_frames_true", "sit_ok_pattern_first30",
        "lag_records_first20", "firsts", "nacon", "nfix", "cfg_diff") if k in out})[:4000]))
    return out


def main(seed: int = 5, steps: int = 600, lag: int = 3, arms: str = "A,B,C", out_dir: str = "eval_outputs"):
    global same_action
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    p1, d_env, _, _ = load_m399_policy("cuda:0")
    same_action = False
    want = set(x.strip().upper() for x in arms.split(","))
    res = {}
    if "A" in want:
        res["A"] = run_arm("A_policy_fixedlag", 4, 64, seed, steps, lag, True, p1, None, od)
    if "B" in want:
        res["B"] = run_arm("B_zeroaction_fixedlag", 4, 64, seed, steps, lag, False, p1, None, od)
    if "C" in want:
        res["C"] = run_arm("C_policy_randomlag", 4, 64, seed, steps, None, True, p1, None, od)
    try:
        d_env.close()
    except Exception:
        pass


if __name__ == "__main__":
    same_action = False
    tyro.cli(main)
