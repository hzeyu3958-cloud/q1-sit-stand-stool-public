"""Lock-pose tests (实验结论 2026-12-24 13:25).

Arm A: m399 starts from standing (analytic spawn, native sit stage, seat 0.30).
       Once continuous sit_ok reaches 2.0 s, lock the last issued joint target
       and hold it; run to 60 s. Reports how many locked episodes hold 15 s /
       60 s continuously sit_ok.
Arm B: spawn from the new 0.30 pool (seated_snapshots_sit030_v2.npz), lock the
       target on the very first frame (using the pool slot's last_action with
       the same reference) and hold 1 s; reports how many episodes are sit_ok
       for the full first second (and 2 s), plus per-slot diagnostics.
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
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import compute_metrics, get_state
import evaluate_sit_stand as ev
import inspect

M399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"
NEW_POOL = "logs/stage1a/seated_snapshots_sit030_v2.npz"


def build_cfg(spawn, seat_depth, n, seed, episode_length_s):
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    ev.apply_stage_defaults(cfg, "sit")
    _rs = cfg.events["reset_sit_stand"]
    _rs.params["init_seated"] = (spawn == "snapshot")
    _rs.params["preset_sit_hold"] = True
    if spawn == "snapshot":
        _rs.params["seated_snapshot_file"] = NEW_POOL
    else:
        _rs.params.pop("seated_snapshot_file", None)
    _rs.params["stand_snapshot_frac"] = 0.0
    _fp = inspect.signature(_rs.func).parameters if hasattr(_rs, "func") else {}
    for _k in ("seated_q_noise", "seated_qd_noise", "seated_vel_noise"):
        if _k in _fp:
            _rs.params[_k] = 0.0
    d = ev._load_training_env_yaml(M399, "") or {}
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
    if seat_depth > 0:
        cfg.stool.seat_depth = float(seat_depth)
    _oe = d.get("obs_extras", True)
    cfg.obs_extras = _oe if isinstance(_oe, bool) else str(_oe).strip().lower() in ("1", "true", "yes")
    cfg.wait_go_enabled = False
    ev.sync_reward_weights(cfg); ev.sync_obs_extras(cfg)
    for gname in ("actor", "critic"):
        grp = cfg.observations.get(gname)
        if grp is not None:
            for t in ("go_signal", "rise_u"):
                if t in grp.terms:
                    del grp.terms[t]
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.num_envs = int(n)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for grp in cfg.observations.values():
        grp.enable_corruption = False
    return cfg


def run_arm_a(n=64, seed=5, seat_depth=0.30, lock_s=2.0, episode_length_s=60.0, out=""):
    device = "cuda:0"
    cfg = build_cfg("analytic", seat_depth, n, seed, episode_length_s)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_lockA_tmp", device)
    runner.load(M399)
    pol = runner.alg.get_policy(); pol.eval()
    term = env.action_manager.get_term("joint_pos")
    locked = torch.zeros(n, dtype=torch.bool, device=device)
    locked_target = torch.zeros(n, 22, device=device)
    orig_apply = term.apply_actions

    def patched_apply():
        orig_apply()
        if bool(locked.any()):
            tgt = term.joint_target_last.clone()
            tgt[locked] = locked_target[locked]
            term.joint_target_last = tgt
            term._entity.set_joint_position_target(tgt, joint_ids=term._target_ids)

    term.apply_actions = patched_apply
    obs, _ = wr.reset()
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    lock_t = [-1.0] * n
    first_break = [-1.0] * n
    max_long = [0] * n
    ever_sit = [False] * n
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    lock_frames = int(round(lock_s / dt))
    for step in range(steps):
        t = (step + 1) * dt
        with torch.no_grad():
            a = pol(obs)
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        fresh = dones & ~finished
        st = get_state(env)
        m = compute_metrics(env)
        so = m["sit_ok"].bool()
        alive = ~finished
        for i in range(n):
            if finished[i]:
                continue
            li = int(st.long_sit_frames[i].item())
            if li > max_long[i]:
                max_long[i] = li
            if bool(so[i]):
                ever_sit[i] = True
        cand = (~locked) & (~finished) & (st.long_sit_frames >= lock_frames)
        for i in torch.nonzero(cand, as_tuple=False).flatten().tolist():
            locked[i] = True
            locked_target[i] = term.joint_target_last[i].clone()
            lock_t[i] = round(t, 2)
        for i in range(n):
            if locked[i] and not finished[i] and first_break[i] < 0:
                if not bool(so[i]):
                    first_break[i] = round(t, 2)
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
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
        finished = finished | fresh
    env.close()

    per = []
    nlocked = n15 = n60 = 0
    for i in range(n):
        lt = lock_t[i]
        fb = first_break[i]
        tr = term_reason[i]
        tt = term_time[i]
        alive_at = lambda T: (lt >= 0 and lt + T <= episode_length_s + 1e-6
                              and (fb < 0 or fb > lt + T)
                              and (tr in ("running", "time_out") or tt > lt + T))
        p15 = bool(alive_at(15.0))
        p60 = bool(lt >= 0 and (fb < 0 or fb > episode_length_s) and (tr in ("running", "time_out")))
        nlocked += int(lt >= 0)
        n15 += int(p15)
        n60 += int(p60)
        per.append({
            "env": i, "ever_sit": ever_sit[i], "max_long_sit_s": round(max_long[i] * dt, 2),
            "lock_t": lt, "first_break_s": fb,
            "term_reason": tr, "term_time_s": tt,
            "hold_15s": p15, "hold_60s": p60,
        })
    res = {
        "arm": "A_m399_stand_lock_after_2s", "checkpoint": M399,
        "seed": seed, "episodes": n, "seat_depth": seat_depth,
        "episode_length_s": episode_length_s,
        "locked": nlocked, "never_locked": n - nlocked,
        "hold_15s": n15, "hold_15s_of_locked_rate": round(n15 / max(1, nlocked), 3),
        "hold_60s": n60,
        "term_reasons": dict(Counter(term_reason)),
        "per_episode": per,
    }
    outp = out or f"eval_outputs/q13_lockA_m399_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=2))
    for e in per:
        print("  env%3d everSit=%s maxLong=%5.2f lock@%5s break@%5s term=%-20s@%-5s hold15=%s hold60=%s"
              % (e["env"], e["ever_sit"], e["max_long_sit_s"], str(e["lock_t"]),
                 str(e["first_break_s"]), e["term_reason"], str(e["term_time_s"]),
                 e["hold_15s"], e["hold_60s"]))


def run_arm_b(n=64, seed=5, seat_depth=0.30, lock_s=1.0, episode_length_s=2.0, out=""):
    device = "cuda:0"
    cfg = build_cfg("snapshot", seat_depth, n, seed, episode_length_s)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    obs, _ = wr.reset()
    pool = np.load(NEW_POOL)
    qpool = torch.tensor(pool["qpos"], device=device, dtype=torch.float32)
    q_now = env.scene["robot"].data.joint_pos.detach().to(torch.float32)
    dist = torch.cdist(q_now, qpool)
    minv, idx = dist.min(dim=1)
    idx_cpu = idx.detach().cpu().numpy()
    la = torch.tensor(pool["last_action"][idx_cpu], device=device, dtype=torch.float32)
    term = env.action_manager.get_term("joint_pos")
    env.action_manager.process_action(la)
    term.apply_actions()
    locked_target = term.joint_target_last.clone()
    orig_apply = term.apply_actions

    def patched_apply():
        orig_apply()
        term.joint_target_last = locked_target.clone()
        term._entity.set_joint_position_target(locked_target, joint_ids=term._target_ids)

    term.apply_actions = patched_apply
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    frames_1s = int(round(lock_s / dt))
    n_true_1s = [0] * n
    n_true_2s = [0] * n
    first_false = [-1.0] * n
    first_false_why = [""] * n
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    sub_fail_first = [dict() for _ in range(n)]
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    ok_mat = torch.zeros((n, steps), dtype=torch.bool, device=device)
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    zero = torch.zeros(n, 22, device=device)
    for step in range(steps):
        t = (step + 1) * dt
        obs, rew, dones, _ = wr.step(zero)
        dones = dones.bool()
        fresh = dones & ~finished
        m = compute_metrics(env)
        so = m["sit_ok"].bool()
        ok_mat[:, step] = so & (~finished)
        for i in range(n):
            if finished[i]:
                continue
            if bool(so[i]):
                if step < frames_1s:
                    n_true_1s[i] += 1
                n_true_2s[i] += 1
            else:
                if first_false[i] < 0:
                    first_false[i] = round(t, 2)
                    why = []
                    if not bool(m["seat_contact"][i]): why.append("seat_contact")
                    if not bool(m["support_ok"][i]): why.append("support_ok")
                    if not bool(m["both_feet"][i]): why.append("both_feet")
                    if not (float(m["torso_tilt"][i]) < float(cfg.thresholds.sit_tilt_max)): why.append("tilt")
                    if not (float(m["dxy"][i]) < float(cfg.thresholds.sit_xy_max)): why.append("dxy")
                    first_false_why[i] = "+".join(why)
            if step == 0:
                why = []
                if not bool(m["seat_contact"][i]): why.append("seat_contact")
                if not bool(m["support_ok"][i]): why.append("support_ok")
                if not bool(m["both_feet"][i]): why.append("both_feet")
                if not (float(m["torso_tilt"][i]) < float(cfg.thresholds.sit_tilt_max)): why.append("tilt")
                if not (float(m["dxy"][i]) < float(cfg.thresholds.sit_xy_max)): why.append("dxy")
                sub_fail_first[i] = {w: 1 for w in why}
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
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
        finished = finished | fresh
    env.close()
    per = []
    strict1 = int(ok_mat[:, :frames_1s].all(1).sum())
    strict2 = int(ok_mat.all(1).sum())
    for i in range(n):
        s1 = bool(ok_mat[i, :frames_1s].all())
        s2 = bool(ok_mat[i].all())
        per.append({
            "env": i, "pool_idx": int(idx_cpu[i]),
            "match_err": round(float(minv[i]), 5),
            "pool_long_sit_frames": int(round(float(pool["long_sit_frames"][idx_cpu[i]]))),
            "sit_ok_frames_first_1s": n_true_1s[i], "frames_1s": frames_1s,
            "sit_ok_frames_total_2s": n_true_2s[i],
            "strict_1s": s1, "strict_2s": s2,
            "first_false_s": first_false[i],
            "first_step_sub_fails": sub_fail_first[i],
            "term_reason": term_reason[i], "term_time_s": term_time[i],
        })
    allow_settle = {str(k): int(ok_mat[:, k:frames_1s].all(1).sum()) for k in range(0, 11)}
    res = {
        "arm": "B_pool_spawn_direct_lock_1s", "pool": NEW_POOL,
        "seed": seed, "episodes": n, "seat_depth": seat_depth,
        "lock_s": lock_s, "episode_length_s": episode_length_s,
        "strict_1s": strict1, "strict_1s_rate": round(strict1 / n, 3),
        "pass_allowing_first_k_frames": allow_settle,
        "strict_2s": strict2,
        "mean_sit_ok_frames_first_1s": round(float(np.mean(n_true_1s)), 2),
        "term_reasons": dict(Counter(term_reason)),
        "first_step_fail_hist": dict(Counter(k for d in sub_fail_first for k in d)),
        "per_episode": [
            {**e, "first_false_why": first_false_why[i]}
            for i, e in enumerate(per)
        ],
    }
    outp = out or f"eval_outputs/q13_lockB_pool_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=2))
    for e in per:
        print("  env%3d slot=%3d match=%.5f poolLong=%3d ok1s=%2d/%d strict1=%s firstFalse=%s fails=%s term=%s@%s"
              % (e["env"], e["pool_idx"], e["match_err"], e["pool_long_sit_frames"],
                 e["sit_ok_frames_first_1s"], e["frames_1s"], e["strict_1s"],
                 str(e["first_false_s"]), list(e["first_step_sub_fails"].keys()),
                 e["term_reason"], str(e["term_time_s"])))


def main(arm: str = "A", episodes: int = 64, seed: int = 5, seat_depth: float = 0.30,
         lock_s: float = 0.0, out: str = ""):
    if arm == "A":
        run_arm_a(n=episodes, seed=seed, seat_depth=seat_depth,
                  lock_s=(lock_s if lock_s > 0 else 2.0), out=out)
    elif arm == "B":
        run_arm_b(n=episodes, seed=seed, seat_depth=seat_depth,
                  lock_s=(lock_s if lock_s > 0 else 1.0), out=out)
    else:
        raise SystemExit("arm must be A or B")


if __name__ == "__main__":
    tyro.cli(main)
