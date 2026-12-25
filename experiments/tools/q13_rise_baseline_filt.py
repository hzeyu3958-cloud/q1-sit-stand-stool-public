"""m1245 (m1245_go) zero-training rise baseline from the filtered 0.30 pool
(pass_cnt>=4/5), new handoff protocol (实验结论 2026-12-24 14:41):

  spawn from filtered pool -> lock target (pool last_action + reset ref) for
  1.0 s (no policy), drop dead envs / lock sample not counted -> at go (1.0 s)
  policy takes over.  The raw action buffer during lock is the pool's stored
  last_action each step, so the policy's first obs (last_action) matches the
  full-chain switch construction.

Reports: rise pass over ALL episodes and over go-frame-sit_ok-qualified
episodes; separately for pass_cnt=5 and pass_cnt=4 groups; go-frame sit_ok
failures counted separately.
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

CKPT = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245_go.pt"
POOL = "logs/stage1a/seated_snapshots_sit030_v2_filt5.npz"
LOCK_S = 1.0


def main(checkpoint: str = CKPT, pool: str = POOL, seed: int = 5, episodes: int = 64,
         episode_length_s: float = 30.0, out: str = ""):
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
    cfg.wait_go_fixed_s = float(LOCK_S)
    cfg.wait_go_pre_rise_frac = 0.0
    cfg.sit_rewards_stop_on_go = True
    rs = cfg.events["reset_sit_stand"]
    rs.params["init_seated"] = True
    rs.params["preset_sit_hold"] = True
    rs.params["seated_snapshot_file"] = pool
    rs.params["stand_snapshot_frac"] = 0.0
    import inspect as _insp
    _fp = _insp.signature(rs.func).parameters if hasattr(rs, "func") else {}
    for _k in ("seated_q_noise", "seated_qd_noise", "seated_vel_noise"):
        if _k in _fp:
            rs.params[_k] = 0.0
    ev.sync_reward_weights(cfg); ev.sync_obs_extras(cfg)
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.num_envs = int(episodes)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for grp in cfg.observations.values():
        grp.enable_corruption = False

    z = np.load(pool)
    n_total = int(z["qpos"].shape[0])
    qpool = torch.tensor(z["qpos"], device=device, dtype=torch.float32)
    la_pool = torch.tensor(z["last_action"], device=device, dtype=torch.float32)
    pc_pool = np.array(z["pass_cnt"]) if "pass_cnt" in z.files else np.full(n_total, 5, dtype=np.int8)

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_rise_base_tmp", device)
    runner.load(checkpoint)
    pol = runner.alg.get_policy(); pol.eval()
    robot = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    orig_apply = term.apply_actions
    n = int(episodes)
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    lock_steps = int(round(LOCK_S / dt))
    locked = torch.ones(n, dtype=torch.bool, device=device)
    locked_target = torch.zeros(n, 22, device=device)

    def patched_apply():
        orig_apply()
        if bool(locked.any()):
            tgt = term.joint_target_last.clone()
            tgt[locked] = locked_target[locked]
            term.joint_target_last = tgt
            term._entity.set_joint_position_target(tgt, joint_ids=term._target_ids)

    term.apply_actions = patched_apply
    obs, _ = wr.reset()
    q_now = robot.data.joint_pos.detach().float()
    minv, idx = torch.cdist(q_now, qpool).min(dim=1)
    idx_cpu = idx.detach().cpu().numpy()
    match_err = float(minv.max().item())
    la = la_pool[idx]
    # compute locked target from pool last_action using the reset reference
    env.action_manager.process_action(la)
    orig_apply()
    locked_target.copy_(term.joint_target_last.detach())

    finished = torch.zeros(n, dtype=torch.bool, device=device)
    go_ok = torch.zeros(n, dtype=torch.bool, device=device)
    lock_all_ok = torch.ones(n, dtype=torch.bool, device=device)
    succ_t = [-1.0] * n
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    tm = env.termination_manager
    tn = list(getattr(tm, "active_terms", None) or [])
    for k in range(steps):
        t = (k + 1) * dt
        if k < lock_steps:
            a = la
        else:
            if k == lock_steps:
                locked[:] = False
            with torch.no_grad():
                a = pol(obs)
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        fresh = dones & ~finished
        m = compute_metrics(env)
        if k < lock_steps:
            lock_all_ok &= (m["sit_ok"].bool() | finished)
            if k == lock_steps - 1:
                go_ok[:] = m["sit_ok"].bool()
        st = get_state(env)
        for i in torch.nonzero(st.success & ~finished, as_tuple=False).flatten().tolist():
            if succ_t[i] < 0:
                succ_t[i] = round(t, 2)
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
    for i in range(n):
        passed = bool(succ_t[i] > 0 and term_reason[i] in ("running", "time_out"))
        slot = int(idx_cpu[i]); pc = int(pc_pool[slot])
        per.append({"env": i, "pool_slot": slot, "pass_cnt": pc,
                    "lock_all_sit_ok": bool(lock_all_ok[i]),
                    "go_frame_sit_ok": bool(go_ok[i]),
                    "success_s": succ_t[i], "term_reason": term_reason[i],
                    "term_time_s": term_time[i], "PASS": passed})
    npass = sum(1 for e in per if e["PASS"])
    q = [e for e in per if e["go_frame_sit_ok"]]
    nq = sum(1 for e in q if e["PASS"])
    groups = {}
    for g in ("5", "4", "other"):
        sub = [e for e in per if (str(e["pass_cnt"]) if str(e["pass_cnt"]) in ("4", "5") else "other") == g]
        if not sub:
            continue
        sq = [e for e in sub if e["go_frame_sit_ok"]]
        groups[g] = {"n": len(sub), "go_ok": len(sq), "pass_all": sum(1 for e in sub if e["PASS"]),
                     "pass_of_go_ok": sum(1 for e in sq if e["PASS"])}
    res = {
        "checkpoint": checkpoint, "pool": pool, "seed": seed, "episodes": n,
        "lock_s": LOCK_S, "max_match_err": round(match_err, 5),
        "go_frame_sit_ok": int(sum(e["go_frame_sit_ok"] for e in per)),
        "go_frame_fail": int(n - sum(e["go_frame_sit_ok"] for e in per)),
        "lock_all_50_sit_ok": int(sum(e["lock_all_sit_ok"] for e in per)),
        "rise_pass_all": npass, "rise_pass_all_rate": round(npass / max(1, n), 3),
        "rise_pass_of_go_ok": nq, "rise_pass_of_go_ok_rate": round(nq / max(1, len(q)), 3),
        "groups_by_pass_cnt": groups,
        "term_reasons": dict(Counter(e["term_reason"] for e in per)),
        "per_episode": per,
    }
    outp = out or f"eval_outputs/q13_rise_baseline_m1245go_filt5_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[rise_baseline] %s" % json.dumps({k: v for k, v in res.items() if k != "per_episode"}))


if __name__ == "__main__":
    tyro.cli(main)
