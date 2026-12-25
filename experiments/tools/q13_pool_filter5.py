"""Pool filter v5 (实验结论 2026-12-24 14:41): evaluate every pool slot
5 times in slot order with deterministic slot selection, keep pass_count>=4/5.

Criterion (same relaxed rule):
  frames 0..3: only contact-type (seat_contact / support_frac / both_feet) may
               fail; geometry+velocity (tilt, dxy, penetration, forbidden,
               pelvis_z>=min, joint_vel<=max) must all pass;
  frames 4..49: full sit_ok every frame.

Deterministic slot order is forced by patching torch.randint during env.reset
(the snapshot picker calls torch.randint(0, n_pool, (m,))).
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
from sit_stand.mdp.state import compute_metrics
from experiments.tools.q13_lock_ab import build_cfg, NEW_POOL

OUT_POOL = "logs/stage1a/seated_snapshots_sit030_v2_filt5.npz"
OUT_JSON = "eval_outputs/q13_pool_filter5.json"

_POOL_TOTAL = 882
_CUR_IDS = {"ids": None}
_ORIG_RANDINT = torch.randint


def _patched_randint(*args, **kwargs):
    if len(args) >= 3:
        low, high, size = args[0], args[1], args[2]
        if (isinstance(low, int) and isinstance(high, int)
                and low == 0 and high == _POOL_TOTAL
                and isinstance(size, (tuple, list)) and len(size) == 1):
            ids = _CUR_IDS["ids"]
            m = int(size[0])
            if ids is not None and len(ids) >= m:
                return torch.tensor(ids[:m], dtype=torch.long)
    return _ORIG_RANDINT(*args, **kwargs)


def main(n_envs: int = 126, reps: int = 5, seat_depth: float = 0.30):
    device = "cuda:0"
    global _POOL_TOTAL
    pool = np.load(NEW_POOL)
    n_total = int(pool["qpos"].shape[0])
    _POOL_TOTAL = n_total
    qpool = torch.tensor(pool["qpos"], device=device, dtype=torch.float32)
    th_dxy = 0.10
    th_tilt = 0.45
    th_pen = 0.06
    th_zmin = 0.18
    th_jv = 12.0
    th_support = 0.20
    slots = list(range(n_total))
    slot_rep = {s: [] for s in slots}       # list of dict per rep
    match_errs = []
    torch.randint = _patched_randint
    try:
        for b0 in range(0, n_total, n_envs):
            batch = slots[b0:b0 + n_envs]
            n = len(batch)
            cfg = build_cfg("snapshot", seat_depth, n, 5, 2.0)
            cfg.terminations = {}
            # tighten threshold constants from cfg if present
            th = cfg.thresholds
            th_dxy = float(th.sit_xy_max); th_tilt = float(th.sit_tilt_max)
            th_pen = float(th.max_seat_penetration); th_zmin = float(th.min_pelvis_height)
            th_jv = float(th.max_joint_velocity); th_support = float(th.support_frac_min)
            env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
            wr = RslRlVecEnvWrapper(env)
            robot = env.scene["robot"]
            term = env.action_manager.get_term("joint_pos")
            orig_apply = term.apply_actions
            locked_target = torch.zeros(n, 22, device=device)

            def patched_apply():
                orig_apply()
                term.joint_target_last = locked_target.clone()
                term._entity.set_joint_position_target(locked_target, joint_ids=term._target_ids)

            term.apply_actions = patched_apply
            dt = float(env.step_dt)
            steps = int(round(1.0 / dt))
            nf4 = 4
            zero = torch.zeros(n, 22, device=device)
            q_exp = qpool[torch.tensor(batch, device=device)]
            la_exp = torch.tensor(pool["last_action"][batch], device=device, dtype=torch.float32)
            for rep in range(reps):
                # The only stochastic source during the locked hold is the
                # actuator delay-lag sampling (DelayBuffer draws from global
                # torch RNG at every physics substep; env.reset does not reseed
                # it).  Fix one RNG stream per rep so the 5 reps are
                # reproducible and identical across slots.
                torch.manual_seed(1717 + 97 * rep)
                _CUR_IDS["ids"] = list(batch)
                wr.reset()
                q_now = robot.data.joint_pos.detach().float()
                merr = float((q_now - q_exp).abs().max().item())
                match_errs.append(merr)
                la = la_exp
                env.action_manager.process_action(la)
                orig_apply()
                locked_target.copy_(term.joint_target_last.detach())
                sit_mat = torch.zeros((n, steps), dtype=torch.bool, device=device)
                geo_ok_mat = torch.ones((n,), dtype=torch.bool, device=device)
                cond_fail_cnt = torch.zeros((n, 9), dtype=torch.int, device=device)
                for step in range(steps):
                    wr.step(zero)
                    m = compute_metrics(env)
                    sit_mat[:, step] = m["sit_ok"].bool()
                    if step < nf4:
                        tilt_ok = m["torso_tilt"] < th_tilt
                        dxy_ok = m["dxy"] < th_dxy
                        pen_ok = m["seat_penetration"] <= th_pen
                        forb_ok = ~(m["forbidden_torso_contact"].bool() | m["forbidden_leg_contact"].bool())
                        z_ok = m["pelvis_z"].float() >= th_zmin
                        jv_ok = robot.data.joint_vel.abs().max(dim=-1).values <= th_jv
                        geo_ok_mat &= tilt_ok & dxy_ok & pen_ok & forb_ok & z_ok & jv_ok
                        cond_fail_cnt[:, 0] += (~m["seat_contact"].bool()).int()
                        cond_fail_cnt[:, 1] += (~(m["support_frac"].float() >= th_support)).int()
                        cond_fail_cnt[:, 2] += (~m["both_feet"].bool()).int()
                        cond_fail_cnt[:, 3] += (~tilt_ok).int()
                        cond_fail_cnt[:, 4] += (~dxy_ok).int()
                        cond_fail_cnt[:, 5] += (~pen_ok).int()
                        cond_fail_cnt[:, 6] += (~forb_ok).int()
                        cond_fail_cnt[:, 7] += (~z_ok).int()
                        cond_fail_cnt[:, 8] += (~jv_ok).int()
                sto = sit_mat.detach().cpu().numpy()
                geo_ok = geo_ok_mat.detach().cpu().numpy()
                cf = cond_fail_cnt.detach().cpu().numpy()
                for i, slot in enumerate(batch):
                    tail_ok = bool(sto[i, 4:].all())
                    passed = bool(geo_ok[i] and tail_ok)
                    slot_rep[slot].append({
                        "rep": rep, "pass": passed,
                        "geo_ok": bool(geo_ok[i]),
                        "tail_ok": tail_ok,
                        "strict": bool(sto[i].all()),
                        "first_false_s": float(np.argmin(sto[i]) * dt) if not sto[i].all() else -1.0,
                        "cond_fail_first4": {
                            "seat_contact": int(cf[i, 0]), "support_frac": int(cf[i, 1]),
                            "both_feet": int(cf[i, 2]), "tilt": int(cf[i, 3]),
                            "dxy": int(cf[i, 4]), "penetration": int(cf[i, 5]),
                            "forbidden": int(cf[i, 6]), "pelvis_low": int(cf[i, 7]),
                            "joint_vel": int(cf[i, 8]),
                        },
                    })
            env.close()
    finally:
        torch.randint = _ORIG_RANDINT

    pass_cnt = np.array([sum(1 for r in slot_rep[s] if r["pass"]) for s in slots], dtype=np.int8)
    strict_cnt = np.array([sum(1 for r in slot_rep[s] if r["strict"]) for s in slots], dtype=np.int8)
    dist = {str(k): int((pass_cnt == k).sum()) for k in range(reps + 1)}
    # per-rep pass rates (check drift across reps)
    rep_rates = [round(float(np.mean([slot_rep[s][r]["pass"] for s in slots])), 4) for r in range(reps)]
    # first4 geo fail stats (over all reps)
    geo_fail_reps = sum(1 for s in slots for r in slot_rep[s] if not r["geo_ok"])
    cond_totals = Counter()
    for s in slots:
        for r in slot_rep[s]:
            for k, v in r["cond_fail_first4"].items():
                if v > 0:
                    cond_totals[k] += 1
    # save filtered pool: pass_cnt >= 4
    keep = np.where(pass_cnt >= 4)[0]
    out = {}
    for k in pool.files:
        arr = pool[k]
        if arr.ndim >= 1 and arr.shape[0] == n_total:
            out[k] = arr[keep]
        else:
            out[k] = arr
    out["pass_cnt"] = pass_cnt[keep].astype(np.int8)
    out["src_index"] = keep.astype(np.int32)
    np.savez(OUT_POOL, **out)
    summary = {
        "pool": NEW_POOL, "total_states": n_total, "reps_per_slot": reps,
        "pass_distribution": dist,
        "kept_ge4": int(len(keep)),
        "kept_ge4_rate": round(len(keep) / n_total, 4),
        "strict_all5": int((strict_cnt == reps).sum()),
        "strict_any": int((strict_cnt >= 1).sum()),
        "rep_pass_rates": rep_rates,
        "max_match_err": round(max(match_errs), 5) if match_errs else None,
        "geo_fail_reps": geo_fail_reps,
        "cond_fail_reps_any": dict(cond_totals),
        "out_pool": OUT_POOL,
    }
    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_JSON).write_text(json.dumps({
        "summary": summary,
        "pass_cnt": pass_cnt.tolist(),
        "strict_cnt": strict_cnt.tolist(),
        "per_slot_reps": {str(s): slot_rep[s] for s in slots},
    }, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    tyro.cli(main)
