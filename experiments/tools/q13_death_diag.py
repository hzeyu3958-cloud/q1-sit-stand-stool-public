"""q13 death diagnosis v2 for rise13c model_1294 (实验结论 2026-12-23 15:30).

v2 FIX: v1 built the env via make_sit_stand_env_cfg("rise_a") WITHOUT the
training env.yaml -- a different (easier) environment than the official
acceptance, so its 39/40 result was invalid. v2 builds the cfg through the
exact same path as scripts/evaluate_sit_stand.py (load_env_cfg ->
apply_stage_defaults -> full training yaml application), so death times,
termination reasons and reward buckets reflect the REAL acceptance env.

Forensics (no training):
  1. Death times + termination reasons, split pre-go vs post-go.
  2. Per-episode return bucketed by go (wait) time -- is the training-reward
     uptick (+220) coming mostly from early-go episodes?
  3. go_mode=fixed15 mirrors acceptance (go=15 s); go_mode=train samples
     U(1,18) like training to expose wait-time dependence.
"""
import sys, os, json
from collections import Counter
from dataclasses import asdict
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
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state
import evaluate_sit_stand as ev  # reuses load_env_cfg / apply_stage_defaults / _load_training_env_yaml


def main(
    checkpoint: str,
    seed: int = 42,
    episodes: int = 20,
    episode_length_s: float = 30.0,
    go_mode: str = "fixed15",   # fixed15 | train
    out: str = "logs/stage1a/q13_death_diag_v2.json",
):
    assert go_mode in ("fixed15", "train"), go_mode
    device = "cuda:0"
    # ---- cfg construction: EXACT same path as evaluate_sit_stand.main ----
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    from sit_stand.config import SitStandEnvCfg
    assert isinstance(cfg, SitStandEnvCfg)
    ev.apply_stage_defaults(cfg, "rise_a")
    _rs = cfg.events.get("reset_sit_stand")
    if _rs is None:
        raise SystemExit("reset_sit_stand event missing")
    _rs.params["init_seated"] = True
    _rs.params["preset_sit_hold"] = True
    _rs.params["seated_snapshot_file"] = "logs/stage1a/seated_snapshots_m399.npz"
    # ---- training env.yaml application (verbatim block) ----
    applied = {}
    train_env_yaml = ev._load_training_env_yaml(checkpoint, "")
    if not train_env_yaml:
        raise SystemExit("training env.yaml not found next to checkpoint")
    for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating",
                "load_shaping", "reference", "thresholds", "wrist_clearance",
                "leg_clearance", "joint_soft_margin", "stool"):
        src = train_env_yaml.get(key)
        if isinstance(src, dict):
            dst = getattr(cfg, key)
            for k, v in src.items():
                if hasattr(dst, k):
                    try:
                        setattr(dst, k, v)
                        applied[f"{key}.{k}"] = "yaml"
                    except Exception:
                        pass
    if isinstance(train_env_yaml.get("decimation"), (int, float)):
        cfg.decimation = int(train_env_yaml["decimation"])
    if "arm_waist_action_scale" in train_env_yaml:
        cfg.arm_waist_action_scale = float(train_env_yaml["arm_waist_action_scale"])
        ev.sync_action_scale(cfg)
    if "arm_action_scale" in train_env_yaml:
        cfg.arm_action_scale = float(train_env_yaml["arm_action_scale"])
        ev.sync_action_scale(cfg)
    if "obs_extras" in train_env_yaml:
        _oe = train_env_yaml["obs_extras"]
        cfg.obs_extras = _oe if isinstance(_oe, bool) else str(_oe).strip().lower() in ("1", "true", "yes")
    if "pitch_ema_tau_s" in train_env_yaml:
        cfg.pitch_ema_tau_s = float(train_env_yaml["pitch_ema_tau_s"])
    if "stand_final_bias_enabled" in train_env_yaml:
        cfg.stand_final_bias_enabled = bool(train_env_yaml["stand_final_bias_enabled"])
    if "stand_final_ref_bias" in train_env_yaml:
        _b = train_env_yaml["stand_final_ref_bias"]
        cfg.stand_final_ref_bias = dict(_b) if _b else {}
    if "wait_go_enabled" in train_env_yaml:
        cfg.wait_go_enabled = bool(train_env_yaml["wait_go_enabled"])
    for _k in ("wait_go_min_s", "wait_go_max_s", "early_leave_weight"):
        if _k in train_env_yaml:
            try:
                setattr(cfg, _k, float(train_env_yaml[_k]))
            except Exception:
                pass
    if not bool(getattr(cfg, "wait_go_enabled", False)):
        raise SystemExit("wait_go_enabled must be on for rise13 checkpoints")
    if go_mode == "fixed15":
        cfg.wait_go_fixed_s = 15.0
    else:
        cfg.wait_go_fixed_s = 0.0
    ev.sync_reward_weights(cfg)
    ev.sync_obs_extras(cfg)
    if str(train_env_yaml.get("stage", "")) == "rise_a" and bool(cfg.obs_extras):
        from sit_stand.config import ObservationTermCfg as _OTC
        from sit_stand.mdp import observations as _obs_mod
        for _gname in ("actor", "critic"):
            _grp = cfg.observations.get(_gname)
            if _grp is not None and "rise_u" not in _grp.terms:
                _grp.terms["rise_u"] = _OTC(func=_obs_mod.rise_u, params={})
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.num_envs = int(episodes)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for group in cfg.observations.values():
        group.enable_corruption = False

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env_wrapped = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(
        env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
        str(Path(out).parent / "_q13_diag_tmp"), device,
    )
    runner.load(checkpoint)
    policy = runner.alg.get_policy()
    policy.eval()
    st = get_state(env)
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))

    obs, _ = env_wrapped.reset()
    go_t = (st.go_frames.float() * dt).tolist()
    # 记录 16:57 ruling: record per-env seated snapshot fingerprint + death-joint names
    _snap_ref = st.snap_seated_joint_pos.detach().cpu().numpy()[:, :12].round(4).tolist()
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    ret = torch.zeros(n, device=env.device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    _viol_by_env = {}
    succ = torch.zeros(n, dtype=torch.bool, device=env.device)
    tm = env.termination_manager
    term_names = list(getattr(tm, "active_terms", None) or [])

    for step in range(steps):
        with torch.no_grad():
            actions = policy.act_inference(obs) if hasattr(policy, "act_inference") else policy(obs)
        obs, rew, dones, extras = env_wrapped.step(actions)
        dones = dones.bool()
        fresh = dones & ~finished
        ret += rew * (~finished).float()
        succ = succ | (st.success & ~finished)
        if bool(fresh.any()):
            for name in term_names:
                try:
                    v = tm.get_term(name).bool() & fresh
                except Exception:
                    continue
                for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
                    if term_reason[i] == "running":
                        term_reason[i] = name
                        term_time[i] = round((step + 1) * dt, 2)
                        if name == "joint_soft_limit":
                            _robot = env.scene["robot"]
                            _q = _robot.data.joint_pos[i].detach().cpu()
                            _lo = _robot.data.soft_joint_pos_limits[i, :, 0].detach().cpu()
                            _hi = _robot.data.soft_joint_pos_limits[i, :, 1].detach().cpu()
                            _jn = list(_robot.joint_names)
                            _viol = [(_jn[k], round(float(_q[k]), 3), round(float(_lo[k]), 3), round(float(_hi[k]), 3)) for k in range(len(_jn)) if _q[k] < _lo[k] - 1e-4 or _q[k] > _hi[k] + 1e-4]
                            _viol_by_env[i] = _viol
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
        finished = finished | fresh

    env.close()
    per_env = []
    for i in range(n):
        reason = term_reason[i]
        died = reason not in ("running", "time_out")
        per_env.append({
            "env": i,
            "go_s": round(float(go_t[i]), 2),
            "death_s": term_time[i],
            "reason": reason,
            "viol_joints": _viol_by_env.get(i, []),
            "snap_ref": _snap_ref[i] if not died else _snap_ref[i],
            "pre_go": bool(died and 0.0 <= term_time[i] < go_t[i]),
            "ret": round(float(ret[i]), 2),
            "success": bool(succ[i]),
        })
    pre_go = [p for p in per_env if p["pre_go"]]
    post_go_death = [p for p in per_env if p["reason"] not in ("running", "time_out") and not p["pre_go"]]
    bins = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 18), (18, 99)]
    buckets = {}
    for lo, hi in bins:
        sel = [p for p in per_env if lo <= p["go_s"] < hi]
        if not sel:
            continue
        buckets["[%d,%d)" % (lo, hi)] = {
            "n": len(sel),
            "mean_ret": round(float(np.mean([p["ret"] for p in sel])), 2),
            "survive_to_go_frac": round(sum(1 for p in sel if not p["pre_go"]) / len(sel), 3),
            "success_rate": round(sum(1 for p in sel if p["success"]) / len(sel), 3),
        }
    death_times = [p["death_s"] for p in per_env if p["death_s"] >= 0]
    result = {
        "checkpoint": checkpoint, "seed": seed, "n": n, "go_mode": go_mode,
        "applied_from_yaml_count": len(applied),
        "pre_go_deaths": len(pre_go),
        "post_go_deaths": len(post_go_death),
        "survived_full": sum(1 for p in per_env if p["reason"] in ("running", "time_out")),
        "survived_to_go": sum(1 for p in per_env if not p["pre_go"]),
        "success_envs": int(succ.sum()),
        "term_reasons": dict(Counter([p["reason"] for p in per_env])),
        "pre_go_death_times": [p["death_s"] for p in pre_go],
        "post_go_death_times": [p["death_s"] for p in post_go_death],
        "median_death_s": float(np.median(death_times)) if death_times else None,
        "ret_buckets_by_go": buckets,
        "per_env": per_env,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_env"}, indent=2))
    print("\nper-env (go_s | death_s | reason | ret | success):")
    for p in per_env:
        print("  env%3d go=%5.1f death=%6.1f %-24s ret=%9.2f succ=%s"
              % (p["env"], p["go_s"], p["death_s"], p["reason"], p["ret"], p["success"]))


if __name__ == "__main__":
    tyro.cli(main)
