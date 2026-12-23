"""m1245 from the NEW 0.30 pool, immediate go (实验结论 2026-12-23 19:42):
two arms, 20 episodes each, seed 5:
  restored : pool state incl. last_action + delay buffers (via patched reset)
  zero     : action_manager.action=0 and delay buffers reset (m1245 training-reset
             style spawn, where last_action=0 / empty delay history)
Strict pass = success (rise+stand) and no termination and reaches 30 s.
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

M1245 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245.pt"
POOL = "logs/stage1a/seated_snapshots_sit030_v2.npz"


def main(
    checkpoint: str = M1245,
    pool: str = POOL,
    mode: str = "restored",   # restored | zero
    stand_start: bool = False,  # m1245 from standing (no pool): who sits down?
    seed: int = 5,
    episodes: int = 20,
    episode_length_s: float = 30.0,
    out: str = "",
):
    device = "cuda:0"
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    ev.apply_stage_defaults(cfg, "rise_a")
    d = ev._load_training_env_yaml(checkpoint, "")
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
    if "arm_waist_action_scale" in d:
        cfg.arm_waist_action_scale = float(d["arm_waist_action_scale"]); ev.sync_action_scale(cfg)
    if "arm_action_scale" in d:
        cfg.arm_action_scale = float(d["arm_action_scale"]); ev.sync_action_scale(cfg)
    if "obs_extras" in d:
        _oe = d["obs_extras"]
        cfg.obs_extras = _oe if isinstance(_oe, bool) else str(_oe).strip().lower() in ("1", "true", "yes")
    if "pitch_ema_tau_s" in d:
        cfg.pitch_ema_tau_s = float(d["pitch_ema_tau_s"])
    if "stand_final_bias_enabled" in d:
        cfg.stand_final_bias_enabled = bool(d["stand_final_bias_enabled"])
    if "stand_final_ref_bias" in d:
        _b = d["stand_final_ref_bias"]
        cfg.stand_final_ref_bias = dict(_b) if _b else {}
    for _k in ("wait_go_min_s", "wait_go_max_s", "early_leave_weight"):
        if _k in d:
            try: setattr(cfg, _k, float(d[_k]))
            except Exception: pass
    _rs = cfg.events["reset_sit_stand"]
    _rs.params["init_seated"] = (not stand_start)
    _rs.params["preset_sit_hold"] = True
    if stand_start:
        _rs.params.pop("seated_snapshot_file", None)
    else:
        _rs.params["seated_snapshot_file"] = pool
    _rs.params["stand_snapshot_frac"] = 0.0
    import inspect as _insp
    _fn_params = _insp.signature(_rs.func).parameters if hasattr(_rs, "func") else {}
    for _k in ("seated_q_noise", "seated_qd_noise", "seated_vel_noise"):
        if _k in _fn_params:
            _rs.params[_k] = 0.0
    cfg.obs_extras = True
    cfg.wait_go_enabled = False   # immediate go (m1245 training regime)
    ev.sync_reward_weights(cfg); ev.sync_obs_extras(cfg)
    for g in ("actor", "critic"):
        grp = cfg.observations.get(g)
        if grp is not None and "go_signal" in grp.terms:
            del grp.terms["go_signal"]
    if "rise_attempt_failed" in cfg.terminations:
        del cfg.terminations["rise_attempt_failed"]
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.num_envs = int(episodes)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for grp in cfg.observations.values():
        grp.enable_corruption = False

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_poe_tmp", device)
    runner.load(checkpoint)
    pol = runner.alg.get_policy(); pol.eval()
    st = get_state(env)
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    obs, _ = wr.reset()
    if mode == "zero":
        env.action_manager.action[:] = 0.0
        robot = env.scene["robot"]
        for a in getattr(robot, "actuators", []):
            dbs = getattr(a, "_delay_buffers", None)
            if not dbs:
                continue
            for db in dbs.values():
                db._buffer.reset()
                db._current_lags[:] = 0
                db._step_count[:] = 0
                db._phase_offsets[:] = 0
        env.observation_manager._obs_buffer = None
        obs = wr.get_observations()
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    ret = torch.zeros(n, device=env.device)
    tm = env.termination_manager
    tnames = list(getattr(tm, "active_terms", None) or [])
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    succ_t = [-1.0] * n
    steps = int(round(episode_length_s / dt))
    for k in range(steps):
        t = (k + 1) * dt
        with torch.no_grad():
            a = pol(obs)
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        fresh = dones & ~finished
        ret += rew * (~finished).float()
        st = get_state(env)
        for i in torch.nonzero(st.success & ~finished, as_tuple=False).flatten().tolist():
            if succ_t[i] < 0:
                succ_t[i] = round(t, 2)
        if bool(fresh.any()):
            for nm in tnames:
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
        finished = finished | fresh
    env.close()
    per = []
    npass = 0
    for i in range(n):
        passed = bool(succ_t[i] > 0 and term_reason[i] in ("running", "time_out"))
        npass += passed
        per.append({"env": i, "success_s": succ_t[i], "term_reason": term_reason[i],
                    "term_time_s": term_time[i], "PASS": passed})
    result = {"checkpoint": checkpoint, "pool": pool, "mode": mode, "seed": seed,
              "episodes": n, "strict_pass": npass, "line": ">=16/20",
              "term_reasons": dict(Counter([e["term_reason"] for e in per])),
              "per_episode": per}
    outp = out or ("eval_outputs/q13_stand_start_m1245_s%d_n%d.json" % (seed, n) if stand_start else f"eval_outputs/q13_pool_onset_m1245_{mode}_s{seed}_n{n}.json")
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("[onset:%s] strict_pass=%d/%d terms=%s" % (mode, npass, n, result["term_reasons"]))
    for e in per:
        if not e["PASS"]:
            print("   FAIL env%2d succ=%-5s term=%-22s@%s" % (e["env"], str(e["success_s"]), e["term_reason"], e["term_time_s"]))


if __name__ == "__main__":
    tyro.cli(main)
