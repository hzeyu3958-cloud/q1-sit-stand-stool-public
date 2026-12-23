"""Check Q3 (实验结论 2026-12-23 18:14): from the candidate spawn source
(m399 stand-start -> sit down), give go immediately and test whether m1245 can
rise and hold to 30 s with no termination, >=16/20.

Two stool depths (0.34 / 0.30), 20 episodes each, seed 5.
m399 sits from stand for 2 s (its own sit-down trajectory), then we switch to
m1245 with training-reset rise clock (rise_frames=0, phase=SIT, sit_achieved
=True, go=True). No wait_go gate: go is immediate at the switch.

Strict: success achieved after switch, no termination after switch, 30 s.
"""
import sys, os, json, copy
from collections import Counter
from dataclasses import asdict
from pathlib import Path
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
from sit_stand.mdp.state import get_state, compute_metrics
import evaluate_sit_stand as ev

M399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"
M1245 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245.pt"


def _patch_policy_tensors(policy, state_dict):
    named = list(policy.named_parameters()) + list(policy.named_buffers())
    for ck, ct in state_dict.items():
        for tk, tv in named:
            if tk == ck or tk.endswith("." + ck):
                ct2 = ct.to(device=tv.device, dtype=tv.dtype)
                if tuple(tv.shape) == tuple(ct2.shape):
                    tv.data.copy_(ct2)
                else:
                    tv.data = ct2.clone()
                break


def main(
    rise_checkpoint: str = M1245,
    sit_checkpoint: str = M399,
    seat_depth: float = 0.34,
    seed: int = 5,
    episodes: int = 20,
    sit_seconds: float = 2.0,
    episode_length_s: float = 30.0,
    out: str = "",
):
    device = "cuda:0"
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    ev.apply_stage_defaults(cfg, "rise_a")
    d = ev._load_training_env_yaml(sit_checkpoint, "")
    for key in ("stool", "thresholds"):
        src = d.get(key)
        if isinstance(src, dict):
            dst = getattr(cfg, key)
            for k, v in src.items():
                if hasattr(dst, k):
                    try: setattr(dst, k, v)
                    except Exception: pass
    cfg.stool.seat_depth = float(seat_depth)
    _rs = cfg.events["reset_sit_stand"]
    _rs.params["init_seated"] = False       # m399 stand start
    _rs.params["preset_sit_hold"] = True
    _rs.params.pop("seated_snapshot_file", None)
    _rs.params["stand_snapshot_frac"] = 0.0
    cfg.obs_extras = True
    cfg.wait_go_enabled = False
    # use m1245's training thresholds (rise_a yaml) for the rise phase, but
    # keep stool depth as the swept variable
    d_r = ev._load_training_env_yaml(rise_checkpoint, "")
    for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating",
                "load_shaping", "reference", "wrist_clearance", "leg_clearance",
                "joint_soft_margin"):
        src = d_r.get(key)
        if isinstance(src, dict):
            dst = getattr(cfg, key)
            for k, v in src.items():
                if hasattr(dst, k):
                    try: setattr(dst, k, v)
                    except Exception: pass
    cfg.thresholds = type(cfg.thresholds)(**{**asdict(cfg.thresholds), **d_r.get("thresholds", {})})
    cfg.stool.seat_depth = float(seat_depth)
    cfg.seed = int(seed)
    ev.sync_reward_weights(cfg)
    ev.sync_obs_extras(cfg)
    for g in ("actor", "critic"):
        grp = cfg.observations.get(g)
        if grp is not None:
            for t in ("go_signal",):
                if t in grp.terms: del grp.terms[t]
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.num_envs = int(episodes)
    cfg.auto_reset = False
    for grp in cfg.observations.values():
        grp.enable_corruption = False

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env_wrapped = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(
        env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
        "eval_outputs/_q3_tmp", device,
    )
    runner.load(rise_checkpoint)
    rise_policy = runner.alg.get_policy(); rise_policy.eval()
    ck = torch.load(sit_checkpoint, map_location=device)
    sit_sd = ck.get("actor_state_dict", ck.get("model_state_dict", ck))
    sit_policy = copy.deepcopy(rise_policy)
    _patch_policy_tensors(sit_policy, sit_sd)
    sit_policy.eval()
    rck = torch.load(rise_checkpoint, map_location=device)
    rsd = rck.get("actor_state_dict", rck.get("model_state_dict", rck))
    sit_dim = int(sit_sd["mlp.0.weight"].shape[1])
    rise_dim = int(rsd["mlp.0.weight"].shape[1])
    print(f"[q3] sit_dim={sit_dim} rise_dim={rise_dim} seat_depth={seat_depth}")
    assert sit_dim + 1 == rise_dim, (sit_dim, rise_dim)  # 94 + rise_u = 95

    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    switch_step = int(round(sit_seconds / dt))
    obs, _ = env_wrapped.reset()
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    succ_t = [-1.0] * n
    switched = False
    tm = env.termination_manager
    term_names = list(getattr(tm, "active_terms", None) or [])

    for step in range(steps):
        t = (step + 1) * dt
        st = get_state(env)
        with torch.no_grad():
            if step < switch_step:
                so = obs.clone()
                so["actor"] = obs["actor"][..., :sit_dim]
                actions = sit_policy(so)
            else:
                if not switched:
                    switched = True
                    # training-reset rise clock + immediate go
                    st.go[:] = True
                    st.go_frames[:] = 0
                    st.rise_frames[:] = 0
                    st.rise_progress[:] = 0.0
                    st.phase[:] = 2  # PHASE_SIT
                    st.sit_achieved[:] = True
                    st.sit_frames[:] = int(round(0.5 / dt))
                    m = compute_metrics(env)
                    print(f"[switch] t={t:.2f} sit_ok={[bool(x) for x in m['sit_ok']]}")
                actions = rise_policy(obs)
        obs, rew, dones, extras = env_wrapped.step(actions)
        dones = dones.bool()
        fresh = dones & ~finished
        st = get_state(env)
        for i in torch.nonzero(st.success & ~finished, as_tuple=False).flatten().tolist():
            if succ_t[i] < 0:
                succ_t[i] = round(t, 2)
        if bool(fresh.any()):
            for name in term_names:
                try:
                    v = tm.get_term(name).bool() & fresh
                except Exception:
                    continue
                for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
                    if term_reason[i] == "running":
                        term_reason[i] = name
                        term_time[i] = round(t, 2)
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
        finished = finished | fresh

    env.close()
    per_ep = []
    npass = 0
    for i in range(n):
        died = term_reason[i] not in ("running", "time_out")
        died_after = died and term_time[i] > sit_seconds
        passed = bool(succ_t[i] > 0 and not died_after and term_reason[i] in ("running", "time_out"))
        npass += passed
        per_ep.append({
            "env": i, "success_s": succ_t[i], "term_reason": term_reason[i],
            "term_time_s": term_time[i], "PASS": passed,
        })
    result = {
        "seat_depth": seat_depth, "seed": seed, "episodes": n,
        "sit_checkpoint": sit_checkpoint, "rise_checkpoint": rise_checkpoint,
        "strict_pass": npass, "line": ">=16/20",
        "term_reasons": dict(Counter([e["term_reason"] for e in per_ep])),
        "per_episode": per_ep,
    }
    outp = out or f"eval_outputs/q13_q3_rise_d{seat_depth:.2f}_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_episode"}, indent=2))
    for e in per_ep:
        print("  env%3d succ@%-6s term=%-22s@%-6s -> %s"
              % (e["env"], str(e["success_s"]), e["term_reason"], str(e["term_time_s"]),
                 "PASS" if e["PASS"] else "FAIL"))


if __name__ == "__main__":
    tyro.cli(main)
