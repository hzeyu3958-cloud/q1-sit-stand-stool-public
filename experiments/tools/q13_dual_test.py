"""D test (实验结论 2026-12-23 17:19): 1393 sits&waits 15s -> switch to
model_1245 for the rise. No training.

Rationale: the 399->1245 fallback failed because 399's seated pose was OOD for
1245's deep-snapshot rise. 1393 is on the SAME training line as 1245 (rise13
series, deep snapshot pool, anchored wait ref) and on seed7 its wait has ZERO
pre-go deaths, so its seated state at go should match what 1245's rise expects.

Switch semantics = m1245 training-reset values: the wait_go gate holds
rise_frames/phase at reset values during the wait and releases them exactly at
t=go; the ref clock starts from 0 at the switch.

obs handling: env keeps the go_signal term (1393 is a 96-dim checkpoint with
go as the LAST column); during the sit phase 1393 gets the FULL obs vector;
after the switch 1245 gets obs[..., :95] (its native 95-dim input, go column
stripped). rise_u is present in both.

Strict criteria (acceptance protocol):
  wait : sit_ok continuous from 0.5 s settle grace to go; seat never left.
  post : success after go, NO termination after the switch, reaches 30 s.

Usage:
  python q13_dual_test.py --seed 7 --episodes 20
"""
import sys, os, json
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
from sit_stand.mdp.state import compute_metrics, get_state
import evaluate_sit_stand as ev

RISE_DEFAULT = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245.pt"
SIT_DEFAULT = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_15-48-12_s1a_rise13d/model_1393.pt"


def _patch_policy_tensors(policy, state_dict):
    patched = []
    named = list(policy.named_parameters()) + list(policy.named_buffers())
    for ck, ct in state_dict.items():
        for tk, tv in named:
            if tk == ck or tk.endswith("." + ck):
                ct2 = ct.to(device=tv.device, dtype=tv.dtype)
                if tuple(tv.shape) == tuple(ct2.shape):
                    tv.data.copy_(ct2)
                else:
                    tv.data = ct2.clone()
                patched.append(f"{tk}<-{ck}")
                break
    return patched


def main(
    sit_checkpoint: str = SIT_DEFAULT,   # 1393: sits and waits, 96-dim obs
    rise_checkpoint: str = RISE_DEFAULT, # 1245: native rise+stand, 95-dim obs
    seed: int = 7,
    episodes: int = 20,
    sit_seconds: float = 15.0,
    episode_length_s: float = 30.0,
    settle_grace_s: float = 0.5,
    out: str = "",
):
    device = "cuda:0"
    # ---- cfg construction: EXACT same path as evaluate_sit_stand / q13_death_diag ----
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
    applied = {}
    train_env_yaml = ev._load_training_env_yaml(sit_checkpoint, "")
    if not train_env_yaml:
        raise SystemExit("training env.yaml not found next to sit checkpoint")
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
    # acceptance go: exactly at sit_seconds (mirrors fixed15)
    cfg.wait_go_fixed_s = float(sit_seconds)
    ev.sync_reward_weights(cfg)
    ev.sync_obs_extras(cfg)
    if str(train_env_yaml.get("stage", "")) == "rise_a" and bool(cfg.obs_extras):
        from sit_stand.config import ObservationTermCfg as _OTC
        from sit_stand.mdp import observations as _obs_mod
        for _gname in ("actor", "critic"):
            _grp = cfg.observations.get(_gname)
            if _grp is not None and "rise_u" not in _grp.terms:
                _grp.terms["rise_u"] = _OTC(func=_obs_mod.rise_u, params={})
    # go_signal term REMOVED so the env obs stays at 1245's native 95 dims
    # (runner.load(1245) requires the exact shape). The sit phase re-appends
    # the go column manually: before go the value is -1 by construction
    # (observations.go_signal: st.go*2-1, last column). 1393's obs normalizer
    # is overwritten to 96-dim by the weight patch, so the appended column
    # flows through its own mean0/var1 normalization as in its training.
    for _gname in ("actor", "critic"):
        _grp = cfg.observations.get(_gname)
        if _grp is not None and "go_signal" in _grp.terms:
            del _grp.terms["go_signal"]
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.num_envs = int(episodes)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    for group in cfg.observations.values():
        group.enable_corruption = False

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env_wrapped = RslRlVecEnvWrapper(env)
    tmp = Path("eval_outputs/_q13_dual_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    runner = MjlabOnPolicyRunner(
        env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(tmp), device,
    )
    runner.load(rise_checkpoint)
    rise_policy = runner.alg.get_policy()
    rise_policy.eval()

    # sit policy: clone the net, load 1393 weights (96-dim first layer replaces
    # the 95-dim one via the shape-mismatch path in _patch_policy_tensors)
    import copy as _copy
    ck = torch.load(sit_checkpoint, map_location=device)
    sit_sd = ck.get("actor_state_dict", ck.get("model_state_dict", ck))
    sit_obs_dim = int(sit_sd["mlp.0.weight"].shape[1])
    rise_obs_dim = None
    rck = torch.load(rise_checkpoint, map_location=device)
    rsd = rck.get("actor_state_dict", rck.get("model_state_dict", rck))
    rise_obs_dim = int(rsd["mlp.0.weight"].shape[1])
    sit_policy = _copy.deepcopy(rise_policy)
    _patch_policy_tensors(sit_policy, sit_sd)
    sit_policy.eval()
    print(f"[sit] {sit_checkpoint} obs_dim={sit_obs_dim}")
    print(f"[rise] {rise_checkpoint} obs_dim={rise_obs_dim}")
    assert sit_obs_dim == rise_obs_dim + 1, (sit_obs_dim, rise_obs_dim)

    st = get_state(env)
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    go_s = float(sit_seconds)
    grace_s = float(settle_grace_s)

    obs, _ = env_wrapped.reset()
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    ret = torch.zeros(n, device=env.device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    succ_t = [-1.0] * n
    sit_ok_first_t = [-1.0] * n
    wait_broken = [None] * n
    seat_left = [None] * n
    switched = False
    tm = env.termination_manager
    term_names = list(getattr(tm, "active_terms", None) or [])

    for step in range(steps):
        t = (step + 1) * dt
        st = get_state(env)
        with torch.no_grad():
            if t <= go_s:
                so = obs.clone()
                go_col = torch.full((*obs["actor"].shape[:-1], 1), -1.0,
                                    device=obs["actor"].device, dtype=obs["actor"].dtype)
                so["actor"] = torch.cat([obs["actor"], go_col], dim=-1)
                actions = sit_policy(so)  # 96-dim obs incl. re-appended go column
            else:
                if not switched:
                    switched = True
                    print(f"[switch] all envs -> rise policy at t={t:.2f}")
                actions = rise_policy(obs)  # native 95-dim obs
        obs, rew, dones, extras = env_wrapped.step(actions)
        dones = dones.bool()
        fresh = dones & ~finished
        ret += rew * (~finished).float()
        st = get_state(env)
        m = compute_metrics(env)
        sit_ok = m["sit_ok"]
        seat = m["seat_contact"]
        succ_now = st.success & ~finished
        for i in range(n):
            if finished[i]:
                continue
            if succ_now[i] and succ_t[i] < 0 and t > go_s:
                succ_t[i] = round(t, 2)
            if t <= go_s:
                if t > grace_s:
                    if sit_ok_first_t[i] < 0 and bool(sit_ok[i]):
                        sit_ok_first_t[i] = round(t, 2)
                    if sit_ok_first_t[i] >= 0 and not bool(sit_ok[i]) and wait_broken[i] is None:
                        wait_broken[i] = (round(t, 2), "sit_ok")
                if not bool(seat[i]) and seat_left[i] is None and t > grace_s:
                    seat_left[i] = round(t, 2)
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
    # ---- verdicts (acceptance protocol) ----
    per_ep = []
    npass = 0
    for i in range(n):
        died = term_reason[i] not in ("running", "time_out")
        pre_go_death = died and 0 < term_time[i] <= go_s
        post_go_death = died and term_time[i] > go_s
        wait_ok = (
            sit_ok_first_t[i] >= 0
            and wait_broken[i] is None
            and seat_left[i] is None
            and not pre_go_death
        )
        post_ok = succ_t[i] > 0 and not post_go_death and term_reason[i] in ("running", "time_out")
        passed = bool(wait_ok and post_ok)
        npass += passed
        per_ep.append({
            "env": i,
            "sit_ok_first_s": sit_ok_first_t[i],
            "wait_broken": wait_broken[i],
            "seat_left_s": seat_left[i],
            "success_s": succ_t[i],
            "term_reason": term_reason[i],
            "term_time_s": term_time[i],
            "ret": round(float(ret[i]), 2),
            "pre_go_death": pre_go_death,
            "post_go_death": post_go_death,
            "wait_ok": wait_ok,
            "post_ok": post_ok,
            "PASS": passed,
        })
    result = {
        "sit_checkpoint": sit_checkpoint,
        "rise_checkpoint": rise_checkpoint,
        "seed": seed,
        "episodes": n,
        "sit_seconds": go_s,
        "episode_length_s": episode_length_s,
        "strict_pass": npass,
        "line": ">=16/20",
        "wait_fail": sum(1 for e in per_ep if not e["wait_ok"]),
        "post_fail": sum(1 for e in per_ep if e["wait_ok"] and not e["post_ok"]),
        "term_reasons": dict(Counter([e["term_reason"] for e in per_ep])),
        "per_episode": per_ep,
    }
    outp = out or f"eval_outputs/q13_dual_1393_1245_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_episode"}, indent=2))
    for e in per_ep:
        print("  env%3d sitok@%5.2f broken=%-18s seat_left=%-5s succ@%-6s term=%-22s@%-6s -> %s"
              % (e["env"], e["sit_ok_first_s"], str(e["wait_broken"]), str(e["seat_left_s"]),
                 str(e["success_s"]), e["term_reason"], str(e["term_time_s"]),
                 "PASS" if e["PASS"] else "FAIL"))


if __name__ == "__main__":
    tyro.cli(main)
