"""Fallback dual-policy strict validation (实验结论 2026-12-23 15:30).

model_399 (94-dim sit master) sits and holds 0-15 s, then switch to
model_1245 (95-dim rise_a master) which executes its trained rise+stand.
Switch semantics = training-reset values: rise_frames frozen at 0 during the
wait window (ref clock anchored at the seated start), released at the switch.

Strict criteria (same protocol as the rise13 single-policy acceptance):
  wait  : sit_ok continuous from 0.5 s settle grace to the go time;
          seat never left (seat_contact continuous 0..go)
  post  : success achieved after go, NO termination after the switch
          (time_out excluded), episode reaches 30 s.
  rise_attempt_failed termination is REMOVED at cfg level (it would fire
  during the deliberate 15 s wait because sit_achieved=True from the
  snapshot reset); the manual post-go criteria replace its guard.

Usage:
  python q_fb_dual_eval.py --seed 42 --episodes 20
  python q_fb_dual_eval.py --seed 123 --episodes 20
"""
import sys, os, json, copy
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import yaml

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)

import tyro
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import compute_metrics, get_state, _cfg_parts


class _AnyTagLoader(yaml.SafeLoader):
    pass


def _any_python_tag(loader, _tag_suffix, node):
    if isinstance(node, yaml.ScalarNode):
        return None
    if isinstance(node, yaml.SequenceNode):
        return [None] * len(node.value)
    return None


_AnyTagLoader.add_multi_constructor("tag:yaml.org,2002:python/", _any_python_tag)

TASK = "Q1-SitStand-Stool-v0"


def _load_training_env_yaml(checkpoint: str) -> dict | None:
    p = Path(checkpoint)
    if not p.is_absolute():
        p = Path(REPO) / p
    y = p.parent / "params" / "env.yaml"
    if not y.exists():
        return None
    try:
        return yaml.load(y.read_text(encoding="utf-8"), Loader=_AnyTagLoader) or {}
    except Exception:
        return None


def _patch_policy_tensors(policy, state_dict) -> list[str]:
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
    rise_checkpoint: str = "logs/rsl_rl/q1_sit_stand_stool/2026-12-23_10-25-17_s1a_rise12/model_1245.pt",
    sit_checkpoint: str = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt",
    seed: int = 42,
    episodes: int = 20,
    sit_seconds: float = 15.0,
    episode_length_s: float = 30.0,
    settle_grace_s: float = 0.5,
    stand_snapshot_frac: float = 0.7,
    out: str = "",
):
    cfg = make_sit_stand_env_cfg("rise_a", play=False)
    cfg.scene.num_envs = int(episodes)
    cfg.sim.nconmax = 100
    cfg.sim.njmax = 200
    cfg.episode_length_s = float(episode_length_s)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    cfg.arm_action_scale = 0.10
    cfg.pitch_ema_tau_s = 4.0
    cfg.soft_limit_terminate = True
    if "rise_attempt_failed" in cfg.terminations:
        del cfg.terminations["rise_attempt_failed"]
    # Spawn BOTH policies' native seated pose: rise12/1245 training reset used
    # init_seated=True + the m399 seated snapshot pool (stand_snapshot_frac
    # stays 0 -> ALL envs seated). Without this the spawn is the analytic
    # seated pose and 1245 faces an out-of-distribution pose at the switch.
    _rs = cfg.events["reset_sit_stand"]
    _rs.params["init_seated"] = True
    _rs.params["preset_sit_hold"] = True
    _rs.params["seated_snapshot_file"] = "logs/stage1a/seated_snapshots_m399.npz"
    _rs.params["stand_snapshot_frac"] = float(stand_snapshot_frac)
    train_yaml = _load_training_env_yaml(rise_checkpoint)
    if train_yaml:
        for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating",
                    "load_shaping", "reference", "thresholds", "wrist_clearance",
                    "leg_clearance", "joint_soft_margin", "stool"):
            src = train_yaml.get(key)
            if isinstance(src, dict):
                dst = getattr(cfg, key, None)
                if dst is None:
                    continue
                for k, v in src.items():
                    if hasattr(dst, k):
                        try:
                            setattr(dst, k, v)
                        except Exception:
                            pass
        if isinstance(train_yaml.get("decimation"), (int, float)):
            cfg.decimation = int(train_yaml["decimation"])
    if "arm_action_scale" in train_yaml:
        cfg.arm_action_scale = float(train_yaml["arm_action_scale"])
    if "pitch_ema_tau_s" in train_yaml:
        cfg.pitch_ema_tau_s = float(train_yaml["pitch_ema_tau_s"])
    # Gate the state machine with the rise13 wait-for-go mechanism so the
    # SIT->RISE transition (and the ref clock) can ONLY start at the switch.
    # Without it the waiting 399 actions trigger inc_rise mid-wait: phase
    # enters RISE while the ref clock is frozen -> at the switch 1245 sees
    # an obs combination (phase=RISE, phase_time saturated, rise_u=0) that
    # never occurs in training, and dies ~0.3-2.5 s after the switch.
    cfg.wait_go_enabled = True
    cfg.wait_go_fixed_s = float(sit_seconds)
    sync_reward_weights(cfg)
    sync_randomization(cfg)
    sync_action_scale(cfg)
    sync_obs_extras(cfg)
    # 1245 is a 95-dim (no go column) checkpoint: drop the go obs term after
    # sync so obs dims stay identical to its training. The STATE-machine go
    # gate stays active.
    for _g in ("actor", "critic"):
        _grp = cfg.observations.get(_g)
        if _grp is not None and "go_signal" in _grp.terms:
            del _grp.terms["go_signal"]
    for group in cfg.observations.values():
        group.enable_corruption = False

    device = "cuda:0"
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env_wrapped = RslRlVecEnvWrapper(env)
    tmp = Path("eval_outputs/_fb_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg(TASK)), str(tmp), device)
    runner.load(rise_checkpoint)
    rise_policy = runner.alg.get_policy()
    rise_policy.eval()

    ck = torch.load(sit_checkpoint, map_location=device)
    sit_sd = ck.get("actor_state_dict", ck.get("model_state_dict", ck))
    sit_obs_dim = int(sit_sd["mlp.0.weight"].shape[1])
    sit_policy = copy.deepcopy(rise_policy)
    _patch_policy_tensors(sit_policy, sit_sd)
    sit_policy.eval()
    print(f"[sit policy] obs_dim={sit_obs_dim}")

    obs, _ = env_wrapped.reset()
    st = get_state(env)
    # Anchor poison: the rise13 wait-ref anchor (snapshot actual pose) is
    # OOD for model_399 -- its training ref was the ANALYTIC seated pose.
    # With the anchor un-poisoned every episode dies at spawn (8/8 probe);
    # poisoned to the analytic pose, waits survive 15/15 (probe). The anchor
    # only applies while phase==SIT & ~go, so the post-switch rise ref path
    # for 1245 is unaffected.
    st.snap_seated_joint_pos[:] = st.seated_joint_pos
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    go_s = float(sit_seconds)
    grace_s = float(settle_grace_s)

    # per-env episode records
    sit_ok_first_t = [-1.0] * n
    wait_broken = [None] * n     # (t, kind) first sit_ok loss after grace or seat departure
    seat_left = [None] * n
    succ_t = [-1.0] * n
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    switched = False
    tm = env.termination_manager
    term_names = list(getattr(tm, "active_terms", None) or [])
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)

    for step in range(steps):
        t = (step + 1) * dt  # end-of-step time
        # NOTE: no manual rise_frames freeze -- the wait_go mechanism gates
        # inc_rise (and the ref clock) on st.go, which flips exactly at
        # wait_go_fixed_s. Counters stay at training-reset values during the
        # wait, per the rise13 design.
        with torch.no_grad():
            if t <= go_s:
                sit_obs = obs.clone()
                sit_obs["actor"] = obs["actor"][..., :sit_obs_dim]
                actions = sit_policy(sit_obs)
            else:
                if not switched:
                    switched = True
                    print(f"[switch] all envs -> rise policy at t={t:.2f}")
                actions = rise_policy(obs)
        obs, rew, dones, extras = env_wrapped.step(actions)
        dones = dones.bool()
        fresh = dones & ~finished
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
            _rids = torch.nonzero(dones, as_tuple=False).flatten()
            env.reset(env_ids=_rids)
            st2 = get_state(env)
            st2.snap_seated_joint_pos[_rids] = st2.seated_joint_pos[_rids]
        finished = finished | fresh

    env.close()
    # ---- verdicts ----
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
        "line": ">=16/20 both seeds",
        "wait_fail": sum(1 for e in per_ep if not e["wait_ok"]),
        "post_fail": sum(1 for e in per_ep if e["wait_ok"] and not e["post_ok"]),
        "term_reasons": dict(Counter([e["term_reason"] for e in per_ep])),
        "per_episode": per_ep,
    }
    outp = out or f"eval_outputs/fb_dual_s{seed}_n{n}.json"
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
