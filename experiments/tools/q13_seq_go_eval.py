"""Sequential-go evaluation (实验结论 2026-12-23 17:37, Q1/Q2).

Replaces the "fixed 15 s go" acceptance trigger with: go fires when the
CONTINUOUS sit_ok timer reaches 15 s (one-frame flicker resets the timer,
no tolerance), latest at 18 s; if the timer has not accumulated 15 s by 18 s
the episode fails the wait gate. Leaving the seat or any termination before
go still fails the wait.

Implementation: env runs with wait_go_enabled + wait_go_fixed_s=18.0 so the
environment's own go flip is the 18 s backstop. The script pre-fires st.go
per-env the moment st.long_sit_frames (the built-in continuous sit_ok counter,
reset on any sit_ok loss) reaches 15 s. st.go is monotonic (state.py line 794:
st.go = st.go | ...) so the manual early fire persists.

Reported for BOTH protocols (both listed in the report):
  seq15 : continuous-15 s go (this ruling)
  fix15 : fixed 15 s go (old protocol, computed from the same episode traces:
          wait_ok requires sit_ok unbroken from settle grace through 15 s)

Also records per episode: LAST sit_ok flicker time and WHICH sub-condition
broke (support_ok / both_feet / tilt / dxy), per the ruling's diagnostics.

Usage:
  python q13_seq_go_eval.py --checkpoint .../model_1393.pt --seed 5 --episodes 64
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

SEQ_S = 15.0     # continuous sit_ok seconds required before go
BACKSTOP_S = 18.0  # env-level backstop go


def main(
    checkpoint: str,
    seed: int = 5,
    episodes: int = 64,
    episode_length_s: float = 30.0,
    settle_grace_s: float = 0.5,
    out: str = "",
):
    device = "cuda:0"
    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    from sit_stand.config import SitStandEnvCfg
    assert isinstance(cfg, SitStandEnvCfg)
    ev.apply_stage_defaults(cfg, "rise_a")
    _rs = cfg.events.get("reset_sit_stand")
    _rs.params["init_seated"] = True
    _rs.params["preset_sit_hold"] = True
    _rs.params["seated_snapshot_file"] = "logs/stage1a/seated_snapshots_m399.npz"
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
    cfg.wait_go_fixed_s = float(BACKSTOP_S)  # env backstop = 18 s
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
        "eval_outputs/_q13_seq_tmp", device,
    )
    runner.load(checkpoint)
    policy = runner.alg.get_policy()
    policy.eval()
    st = get_state(env)
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    grace_s = float(settle_grace_s)
    grace_frames = int(round(grace_s / dt))
    seq_frames = int(round(SEQ_S / dt))
    backstop_frames = int(round(BACKSTOP_S / dt))

    obs, _ = env_wrapped.reset()
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    ret = torch.zeros(n, device=env.device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    succ_t = [-1.0] * n
    go_t = [-1.0] * n            # actual go trigger time (seq or backstop)
    go_by_seq = [False] * n      # go fired by continuous timer (vs backstop)
    cont_ok_at_go = [False] * n  # continuous timer had 15 s at go trigger
    # sit_ok flicker bookkeeping
    sitok_first_t = [-1.0] * n   # first sit_ok True after settle grace
    last_flicker_t = [-1.0] * n  # last sit_ok False->(was True) time
    last_flicker_why = [""] * n
    n_flickers = [0] * n
    seat_left_t = [None] * n
    unbroken_fix15 = [True] * n  # fix15 protocol: sit_ok unbroken 0.5s..15s
    tm = env.termination_manager
    term_names = list(getattr(tm, "active_terms", None) or [])

    for step in range(steps):
        t = (step + 1) * dt
        st = get_state(env)
        with torch.no_grad():
            actions = policy(obs)
        obs, rew, dones, extras = env_wrapped.step(actions)
        dones = dones.bool()
        fresh = dones & ~finished
        ret += rew * (~finished).float()
        st = get_state(env)
        m = compute_metrics(env)
        sit_ok = m["sit_ok"]
        succ_now = st.success & ~finished
        for i in torch.nonzero(succ_now, as_tuple=False).flatten().tolist():
            if succ_t[i] < 0 and t > 0:
                succ_t[i] = round(t, 2)

        # ---- sit_ok flicker bookkeeping (post settle grace) ----
        if step >= grace_frames:
            so = sit_ok
            for i in range(n):
                if finished[i]:
                    continue
                if sitok_first_t[i] < 0 and bool(so[i]):
                    sitok_first_t[i] = round(t, 2)
                if sitok_first_t[i] >= 0 and not bool(so[i]):
                    # a flicker: record last one + why
                    last_flicker_t[i] = round(t, 2)
                    n_flickers[i] += 1
                    why = []
                    if not bool(m["support_ok"][i]):
                        why.append("support_ok" if not bool(m["seat_contact"][i]) else "support_frac/pen/forbidden")
                        if not bool(m["seat_contact"][i]):
                            why[-1] = "seat_contact_lost"
                    if not bool(m["both_feet"][i]):
                        why.append("both_feet")
                    if not (float(m["torso_tilt"][i]) < float(getattr(cfg.thresholds, "sit_tilt_max", 9e9))):
                        why.append("tilt")
                    if not (float(m["dxy"][i]) < float(getattr(cfg.thresholds, "sit_xy_max", 9e9))):
                        why.append("dxy")
                    last_flicker_why[i] = "+".join(why) or "unknown"
                    if t <= SEQ_S:
                        unbroken_fix15[i] = False
                if seat_left_t[i] is None and not bool(m["seat_contact"][i]):
                    seat_left_t[i] = round(t, 2)

        # ---- sequential go trigger ----
        ready = (~st.go) & (st.long_sit_frames >= seq_frames)
        if bool(ready.any()):
            ids = torch.nonzero(ready, as_tuple=False).flatten().tolist()
            st.go[torch.tensor(ids, device=env.device)] = True
            for i in ids:
                if go_t[i] < 0:
                    go_t[i] = round(t, 2)
                    go_by_seq[i] = True
                    cont_ok_at_go[i] = True
        # backstop: env fires go at 18 s automatically; mark those without
        bstop = (~finished) & (st.go) & (st.time_frames >= backstop_frames - 1)
        for i in torch.nonzero(bstop, as_tuple=False).flatten().tolist():
            if go_t[i] < 0:
                go_t[i] = round(t, 2)
                go_by_seq[i] = False
                cont_ok_at_go[i] = bool(st.long_sit_frames[i].item() * dt >= SEQ_S)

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
    # ---- verdicts ----
    per_ep = []
    npass_seq = 0
    npass_fix = 0
    for i in range(n):
        died = term_reason[i] not in ("running", "time_out")
        gt = go_t[i]
        pre_go_death = died and 0 < term_time[i] <= (gt if gt > 0 else BACKSTOP_S)
        post_go_death = died and gt > 0 and term_time[i] > gt
        pre_go_term = died and term_time[i] <= (gt if gt > 0 else BACKSTOP_S)
        # sequential protocol wait gate
        wait_ok_seq = (
            gt > 0 and cont_ok_at_go[i]
            and seat_left_t[i] is None
            and not pre_go_death
        )
        post_ok = succ_t[i] > 0 and not post_go_death and term_reason[i] in ("running", "time_out")
        passed_seq = bool(wait_ok_seq and post_ok)
        npass_seq += passed_seq
        # fixed-15 protocol (old): sit_ok unbroken 0.5..15 s, seat never left,
        # no pre-15 s death; go at exactly 15 s
        wait_ok_fix = (
            unbroken_fix15[i] and sitok_first_t[i] > 0
            and seat_left_t[i] is None
            and not (died and term_time[i] <= SEQ_S)
        )
        passed_fix = bool(wait_ok_fix and post_ok)
        npass_fix += passed_fix
        per_ep.append({
            "env": i,
            "sitok_first_s": sitok_first_t[i],
            "n_flickers": n_flickers[i],
            "last_flicker_s": last_flicker_t[i],
            "last_flicker_why": last_flicker_why[i],
            "seat_left_s": seat_left_t[i],
            "go_s": gt,
            "go_by_seq": go_by_seq[i],
            "cont_ok_at_go": cont_ok_at_go[i],
            "success_s": succ_t[i],
            "term_reason": term_reason[i],
            "term_time_s": term_time[i],
            "pre_go_death": pre_go_death,
            "post_go_death": post_go_death,
            "PASS_seq": passed_seq,
            "PASS_fix": passed_fix,
        })
    result = {
        "checkpoint": checkpoint,
        "seed": seed,
        "episodes": n,
        "protocol_seq15": "go = continuous sit_ok >= 15 s, backstop 18 s, no tolerance",
        "protocol_fix15": "go = fixed 15 s, sit_ok unbroken 0.5..15 s",
        "strict_pass_seq15": npass_seq,
        "strict_pass_fix15": npass_fix,
        "go_by_seq_count": sum(go_by_seq),
        "go_by_backstop_count": sum(1 for g in go_by_seq if not g),
        "episodes_with_flicker": sum(1 for x in n_flickers if x > 0),
        "last_flicker_within_3s": sum(1 for x in last_flicker_t if 0 < x <= 3.0),
        "flicker_why_hist": dict(Counter([w for w in last_flicker_why if w])),
        "term_reasons": dict(Counter([e["term_reason"] for e in per_ep])),
        "per_episode": per_ep,
    }
    outp = out or f"eval_outputs/q13_seqgo_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_episode"}, indent=2))
    for e in per_ep:
        print("  env%3d go=%5.2f(%s) flick_n=%2d last@%5.2f %-28s seatL=%-5s succ@%-6s term=%-20s@%-5s seq=%s fix=%s"
              % (e["env"], e["go_s"], "seq" if e["go_by_seq"] else "bst", e["n_flickers"],
                 e["last_flicker_s"], e["last_flicker_why"], str(e["seat_left_s"]),
                 str(e["success_s"]), e["term_reason"], str(e["term_time_s"]),
                 "P" if e["PASS_seq"] else "F", "P" if e["PASS_fix"] else "F"))


if __name__ == "__main__":
    tyro.cli(main)
