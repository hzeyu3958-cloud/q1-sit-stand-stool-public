"""Positive control (实验结论 2026-12-23 17:58): run m399 (the sit-master
checkpoint) through the SAME seq15 wait criterion used in q13_seq_go_eval.

Purpose: distinguish "the 13-series policy never learned sit_ok" from "the
evaluator / snapshot pool / scene is broken" (stool depth changed, snapshot
reset once carried z_bump +0.012).

Two spawn modes, 20 episodes each:
  snapshot : init_seated=True + seated_snapshots_m399.npz (rise13 eval spawn)
  analytic : init_seated=False, analytic seated pose (m399's own training spawn)

Criterion (wait-only; m399 is a sit-hold policy and does not rise):
  go fires when continuous sit_ok (st.long_sit_frames) reaches 15 s, backstop
  18 s; pass = go fired by continuous timer before 18 s, no seat loss or
  termination before go. sit_ok unbroken from settle grace as in seq15.

Also reports per-subcondition failure ratio at frame 0 and afterwards:
  seat_contact / support_ok / both_feet / tilt / dxy.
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

M399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"
SEQ_S = 15.0
BACKSTOP_S = 18.0


def main(
    checkpoint: str = M399,
    seed: int = 5,
    episodes: int = 20,
    spawn: str = "snapshot",   # snapshot | analytic
    episode_length_s: float = 18.0,
    native: bool = False,      # m399's own training stage ('sit', no wait_go gate)
    seat_depth: float = 0.0,   # >0 overrides cfg.stool.seat_depth (check 3)
    sync_analytic_state: bool = False,  # check 2: snapshot qpos + analytic ref/clocks/counters
    out: str = "",
):
    assert spawn in ("snapshot", "analytic")
    device = "cuda:0"

    def _analytic_state_template():
        """Capture the exact ref / clock / counter state of an analytic spawn."""
        c = ev.load_env_cfg("Q1-SitStand-Stool-v0")
        ev.apply_stage_defaults(c, "sit")
        d0 = ev._load_training_env_yaml(checkpoint, "")
        for key in ("stool", "thresholds"):
            src = d0.get(key)
            if isinstance(src, dict):
                dst = getattr(c, key)
                for k, v in src.items():
                    if hasattr(dst, k):
                        try: setattr(dst, k, v)
                        except Exception: pass
        if seat_depth > 0:
            c.stool.seat_depth = float(seat_depth)
        _r = c.events["reset_sit_stand"]
        _r.params["init_seated"] = False
        _r.params["preset_sit_hold"] = True
        _r.params.pop("seated_snapshot_file", None)
        _r.params["stand_snapshot_frac"] = 0.0
        c.obs_extras = True
        c.wait_go_enabled = False
        ev.sync_reward_weights(c); ev.sync_obs_extras(c)
        for g in ("actor", "critic"):
            grp = c.observations.get(g)
            if grp is not None:
                for t in ("go_signal", "rise_u"):
                    if t in grp.terms: del grp.terms[t]
        c.episode_length_s = 18.0; c.scene.num_envs = 1; c.auto_reset = False; c.seed = seed
        e = ManagerBasedRlEnv(cfg=c, device=device, render_mode=None)
        e.reset()
        s = get_state(e)
        fields = ("ref_joint_pos", "snap_seated_joint_pos", "snap_seat_local",
                  "sit_frames", "long_sit_frames", "long_sit_max_frames",
                  "phase_time", "phase_frames", "pitch_ema", "seat_contact_time",
                  "go", "go_frames", "phase", "sit_achieved")
        tmpl = {f: s.__dict__[f].detach().cpu().clone() for f in fields}
        e.close()
        return tmpl

    cfg = ev.load_env_cfg("Q1-SitStand-Stool-v0")
    from sit_stand.config import SitStandEnvCfg
    assert isinstance(cfg, SitStandEnvCfg)
    ev.apply_stage_defaults(cfg, "sit" if native else "rise_a")
    _rs = cfg.events.get("reset_sit_stand")
    _rs.params["init_seated"] = (spawn == "snapshot")
    _rs.params["preset_sit_hold"] = True
    if spawn == "snapshot":
        _rs.params["seated_snapshot_file"] = "logs/stage1a/seated_snapshots_m399.npz"
    else:
        _rs.params.pop("seated_snapshot_file", None)
    _rs.params["stand_snapshot_frac"] = 0.0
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
    if "pitch_ema_tau_s" in train_env_yaml:
        cfg.pitch_ema_tau_s = float(train_env_yaml["pitch_ema_tau_s"])
    if seat_depth > 0:
        cfg.stool.seat_depth = float(seat_depth)
    # m399 is 94-dim: obs_extras=True (4 extra terms, incl. rise_u via
    # sync_obs_extras), no go_signal. --stage=sit in m399's yaml.
    _oe = train_env_yaml.get("obs_extras", True)
    cfg.obs_extras = _oe if isinstance(_oe, bool) else str(_oe).strip().lower() in ("1", "true", "yes")
    cfg.wait_go_enabled = (not native)
    cfg.wait_go_fixed_s = float(BACKSTOP_S)  # only for st.go bookkeeping
    ev.sync_reward_weights(cfg)
    ev.sync_obs_extras(cfg)
    if str(train_env_yaml.get("stage", "")) == "rise_a" and bool(cfg.obs_extras):
        from sit_stand.config import ObservationTermCfg as _OTC
        from sit_stand.mdp import observations as _obs_mod
        for _gname in ("actor", "critic"):
            _grp = cfg.observations.get(_gname)
            if _grp is not None and "rise_u" not in _grp.terms:
                _grp.terms["rise_u"] = _OTC(func=_obs_mod.rise_u, params={})
    for _gname in ("actor", "critic"):
        _grp = cfg.observations.get(_gname)
        if _grp is not None:
            for _t in ("go_signal", "rise_u"):
                if _t in _grp.terms:
                    del _grp.terms[_t]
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
        "eval_outputs/_pos_ctrl_tmp", device,
    )
    runner.load(checkpoint)
    policy = runner.alg.get_policy()
    policy.eval()
    st = get_state(env)
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    seq_frames = int(round(SEQ_S / dt))
    backstop_frames = int(round(BACKSTOP_S / dt))
    obs, _ = env_wrapped.reset()
    if sync_analytic_state:
        tmpl = _analytic_state_template()
        st = get_state(env)
        print("[check2] applying analytic ref/clock/counter template to snapshot spawn")
        for f, v in tmpl.items():
            cur = st.__dict__[f]
            cur.data.copy_(v.to(device=cur.device, dtype=cur.dtype).expand_as(cur).contiguous())
        print("[check2] ref[:6]=", [round(float(x), 4) for x in st.ref_joint_pos[0].detach().cpu().numpy()[:6]])
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    go_t = [-1.0] * n
    go_by_seq = [False] * n
    seat_left_t = [None] * n
    max_long = [0] * n
    # subcondition failures at frame 0 and after
    sub0 = Counter()
    sub_post = Counter()
    n0 = 0
    npost = 0
    tm = env.termination_manager
    term_names = list(getattr(tm, "active_terms", None) or [])

    def _subcond(m, idx, t_step):
        th = cfg.thresholds
        c = Counter()
        if not bool(m["seat_contact"][idx]): c["seat_contact"] += 1
        if not bool(m["support_ok"][idx]): c["support_ok"] += 1
        if not bool(m["both_feet"][idx]): c["both_feet"] += 1
        if not (float(m["torso_tilt"][idx]) < float(getattr(th, "sit_tilt_max", 9e9))): c["tilt"] += 1
        if not (float(m["dxy"][idx]) < float(getattr(th, "sit_xy_max", 9e9))): c["dxy"] += 1
        if not bool(m["sit_ok"][idx]): c["sit_ok"] += 1
        return c

    for step in range(steps):
        t = (step + 1) * dt
        st = get_state(env)
        with torch.no_grad():
            actions = policy(obs)
        obs, rew, dones, extras = env_wrapped.step(actions)
        dones = dones.bool()
        fresh = dones & ~finished
        st = get_state(env)
        m = compute_metrics(env)
        # frame-0 vs subsequent subcondition failure ratios (all envs)
        if step == 0:
            for i in range(n):
                sub0.update(_subcond(m, i, step))
            n0 = n
        elif step >= 25:  # after 0.5 s settle grace
            for i in range(n):
                if not finished[i]:
                    sub_post.update(_subcond(m, i, step))
            npost += int((~finished).sum().item())
        for i in range(n):
            if finished[i]:
                continue
            max_long[i] = max(max_long[i], int(st.long_sit_frames[i].item()))
            # seat loss only counts once the continuous sit_ok timer has
            # started (i.e. after the sit-down transient for stand starts)
            if seat_left_t[i] is None and not bool(m["seat_contact"][i]) and int(st.long_sit_frames[i].item()) > 0:
                seat_left_t[i] = round(t, 2)
        # seq15 fires on the continuous sit_ok counter reaching 15 s,
        # independent of st.go (which is already True at spawn in native 'sit' stage)
        ready = (st.long_sit_frames >= seq_frames)
        for i in torch.nonzero(ready, as_tuple=False).flatten().tolist():
            if go_t[i] < 0:
                go_t[i] = round(t, 2)
                go_by_seq[i] = True
        if not native:
            bstop = (~finished) & (st.go) & (st.time_frames >= backstop_frames - 1)
            for i in torch.nonzero(bstop, as_tuple=False).flatten().tolist():
                if go_t[i] < 0:
                    go_t[i] = round(t, 2)
                    go_by_seq[i] = False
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
        gt = go_t[i]
        pre_go_death = died and 0 < term_time[i] <= (gt if gt > 0 else BACKSTOP_S)
        wait_ok = gt > 0 and go_by_seq[i] and seat_left_t[i] is None and not pre_go_death
        npass += wait_ok
        per_ep.append({
            "env": i, "go_s": gt, "go_by_seq": go_by_seq[i],
            "max_long_sit_frames": max_long[i],
            "max_long_sit_s": round(max_long[i] * dt, 2),
            "seat_left_s": seat_left_t[i],
            "term_reason": term_reason[i], "term_time_s": term_time[i],
            "wait_ok": wait_ok,
        })
    result = {
        "checkpoint": checkpoint, "spawn": spawn, "seed": seed, "episodes": n,
        "wait_pass_seq15": npass,
        "line": ">=16/20",
        "subcond_fail_frame0": {k: round(v / max(1, n0), 3) for k, v in sub0.items()},
        "subcond_fail_after_grace": {k: round(v / max(1, npost), 3) for k, v in sub_post.items()},
        "term_reasons": dict(Counter([e["term_reason"] for e in per_ep])),
        "per_episode": per_ep,
    }
    outp = out or f"eval_outputs/q13_posctrl_m399_{spawn}_s{seed}_n{n}.json"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    Path(outp).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_episode"}, indent=2))
    for e in per_ep:
        print("  env%3d go=%5.2f(%s) maxlong=%5.2fs seatL=%-5s term=%-20s@%-5s -> %s"
              % (e["env"], e["go_s"], "seq" if e["go_by_seq"] else "bst",
                 e["max_long_sit_s"], str(e["seat_left_s"]), e["term_reason"],
                 str(e["term_time_s"]), "PASS" if e["wait_ok"] else "FAIL"))


if __name__ == "__main__":
    tyro.cli(main)
