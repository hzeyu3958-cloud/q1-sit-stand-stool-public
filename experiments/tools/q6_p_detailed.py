"""Q6: corrected P-group eval with per-env entry capture + soft-limit death details.

Fixes q4 bug: entry snapshot was captured batch-wide at the FIRST env's
STAND_FINAL frame (later-entering envs got mid-rise poses -> wrong comp).
Now each env is captured at its own first STAND_FINAL frame.

Records per P-group death: violated joints (name, amount), side, time since
entry, comp on that joint -> 记录的 1.0x vs 0.7x decision table.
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
os.chdir(REPO)
import tyro
import sit_stand
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import compute_metrics, get_state, PHASE_STAND_FINAL, robot_weight

PITCH_JOINTS = ["left_hip_pitch_joint", "left_knee_joint", "left_ankle_pitch_joint",
                "right_hip_pitch_joint", "right_knee_joint", "right_ankle_pitch_joint"]


def make_env_cfg(episodes, seed, episode_length_s):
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
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  return cfg


def settle_offsets(env, robot, ji, q_entry, root_pose, phys_dt, iterations=4, settle_s=0.25):
  q_cmd = q_entry.clone()
  zeros = torch.zeros_like(q_entry)
  soft = robot.data.soft_joint_pos_limits.detach().clone()
  for _ in range(iterations):
    robot.write_joint_position_to_sim(q_cmd)
    robot.write_joint_velocity_to_sim(zeros)
    robot.write_root_link_pose_to_sim(root_pose)
    robot.set_joint_position_target(q_cmd)
    for _ in range(int(settle_s / phys_dt)):
      env.sim.step()
    env.sim.forward()
    try:
      env.sim.sense()
    except Exception:
      pass
    q_set = robot.data.joint_pos.clone()
    update = torch.zeros_like(q_cmd)
    for jname in PITCH_JOINTS:
      update[:, ji[jname]] = q_entry[:, ji[jname]] - q_set[:, ji[jname]]
    q_cmd = q_cmd + update
    for jname in PITCH_JOINTS:
      j = ji[jname]
      lo, hi = soft[:, j, 0] + 0.03, soft[:, j, 1] - 0.03
      q_cmd[:, j] = q_cmd[:, j].clamp(lo, hi)
  return q_cmd - q_entry


def main(
    checkpoint: str,
    seeds: str = "42,123",
    episodes: int = 32,
    episode_length_s: float = 15.0,
    comp_scale: float = 1.0,
    out: str = "logs/stage1a/q6_p_detailed.json",
):
  device = "cuda:0"
  results = {}
  for seed in [int(s) for s in seeds.split(",")]:
    cfg = make_env_cfg(episodes, seed, episode_length_s)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env_wrapped = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q6_tmp"), device)
    runner.load(checkpoint)
    policy = runner.alg.get_policy()
    policy.eval()
    robot = env.scene["robot"]
    st = get_state(env)
    names = list(robot.joint_names)
    ji = {nm: k for k, nm in enumerate(names)}
    term = None
    try:
      term = env.action_manager.get_term("joint_pos")
    except Exception:
      pass
    target_names = list(getattr(term, "_target_names", names))
    ti = {nm: k for k, nm in enumerate(target_names)}
    n = cfg.scene.num_envs
    dt = float(env.step_dt)
    steps = int(round(episode_length_s / dt))
    bw = robot_weight(env).clamp(min=1.0)
    nj = len(names)

    # ---------- phase 1: baseline run, per-env entry capture ----------
    obs, _ = env_wrapped.reset()
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    captured = torch.zeros(n, dtype=torch.bool, device=env.device)
    e_q = torch.zeros(n, nj, device=env.device)
    e_root = torch.zeros(n, 7, device=env.device)
    e_step = torch.zeros(n, device=env.device)
    orig_set = robot.set_joint_position_target

    def cap_hook(target, joint_ids=None):
      in_final = (st.phase == PHASE_STAND_FINAL) & ~captured
      if bool(in_final.any()):
        idx = torch.nonzero(in_final, as_tuple=False).flatten()
        e_q[idx] = robot.data.joint_pos.detach()[idx]
        e_root[idx] = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1).detach()[idx]
        e_step[idx] = float(step_counter["s"])
        captured[idx] = True
      return orig_set(target, joint_ids=joint_ids)

    robot.set_joint_position_target = cap_hook
    step_counter = {"s": 0}
    for step in range(steps):
      step_counter["s"] = step
      with torch.no_grad():
        actions = policy.act_inference(obs) if hasattr(policy, "act_inference") else policy(obs)
      obs, rew, dones, extras = env_wrapped.step(actions)
      dones = dones.bool()
      if bool(dones.any()):
        env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
      finished = finished | dones
    robot.set_joint_position_target = orig_set
    entered = captured
    print(f"[seed{seed}] entered {int(entered.sum())}/{n}")

    # ---------- comp per env (correct per-env poses) ----------
    q_entry = e_q.clone()
    root_pose = e_root.clone()
    phys_dt = float(getattr(env.sim, "dt", 0.0)) or (dt / 4.0)
    comp_full = settle_offsets(env, robot, ji, q_entry, root_pose, phys_dt)
    comp = comp_full[:, [ji[j] for j in PITCH_JOINTS]]
    print(f"[seed{seed}] comp median:", {j: round(float(comp[:, k].median()), 3) for k, j in enumerate(PITCH_JOINTS)})

    # ---------- phase 2: P run with per-env entry states ----------
    obs, _ = env_wrapped.reset()
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    term_reason = ["running"] * n
    term_time = [-1.0] * n
    entry_step = [-1] * n
    death_detail = [None] * n
    captured2 = torch.zeros(n, dtype=torch.bool, device=env.device)
    tm = env.termination_manager
    term_names = list(getattr(tm, "active_terms", None) or [])
    joint_names_all = names

    state2 = {"comp": comp}

    def hooked(target, joint_ids=None):
      in_final = st.phase == PHASE_STAND_FINAL
      if bool(in_final.any()):
        idx = torch.nonzero(in_final, as_tuple=False).flatten()
        if not bool(captured2[idx].all()):
          new = idx[~captured2[idx]]
          for ii in new.tolist():
            entry_step[ii] = int(step_counter["s"])
          captured2[idx] = True
        a = (st.phase_time / 0.5).clamp(0.0, 1.0).unsqueeze(-1)
        t = target.clone()
        cp = state2["comp"]
        for kidx, jname in enumerate(PITCH_JOINTS):
          j = ti.get(jname, ji[jname])
          t[in_final, j] = t[in_final, j] + cp[in_final, kidx] * a[in_final, 0] * comp_scale
        return orig_set(t, joint_ids=joint_ids)
      return orig_set(target, joint_ids=joint_ids)

    robot.set_joint_position_target = hooked
    step_counter["s"] = 0
    for step in range(steps):
      step_counter["s"] = step
      with torch.no_grad():
        actions = policy.act_inference(obs) if hasattr(policy, "act_inference") else policy(obs)
      obs, rew, dones, extras = env_wrapped.step(actions)
      dones = dones.bool()
      fresh = dones & ~finished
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
                q = robot.data.joint_pos[i].detach()
                lo = robot.data.soft_joint_pos_limits[i, :, 0]
                hi = robot.data.soft_joint_pos_limits[i, :, 1]
                viol_lo = (lo - q).clamp(min=0)
                viol_hi = (q - hi).clamp(min=0)
                viol = viol_lo + viol_hi
                top = torch.topk(viol, 3)
                detail = []
                for kk in range(len(top.indices)):
                  if float(top.values[kk]) > 1e-4:
                    jn = joint_names_all[int(top.indices[kk])]
                    kidx = PITCH_JOINTS.index(jn) if jn in PITCH_JOINTS else -1
                    detail.append({
                      "joint": jn, "viol": round(float(top.values[kk]), 4),
                      "side": jn.split("_")[0] if "_" in jn else "?",
                      "comp_here": round(float(cp := state2["comp"][i, kidx]), 4) if kidx >= 0 else None,
                    })
                death_detail[i] = {
                  "violations": detail,
                  "t_since_entry": round((step + 1) * dt - (entry_step[i] * dt if entry_step[i] >= 0 else 0.0), 2),
                }
      if bool(dones.any()):
        env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
      finished = finished | fresh

    robot.set_joint_position_target = orig_set
    survivors = sum(1 for r in term_reason if r in ("running", "time_out"))
    env.close()

    results[f"s{seed}"] = {
      "survivors": survivors,
      "term_reasons": dict(Counter(term_reason)),
      "deaths": [
        {"i": i, "reason": term_reason[i], "t": term_time[i], **(death_detail[i] or {})}
        for i in range(n) if term_reason[i] not in ("running", "time_out")
      ],
    }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(results, indent=2), encoding="utf-8")
  # console breakdown
  for k, r in results.items():
    print(f"--- {k}: survivors {r['survivors']}/{32}  terms {r['term_reasons']}")
    for d in r["deaths"]:
      if d["reason"] == "joint_soft_limit":
        vs = "; ".join(f"{v['joint']} +{v['viol']}" for v in d["violations"])
        print(f"  soft i{d['i']:2d} t={d['t']:5.2f} t_since_entry={d.get('t_since_entry')} {vs}")
  print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
  tyro.cli(main)
