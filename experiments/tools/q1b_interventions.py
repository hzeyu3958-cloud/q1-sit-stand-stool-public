"""Q1b interventions (记录 2026-12-22): A / B / C, 32 envs each, model_1147.

A: freeze time-type observations (phase_progress, rise_u, time_since_seated)
   at each env's STAND_FINAL entry + 0.5 s  -> clock-trigger hypothesis
B: clamp standing-phase left ankle target to [-0.45, 0.10]
   -> if survives, the command jump is the CAUSE
C: hold all joint targets constant from entry + 1.0 s
   -> policy itself destabilizes stance; if C survives to 15 s,
      "lock targets after standing" is an engineering fallback

Deaths concentrate 2.3-2.5 s after entry, so all freezes/holds engage before
the death window.
"""
import sys, os, json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)
import tyro
import sit_stand
import sit_stand.mdp.observations as obsmod
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import compute_metrics, get_state, PHASE_STAND_FINAL

FREEZE = {"active": False, "store": {}}  # env idx -> {"phase": [B,5], "rise_u": [B,1], "tss": [B,1]}
_orig_pp = obsmod.phase_progress
_orig_ru = obsmod.rise_u
_orig_tss = obsmod.time_since_seated


def _frozen_row(env, key):
  rows = FREEZE["store"].get("rows", {})
  return rows.get(key)


def patched_pp(env, *a, **k):
  out = _orig_pp(env, *a, **k)
  rows = FREEZE["store"]
  if FREEZE["active"] and rows:
    B = out.shape[0]
    dev = out.device
    mask = torch.zeros(B, dtype=torch.bool, device=dev)
    vals = out.clone()
    for i, r in rows.items():
      if i < B:
        mask[i] = True
        vals[i] = r["phase"].to(dev)
    out = torch.where(mask.unsqueeze(-1), vals, out)
  return out


def patched_ru(env, *a, **k):
  out = _orig_ru(env, *a, **k)
  rows = FREEZE["store"]
  if FREEZE["active"] and rows:
    B = out.shape[0]
    dev = out.device
    mask = torch.zeros(B, dtype=torch.bool, device=dev)
    vals = out.clone()
    for i, r in rows.items():
      if i < B:
        mask[i] = True
        vals[i] = r["rise_u"].to(dev)
    out = torch.where(mask.unsqueeze(-1), vals, out)
  return out


def patched_tss(env, *a, **k):
  out = _orig_tss(env, *a, **k)
  rows = FREEZE["store"]
  if FREEZE["active"] and rows:
    B = out.shape[0]
    dev = out.device
    mask = torch.zeros(B, dtype=torch.bool, device=dev)
    vals = out.clone()
    for i, r in rows.items():
      if i < B:
        mask[i] = True
        vals[i] = r["tss"].to(dev)
    out = torch.where(mask.unsqueeze(-1), vals, out)
  return out


def main(
    checkpoint: str,
    intervention: str = "a",  # a | b | c
    out: str = "logs/stage1a/q1b_intervention.json",
    episodes: int = 32,
    seed: int = 42,
    episode_length_s: float = 15.0,
    deterministic: bool = True,
):
  assert intervention in ("a", "b", "c")
  if intervention == "a":
    obsmod.phase_progress = patched_pp
    obsmod.rise_u = patched_ru
    obsmod.time_since_seated = patched_tss

  cfg = make_sit_stand_env_cfg("rise_a", play=False)
  cfg.scene.num_envs = int(episodes)
  cfg.sim.nconmax = 60
  cfg.sim.njmax = 120
  cfg.episode_length_s = float(episode_length_s)
  cfg.auto_reset = False
  cfg.seed = int(seed)
  cfg.arm_action_scale = 0.10
  cfg.pitch_ema_tau_s = 4.0
  cfg.soft_limit_terminate = True
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / f"_q1b{intervention}_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  robot = env.scene["robot"]
  joint_names = list(robot.joint_names)
  st = get_state(env)
  term = None
  try:
    term = env.action_manager.get_term("joint_pos")
  except Exception:
    pass
  target_names = list(getattr(term, "_target_names", joint_names))
  la_global = joint_names.index("left_ankle_pitch_joint")

  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))

  # Hook B/C at the entity target write.
  if intervention in ("b", "c"):
    orig_set = robot.set_joint_position_target
    captured = {}  # env idx -> target row

    def hooked(target, joint_ids=None):
      t = target
      ids = joint_ids
      if intervention == "b" and st is not None:
        in_final = st.phase == PHASE_STAND_FINAL
        if bool(in_final.any()):
          la_in = None
          if ids is None:
            la_in = la_global
          else:
            ids_l = ids if torch.is_tensor(ids) else torch.as_tensor(ids, device=t.device)
            hit = torch.nonzero(ids_l == la_global, as_tuple=False).flatten()
            la_in = int(hit[0]) if len(hit) else None
          if la_in is not None:
            t = t.clone()
            t[in_final, la_in] = torch.clamp(t[in_final, la_in], -0.45, 0.10)
      if intervention == "c" and st is not None:
        in_final = st.phase == PHASE_STAND_FINAL
        newly = in_final & (st.phase_time >= 1.0)
        for i in torch.nonzero(newly, as_tuple=False).flatten().tolist():
          if i not in captured:
            captured[i] = t[i].detach().clone()
        if captured:
          t = t.clone()
          for i, row in captured.items():
            if i < t.shape[0]:
              t[i] = row.to(t.device)
      return orig_set(t, joint_ids=ids)

    robot.set_joint_position_target = hooked

  obs, _ = env_wrapped.reset()
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  term_reason = ["running"] * n
  term_time = [-1.0] * n
  enter_t = [-1.0] * n
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])

  for step in range(steps):
    with torch.no_grad():
      if deterministic and hasattr(policy, "act_inference"):
        actions = policy.act_inference(obs)
      else:
        actions = policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    compute_metrics(env)
    active = ~finished
    in_final = (st.phase == PHASE_STAND_FINAL) & active
    for i in torch.nonzero(in_final, as_tuple=False).flatten().tolist():
      if enter_t[i] < 0:
        enter_t[i] = (step + 1) * dt
      # A: freeze clocks at entry + 0.5 s
      if intervention == "a" and (step + 1) * dt - enter_t[i] >= 0.5 and i not in FREEZE["store"]:
        th = cfg.thresholds
        FREEZE["store"][int(i)] = {
          "phase": _orig_pp(env, float(th.sit_hold_time), float(th.stand_hold_time)).detach()[i].cpu(),
          "rise_u": _orig_ru(env).detach()[i].cpu(),
          "tss": _orig_tss(env).detach()[i].cpu(),
        }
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
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh

  env.close()
  times = [term_time[i] if term_reason[i] != "running" else episode_length_s for i in range(n)]
  survivors = sum(1 for r in term_reason if r in ("running", "time_out"))
  result = {
    "checkpoint": checkpoint,
    "intervention": intervention,
    "episodes": n,
    "seed": seed,
    "deterministic": deterministic,
    "survivors_to_timeout": survivors,
    "median_survival_s": sorted(times)[len(times) // 2],
    "term_reasons": dict(Counter(term_reason)),
    "death_times": [t for r, t in zip(term_reason, times) if r not in ("running", "time_out")],
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  tyro.cli(main)
