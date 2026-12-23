"""Leg-bench collision diagnostic (实验结论 2026-12-22).

Runs a rise_a checkpoint under strict termination and records, from the
moment each env enters STAND_FINAL:
  - which stool geom the forbidden_leg_contact sensors hit, which leg side,
    and the contact point in stool-frame x/z (seat top for reference)
  - pelvis xy (+drift from the STAND_FINAL entry anchor), vx/vy
  - both feet world x (did the feet move, or did the pelvis move alone?)
  - signed torso pitch
  - left/right ankle_pitch commanded target (post-cap) vs actual joint pos

Branch verdicts (记录的 disposition table):
  pelvis moved & feet planted  -> add a position constraint
  feet moved too               -> treat foot slip
  neither moved                -> check reference gap
"""
import sys, os, json, math
from collections import Counter, defaultdict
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
import sit_stand
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.sensor import ContactSensorCfg, ContactMatch
from sit_stand.mdp.state import compute_metrics, get_state, PHASE_STAND_FINAL, STOOL_GEOM_NAMES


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
  ckpt_path = Path(checkpoint)
  if not ckpt_path.is_absolute():
    ckpt_path = Path(REPO) / ckpt_path
  env_yaml = ckpt_path.parent / "params" / "env.yaml"
  if not env_yaml.exists():
    return None
  try:
    return yaml.load(env_yaml.read_text(encoding="utf-8"), Loader=_AnyTagLoader) or {}
  except Exception:
    return None


def _sensor_bits(env, names):
  out = []
  for n in names:
    sensor = env.scene[n]
    f = sensor.data.found
    if f is None:
      out.append(False)
      continue
    ft = f > 0
    out.append(bool(ft.any().item()) if ft.dim() > 1 else bool(ft.item()))
  return out


def _sensor_pos_local(env, name, stool_xy):
  sensor = env.scene[name]
  pos = getattr(sensor.data, "pos", None)
  if pos is None:
    return None
  p = pos.reshape(pos.shape[0], -1, 3)
  f = sensor.data.found
  m = (f > 0) if f is not None else torch.zeros_like(p[..., 0], dtype=torch.bool)
  if not bool(m.any()):
    return None
  vals = p[m].reshape(-1, 3)
  return float(vals[0, 0].item()), float(vals[0, 2].item())


def main(
    checkpoint: str,
    out: str = "logs/stage1a/diag_leg_contact.json",
    npz_out: str = "logs/stage1a/diag_leg_contact_frames.npz",
    episodes: int = 32,
    seed: int = 42,
    episode_length_s: float = 10.0,
    deterministic: bool = False,
):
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
  train_yaml = _load_training_env_yaml(checkpoint)
  if train_yaml is None:
    raise SystemExit("[ERROR] training params/env.yaml not found next to checkpoint")
  for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating",
              "load_shaping", "reference", "thresholds", "wrist_clearance",
              "leg_clearance", "joint_soft_margin", "stool", "target_cap"):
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
  for k in ("arm_action_scale", "pitch_ema_tau_s"):
    if k in train_yaml:
      try:
        setattr(cfg, k, float(train_yaml[k]))
      except Exception:
        pass

  # Patch sensors: add contact-point (pos) to the combined forbidden-leg
  # sensors and add per-side diagnostics sensors (subtree knee_link L/R).
  sensors = []
  for sc in cfg.scene.sensors:
    if getattr(sc, "name", "") and str(sc.name).startswith("forbidden_leg_contact"):
      sc.fields = tuple(sc.fields) + (("pos",) if "pos" not in sc.fields else ())
    sensors.append(sc)
  for g in STOOL_GEOM_NAMES:
    for side in ("left", "right"):
      sensors.append(ContactSensorCfg(
        name=f"diag_leg_{side}__{g}",
        primary=ContactMatch(mode="subtree", pattern=f"{side}_knee_link", entity="robot"),
        secondary=ContactMatch(mode="geom", pattern=g, entity="stool"),
        fields=("found", "pos"),
        reduce="maxforce",
        num_slots=1,
      ))
  cfg.scene.sensors = tuple(sensors)

  sync_reward_weights(cfg)
  sync_randomization(cfg)
  sync_action_scale(cfg)
  sync_obs_extras(cfg)
  cfg.stand_final_ref_bias = {}
  cfg.bias_enabled = False

  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg(TASK)), str(Path(out).parent / "_diag_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  robot = env.scene["robot"]
  joint_names = list(robot.joint_names)
  jidx = {n: i for i, n in enumerate(joint_names)}
  for jn in ("left_ankle_pitch_joint", "right_ankle_pitch_joint"):
    if jn not in jidx:
      raise SystemExit(f"joint {jn} missing")
  st = get_state(env)
  n = int(episodes)
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))

  # action term for commanded targets (post-cap)
  action_term = None
  try:
    action_term = env.action_manager.get_term("joint_pos")
  except Exception:
    for t in getattr(env.action_manager, "terms", []) or []:
      action_term = t
      break

  obs, _ = env_wrapped.reset()
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  term_reason: list[str] = ["running"] * n
  term_time: list[float] = [-1.0] * n
  enter_time: list[float] = [-1.0] * n
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])
  combined_names = [f"forbidden_leg_contact__{g}" for g in STOOL_GEOM_NAMES]

  frames = defaultdict(list)  # env_id -> row list
  contact_info: dict[int, dict] = {}

  def row_for(i, step, extra=None):
    pelvis = robot.data.root_link_pos_w[i]
    lin = robot.data.root_link_lin_vel_w[i]
    fl = robot.data.body_link_pos_w[i, robot.body_names.index("left_ankle_roll_link"), :2]
    fr = robot.data.body_link_pos_w[i, robot.body_names.index("right_ankle_roll_link"), :2]
    m = compute_metrics(env)
    st_ = get_state(env)
    cmd = action_term.joint_target_last[i] if action_term is not None else robot.data.joint_pos_target[i]
    act = robot.data.joint_pos[i]
    r = {
      "t": round((step + 1) * dt, 3),
      "dx": round(float(pelvis[0] - st_.stand_anchor_xy[i, 0]), 4),
      "dy": round(float(pelvis[1] - st_.stand_anchor_xy[i, 1]), 4),
      "vx": round(float(lin[0]), 3),
      "vy": round(float(lin[1]), 3),
      "footLx": round(float(fl[0]), 4),
      "footRx": round(float(fr[0]), 4),
      "pitch": round(float(m["torso_pitch_signed"][i]), 3),
      "ankLcmd": round(float(cmd[jidx["left_ankle_pitch_joint"]]), 3),
      "ankLact": round(float(act[jidx["left_ankle_pitch_joint"]]), 3),
      "ankRcmd": round(float(cmd[jidx["right_ankle_pitch_joint"]]), 3),
      "ankRact": round(float(act[jidx["right_ankle_pitch_joint"]]), 3),
    }
    if extra:
      r.update(extra)
    return r

  for step in range(steps):
    with torch.no_grad():
      if deterministic and hasattr(policy, "act_inference"):
        actions = policy.act_inference(obs)
      else:
        actions = policy(obs)
    obs, rewards, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    m = compute_metrics(env)
    active = ~finished

    in_final = (st.phase == PHASE_STAND_FINAL) & active
    newly_in = in_final & (torch.tensor([enter_time[i] < 0 for i in range(n)], device=device))
    for i in torch.nonzero(newly_in, as_tuple=False).flatten().tolist():
      enter_time[i] = round((step + 1) * dt, 2)

    leg_any = m["forbidden_leg_contact"] & active
    log_mask = in_final | leg_any
    if bool(log_mask.any()):
      side_bits = {
        s: _sensor_bits(env, [f"diag_leg_{s}__{g}" for g in STOOL_GEOM_NAMES])
        for s in ("left", "right")
      }
      geom_bits = _sensor_bits(env, combined_names)
      cpos = _sensor_pos_local(env, "forbidden_leg_contact__seat_geom", None)
      for i in torch.nonzero(log_mask, as_tuple=False).flatten().tolist():
        extra = None
        if bool(leg_any[i]):
          extra = {
            "legL": any(side_bits["left"]),
            "legR": any(side_bits["right"]),
            "geom": STOOL_GEOM_NAMES[geom_bits.index(True)] if any(geom_bits) else "",
            "cx": None, "cz": None,
          }
          for g in STOOL_GEOM_NAMES:
            if bool(m["forbidden_leg_contact"][i]):
              p = _sensor_pos_local(env, f"forbidden_leg_contact__{g}", None)
              if p is not None:
                extra["geom"] = g
                extra["cx"], extra["cz"] = round(p[0], 4), round(p[1], 4)
                break
          if contact_info.get(i) is None:
            contact_info[i] = {"first_t": round((step + 1) * dt, 2), **{k: extra[k] for k in ("legL", "legR", "geom", "cx", "cz")}}
        frames[i].append(row_for(i, step, extra))

    fresh_done = dones & ~finished
    if bool(fresh_done.any()):
      for name in term_names:
        try:
          val = tm.get_term(name).bool()
        except Exception:
          continue
        hits = val & fresh_done
        if not bool(hits.any()):
          continue
        for i in torch.nonzero(hits, as_tuple=False).flatten().tolist():
          if term_reason[i] == "running":
            term_reason[i] = name
            term_time[i] = round((step + 1) * dt, 2)
      for i in torch.nonzero(fresh_done, as_tuple=False).flatten().tolist():
        last = frames.get(i)
        if last and term_reason[i] == "forbidden_leg_contact":
          contact_info.setdefault(i, {})["last_row"] = last[-1]
        elif last and term_reason[i] == "joint_soft_limit":
          contact_info.setdefault(i, {})["soft_last_row"] = last[-1]
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh_done

  env.close()

  # ---- aggregate ----
  per_ep = []
  entered = sum(1 for t in enter_time if t >= 0)
  reason_counts = Counter(term_reason)
  flc = [i for i in range(n) if term_reason[i] == "forbidden_leg_contact"]
  drift_at_contact, foot_move_at_contact = [], []
  for i, ci in contact_info.items():
    rows = frames.get(i) or []
    ent = enter_time[i]
    foot0 = rows[0]["footLx"], rows[0]["footRx"] if rows else (None, None)
    fr = ci.get("last_row")
    rec = {"env": i, "enter_t": ent, **ci}
    if fr is not None:
      rec["death_dx"] = fr["dx"]; rec["death_dy"] = fr["dy"]
      fm = max(abs(fr["footLx"] - foot0[0]), abs(fr["footRx"] - foot0[1])) if foot0[0] is not None else None
      rec["foot_move"] = round(fm, 4) if fm is not None else None
      rec["death_pitch"] = fr["pitch"]; rec["death_ankL"] = (fr["ankLcmd"], fr["ankLact"])
      if ci.get("cx") is not None:
        drift_at_contact.append((fr["dx"], fr["dy"]))
        if fm is not None:
          foot_move_at_contact.append(fm)
    per_ep.append(rec)

  def med(v):
    return round(float(np.median(v)), 4) if v else None

  dxs = [d[0] for d in drift_at_contact]
  dys = [d[1] for d in drift_at_contact]
  summary = {
    "checkpoint": checkpoint,
    "deterministic": bool(deterministic),
    "episodes": n,
    "seed": seed,
    "entered_stand_final": entered,
    "termination_reasons": dict(reason_counts),
    "forbidden_leg_contact_deaths": len(flc),
    "first_contact_stats": {
      "median_dt_after_enter_s": med([ci["first_t"] - enter_time[i] for i, ci in contact_info.items() if ci.get("first_t") is not None]),
      "geom_counts": dict(Counter(ci.get("geom", "") for ci in contact_info.values())),
      "side_counts": {"left": sum(1 for ci in contact_info.values() if ci.get("legL")),
                       "right": sum(1 for ci in contact_info.values() if ci.get("legR"))},
      "median_cx": med([ci["cx"] for ci in contact_info.values() if ci.get("cx") is not None]),
      "median_cz": med([ci["cz"] for ci in contact_info.values() if ci.get("cz") is not None]),
    },
    "drift_at_first_contact": {
      "median_dx": med(dxs), "median_dy": med(dys),
      "n": len(dxs),
      "median_foot_move": med(foot_move_at_contact),
    },
    "verdict": (
      "pelvis-drift" if dxs and med(dxs) is not None and abs(med(dxs)) > 0.02 and (not foot_move_at_contact or (med(foot_move_at_contact) or 0) < 0.01)
      else "foot-slip" if foot_move_at_contact and (med(foot_move_at_contact) or 0) >= 0.02
      else "mixed/needs-review"
    ),
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps({"summary": summary, "episodes": per_ep}, indent=2), encoding="utf-8")
  np.savez_compressed(
    npz_out,
    **{f"env{i:03d}": np.array([[r[k] for k in ("t", "dx", "dy", "vx", "vy", "footLx", "footRx", "pitch", "ankLcmd", "ankLact", "ankRcmd", "ankRact")] for r in rows], dtype=np.float32)
       for i, rows in frames.items()},
  )
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  tyro.cli(main)
