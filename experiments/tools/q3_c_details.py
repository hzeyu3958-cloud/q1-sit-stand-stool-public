"""Q3 C-intervention death details (记录 round 3 follow-up).

Rerun intervention C (hold all joint targets constant from STAND_FINAL entry
+1.0 s), model_1147, 32 envs, deterministic. For every death record:
  term reason, death time, root roll & pitch (deg) at death, which stool geom
  was hit (combined forbidden-leg sensors), which leg side (subtree knee_link
  sensors per side), fzL/fzR at death.
Answers: the 12 tilt_exceeded deaths fall which way (lateral?) and what kills
the other 20.
"""
import sys, os, json, math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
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
from mjlab.sensor import ContactSensorCfg, ContactMatch

STOOL_GEOM_NAMES = ["seat_geom", "leg1_geom", "leg2_geom", "leg3_geom", "leg4_geom"]


def main(
    checkpoint: str,
    out: str = "logs/stage1a/q3_c_details.json",
    episodes: int = 32,
    seed: int = 42,
    episode_length_s: float = 15.0,
    deterministic: bool = True,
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
  # per-side knee-subtree stool sensors (like diag_leg_contact)
  sensors = []
  for sc in cfg.scene.sensors:
    sensors.append(sc)
  for g in STOOL_GEOM_NAMES:
    for side in ("left", "right"):
      sensors.append(ContactSensorCfg(
        name=f"diag_leg_{side}__{g}",
        primary=ContactMatch(mode="subtree", pattern=f"{side}_knee_link", entity="robot"),
        secondary=ContactMatch(mode="geom", pattern=g, entity="stool"),
        fields=("found",),
        reduce="maxforce",
        num_slots=1,
      ))
  cfg.scene.sensors = tuple(sensors)
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q3c_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  robot = env.scene["robot"]
  st = get_state(env)
  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  bw = robot_weight(env).clamp(min=1.0)

  # C hook: capture per-env target row at entry+1.0 s, hold afterwards
  orig_set = robot.set_joint_position_target
  captured = {}

  def hooked(target, joint_ids=None):
    in_final = st.phase == PHASE_STAND_FINAL
    newly = in_final & (st.phase_time >= 1.0)
    for i in torch.nonzero(newly, as_tuple=False).flatten().tolist():
      if i not in captured:
        captured[i] = target[i].detach().clone()
    if captured:
      t = target.clone()
      for i, row in captured.items():
        if i < t.shape[0]:
          t[i] = row.to(t.device)
      return orig_set(t, joint_ids=joint_ids)
    return orig_set(target, joint_ids=joint_ids)

  robot.set_joint_position_target = hooked

  def sensor_bits(names, i):
    out = []
    for nm in names:
      s = env.scene[nm]
      f = s.data.found
      if f is None:
        out.append(False)
        continue
      fi = f[i] if f.dim() > 1 else f
      out.append(bool((fi > 0).any().item()))
    return out

  combined_names = [f"forbidden_leg_contact__{g}" for g in STOOL_GEOM_NAMES]
  leg_sensors = {side: [f"diag_leg_{side}__{g}" for g in STOOL_GEOM_NAMES] for side in ("left", "right")}

  obs, _ = env_wrapped.reset()
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  term_reason = ["running"] * n
  term_time = [-1.0] * n
  deaths = {}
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
    m = compute_metrics(env)
    active = ~finished
    fresh = dones & ~finished
    if bool(fresh.any()):
      q = robot.data.root_link_quat_w
      qw, qx, qy, qz = q.unbind(-1)
      roll = torch.rad2deg(torch.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
      pitch = torch.rad2deg(torch.asin((2 * (qw * qy - qz * qx)).clamp(-1, 1)))
      for name in term_names:
        try:
          v = tm.get_term(name).bool() & fresh
        except Exception:
          continue
        for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
          if term_reason[i] == "running":
            term_reason[i] = name
            term_time[i] = round((step + 1) * dt, 2)
            geom_bits = sensor_bits(combined_names, i)
            legL = any(sensor_bits(leg_sensors["left"], i))
            legR = any(sensor_bits(leg_sensors["right"], i))
            deaths[i] = {
              "term": name,
              "t": term_time[i],
              "roll_deg": round(float(roll[i]), 2),
              "pitch_deg": round(float(pitch[i]), 2),
              "stool_geom": STOOL_GEOM_NAMES[geom_bits.index(True)] if any(geom_bits) else "",
              "legL": legL, "legR": legR,
              "fzLbw": round(float(m["left_foot_force"][i] / bw[i]), 3),
              "fzRbw": round(float(m["right_foot_force"][i] / bw[i]), 3),
            }
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh

  env.close()
  tilt = [d for d in deaths.values() if d["term"] == "tilt_exceeded"]
  result = {
    "checkpoint": checkpoint, "intervention": "C", "episodes": n,
    "deterministic": deterministic,
    "term_reasons": dict(Counter(term_reason)),
    "tilt_deaths": tilt,
    "tilt_roll_stats": {"median": sorted(abs(d["roll_deg"]) for d in tilt)[len(tilt) // 2] if tilt else None,
                        "lateral(|roll|>10deg)": sum(1 for d in tilt if abs(d["roll_deg"]) > 10),
                        "forward(pitch>10)": sum(1 for d in tilt if d["pitch_deg"] > 10),
                        "backward(pitch<-10)": sum(1 for d in tilt if d["pitch_deg"] < -10)},
    "flc_deaths": [d for d in deaths.values() if d["term"] == "forbidden_leg_contact"],
    "all_deaths": {str(k): v for k, v in deaths.items()},
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  print(json.dumps({k: v for k, v in result.items() if k not in ("flc_deaths", "all_deaths")}, indent=2))
  print("flc deaths:")
  for d in result["flc_deaths"]:
    print(" ", json.dumps(d))

if __name__ == "__main__":
  tyro.cli(main)
