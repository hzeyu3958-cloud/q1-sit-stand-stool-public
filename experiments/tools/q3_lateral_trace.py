"""Q3 lateral trace: who deviates from entry baseline FIRST (记录 round 3).

model_1147 deterministic, 32 envs, strict termination. From each env's
STAND_FINAL entry to death, record per control step:
  root roll (deg), roll rate (deg/s), pitch (deg),
  fzL/fzR (/BW), CoM x/y minus mid-foot x/y (m),
  cmd vs act for L/R hip_roll and L/R ankle_roll (rad),
  cmd L hip_pitch, cmd L knee, cmd-act err for lateral joints.
Baseline = mean of first 10 frames after entry. First-deviation thresholds:
  roll 2 deg, roll_rate 8 deg/s, |dfz| 0.10 BW, com 0.012 m, cmd 0.03 rad,
  cmd-act err 0.10 rad.
Output: per-env first-deviation ranking + aggregate median deviation times.
"""
import sys, os, json
from collections import defaultdict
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
from sit_stand.actions import find_ankle_action_indices


def main(
    checkpoint: str,
    out: str = "logs/stage1a/q3_lateral_trace.json",
    npz_out: str = "logs/stage1a/q3_lateral_frames.npz",
    episodes: int = 32,
    seed: int = 42,
    episode_length_s: float = 10.0,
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
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  device = "cuda:0"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q3_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  robot = env.scene["robot"]
  st = get_state(env)
  joint_names = list(robot.joint_names)
  ji = {n: k for k, n in enumerate(joint_names)}
  term = None
  try:
    term = env.action_manager.get_term("joint_pos")
  except Exception:
    pass
  target_names = list(getattr(term, "_target_names", joint_names))
  ti = {n: k for k, n in enumerate(target_names)}

  def cmd_of(env_i, jname):
    if term is not None and jname in ti:
      return float(term.joint_target_last[env_i, ti[jname]])
    return float(robot.data.joint_pos_target[env_i, ji[jname]])

  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  bw = robot_weight(env).clamp(min=1.0)
  masses = env.sim.model.body_mass[:, robot.indexing.body_ids]
  bl_idx = robot.body_names.index("left_ankle_roll_link")
  br_idx = robot.body_names.index("right_ankle_roll_link")

  CH = ("roll", "roll_rate", "pitch", "fzL", "fzR", "comx", "comy",
        "Lhr_cmd", "Lhr_act", "Rhr_cmd", "Rhr_act",
        "Lar_cmd", "Lar_act", "Rar_cmd", "Rar_act",
        "Lhp_cmd", "Lkn_cmd", "Lhr_err", "Rhr_err", "Lar_err", "Rar_err")
  THR = {"roll": 2.0, "roll_rate": 8.0, "pitch": 3.0, "fzL": 0.10, "fzR": 0.10,
         "comx": 0.012, "comy": 0.010,
         "Lhr_cmd": 0.03, "Lhr_act": 0.03, "Rhr_cmd": 0.03, "Rhr_act": 0.03,
         "Lar_cmd": 0.03, "Lar_act": 0.03, "Rar_cmd": 0.03, "Rar_act": 0.03,
         "Lhp_cmd": 0.05, "Lkn_cmd": 0.05, "Lhr_err": 0.10, "Rhr_err": 0.10,
         "Lar_err": 0.10, "Rar_err": 0.10}

  frames = defaultdict(list)
  enter_step = [-1] * n
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  term_reason = ["running"] * n
  term_time = [-1.0] * n
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])

  prev_roll = torch.zeros(n, device=device)
  obs, _ = env_wrapped.reset()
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
    in_final = (st.phase == PHASE_STAND_FINAL) & active

    d = robot.data
    q = d.root_link_quat_w
    qw, qx, qy, qz = q.unbind(-1)
    roll = torch.rad2deg(torch.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
    pitch = torch.rad2deg(torch.asin((2 * (qw * qy - qz * qx)).clamp(-1, 1)))
    roll_rate = torch.rad2deg((roll - prev_roll).abs()) / dt
    prev_roll = roll.clone()

    com = (d.body_link_pos_w * masses.unsqueeze(-1)).sum(dim=1) / masses.sum(dim=1, keepdim=True).clamp(min=1e-6)
    bl = d.body_link_pos_w[:, bl_idx]
    br = d.body_link_pos_w[:, br_idx]
    comx = com[:, 0] - 0.5 * (bl[:, 0] + br[:, 0])
    comy = com[:, 1] - 0.5 * (bl[:, 1] + br[:, 1])

    def side_cmd(name):
      if term is not None and name in ti:
        return term.joint_target_last[:, ti[name]]
      return d.joint_pos_target[:, ji[name]]

    rows_now = {
      "roll": roll, "roll_rate": roll_rate, "pitch": pitch,
      "fzL": m["left_foot_force"] / bw, "fzR": m["right_foot_force"] / bw,
      "comx": comx, "comy": comy,
      "Lhr_cmd": side_cmd("left_hip_roll_joint"), "Lhr_act": d.joint_pos[:, ji["left_hip_roll_joint"]],
      "Rhr_cmd": side_cmd("right_hip_roll_joint"), "Rhr_act": d.joint_pos[:, ji["right_hip_roll_joint"]],
      "Lar_cmd": side_cmd("left_ankle_roll_joint"), "Lar_act": d.joint_pos[:, ji["left_ankle_roll_joint"]],
      "Rar_cmd": side_cmd("right_ankle_roll_joint"), "Rar_act": d.joint_pos[:, ji["right_ankle_roll_joint"]],
      "Lhp_cmd": side_cmd("left_hip_pitch_joint"), "Lkn_cmd": side_cmd("left_knee_joint"),
      "Lhr_err": (side_cmd("left_hip_roll_joint") - d.joint_pos[:, ji["left_hip_roll_joint"]]).abs(),
      "Rhr_err": (side_cmd("right_hip_roll_joint") - d.joint_pos[:, ji["right_hip_roll_joint"]]).abs(),
      "Lar_err": (side_cmd("left_ankle_roll_joint") - d.joint_pos[:, ji["left_ankle_roll_joint"]]).abs(),
      "Rar_err": (side_cmd("right_ankle_roll_joint") - d.joint_pos[:, ji["right_ankle_roll_joint"]]).abs(),
    }

    log_mask = in_final | (m["forbidden_leg_contact"] & active)
    for i in torch.nonzero(log_mask, as_tuple=False).flatten().tolist():
      frames[i].append({
        "t": round((step + 1) * dt, 3),
        **{k: round(float(v[i]), 4) for k, v in rows_now.items()},
      })
      if enter_step[i] < 0:
        enter_step[i] = step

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

  # first deviation per env
  first_dev = {}
  for i, rows in frames.items():
    if len(rows) < 15:
      continue
    base = {k: float(np.mean([r[k] for r in rows[:10]])) for k in CH}
    dev = {}
    for k in CH:
      for r in rows[10:]:
        if abs(r[k] - base[k]) > THR[k]:
          dev[k] = {"t": r["t"], "delta": round(r[k] - base[k], 4)}
          break
    if dev:
      order = sorted(dev.items(), key=lambda kv: kv[1]["t"])
      first_dev[i] = {"term": term_reason[i], "death_t": term_time[i], "first3": order[:3], "all": order}

  flc = [i for i in range(n) if term_reason[i] == "forbidden_leg_contact"]
  # aggregate: median first-deviation time per channel (relative to entry)
  agg = {}
  for k in CH:
    ts_rel = []
    for i, d in first_dev.items():
      hit = next(((kk, vv) for kk, vv in d["all"] if kk == k), None)
      if hit:
        ent = frames[i][10]["t"] if len(frames[i]) > 10 else frames[i][0]["t"]
        ts_rel.append(hit[1]["t"] - ent)
    if ts_rel:
      agg[k] = {"n_envs": len(ts_rel), "median_t_rel_entry": round(float(np.median(ts_rel)), 2),
                "min": round(float(min(ts_rel)), 2)}

  # winner counts: which channel deviates first most often
  from collections import Counter
  winners = Counter(d["first3"][0][0] for d in first_dev.values() if d["first3"])
  result = {
    "checkpoint": checkpoint,
    "deterministic": deterministic, "episodes": n,
    "entered_final": sum(1 for s in enter_step if s >= 0),
    "term_reasons": {k: sum(1 for r in term_reason if r == k) for k in set(term_reason)},
    "flc_deaths": len(flc),
    "first_deviation_winners": dict(winners),
    "median_first_dev_t_rel_entry": agg,
    "thresholds": THR,
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps({"result": result, "first_dev": {str(k): v for k, v in first_dev.items()}}, indent=2), encoding="utf-8")
  np.savez_compressed(npz_out, **{f"env{i:03d}": np.array([[r[k] for k in CH] for r in rows], dtype=np.float32) for i, rows in frames.items()})
  print(json.dumps(result, indent=2))
  # print one representative timeline: last 20 frames of first FLC env
  for i in flc[:1]:
    rows = frames.get(i, [])
    print(f"--- env{i} timeline (every 2nd of last 24) ---")
    for r in rows[-24::2]:
      print(f"t{r['t']:5.2f} roll{r['roll']:+6.2f} rr{r['roll_rate']:6.1f} fzL{r['fzL']:5.2f} fzR{r['fzR']:5.2f} comy{r['comy']:+.3f} Lhr c{r['Lhr_cmd']:+.2f} a{r['Lhr_act']:+.2f} Lar c{r['Lar_cmd']:+.2f} a{r['Lar_act']:+.2f}")

if __name__ == "__main__":
  tyro.cli(main)
