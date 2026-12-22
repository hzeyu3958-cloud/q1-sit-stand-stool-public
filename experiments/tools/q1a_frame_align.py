"""Q1a+Q2: frame-aligned pre-death sequence + jump attribution (记录 2026-12-22).

model_1147, 32 envs, deterministic, strict termination. From each env's
STAND_FINAL entry, records per control step:
  t, FzL, FzR (N), /BW, comX, footLx, footRx, comX-(foot+0.10) proxy,
  ankle L/R cmd+act, phase
plus a ring buffer of the last 12 actor obs per env for the Q2 attribution:
  c = d(mlp(z(obs_before))[j])/dx * (z(obs_jump) - z(obs_before)), top-5 |c|,
where obs_before = obs 5 frames before the death-step action's input and
obs_jump = the obs input that produced the jumping action.
"""
import sys, os, json
from collections import deque, defaultdict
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


def main(
    checkpoint: str,
    out: str = "logs/stage1a/q1a_frame_align.json",
    npz_out: str = "logs/stage1a/q1a_frames.npz",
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
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q1a_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  robot = env.scene["robot"]
  st = get_state(env)
  joint_names = list(robot.joint_names)
  ji = {n: k for k, n in enumerate(joint_names)}
  from sit_stand.actions import find_ankle_action_indices
  # action output index of left ankle:
  term = None
  try:
    term = env.action_manager.get_term("joint_pos")
  except Exception:
    pass
  target_names = list(getattr(term, "_target_names", joint_names))
  lai, rai = find_ankle_action_indices(target_names)

  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  bw = robot_weight(env).clamp(min=1.0)
  body_mass = env.sim.model.body_mass
  body_ids = robot.indexing.body_ids
  masses = body_mass[:, body_ids]  # [B, nb]

  obs_ring = defaultdict(lambda: deque(maxlen=12))
  frames = defaultdict(list)
  enter_t = [-1.0] * n
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  term_reason = ["running"] * n
  term_time = [-1.0] * n
  death_rows = {}
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])

  obs, _ = env_wrapped.reset()
  last_cmd = torch.zeros(n, device=device)
  for step in range(steps):
    obs_in = obs
    with torch.no_grad():
      if deterministic and hasattr(policy, "act_inference"):
        actions = policy.act_inference(obs_in)
      else:
        actions = policy(obs_in)
    for i in range(n):
      if not bool(finished[i]):
        o_i = obs_in["actor"][i] if hasattr(obs_in, "keys") and "actor" in getattr(obs_in, "keys", lambda: [])() else obs_in[i]
        obs_ring[i].append(o_i.detach().cpu().clone())
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    m = compute_metrics(env)
    active = ~finished
    in_final = (st.phase == PHASE_STAND_FINAL) & active
    for i in torch.nonzero(in_final, as_tuple=False).flatten().tolist():
      if enter_t[i] < 0:
        enter_t[i] = round((step + 1) * dt, 2)

    # command AFTER this step's apply_actions (post-cap), for jump detection
    cmd_now = term.joint_target_last[:, lai].detach().clone() if term is not None else robot.data.joint_pos_target[:, ji["left_ankle_pitch_joint"]]

    com = (robot.data.body_link_pos_w * masses.unsqueeze(-1)).sum(dim=1) / masses.sum(dim=1, keepdim=True).clamp(min=1e-6)
    fl = robot.data.body_link_pos_w[:, robot.body_names.index("left_ankle_roll_link"), 0]
    fr = robot.data.body_link_pos_w[:, robot.body_names.index("right_ankle_roll_link"), 0]

    log_mask = in_final | (m["forbidden_leg_contact"] & active)
    for i in torch.nonzero(log_mask, as_tuple=False).flatten().tolist():
      frames[i].append({
        "t": round((step + 1) * dt, 3),
        "fzL": round(float(m["left_foot_force"][i]), 2),
        "fzR": round(float(m["right_foot_force"][i]), 2),
        "fzLbw": round(float(m["left_foot_force"][i] / bw[i]), 3),
        "fzRbw": round(float(m["right_foot_force"][i] / bw[i]), 3),
        "comX": round(float(com[i, 0]), 4),
        "footLx": round(float(fl[i]), 4),
        "footRx": round(float(fr[i]), 4),
        "comToL": round(float(com[i, 0] - fl[i] - 0.10), 4),
        "cmdL": round(float(cmd_now[i]), 3),
        "actL": round(float(robot.data.joint_pos[i, ji["left_ankle_pitch_joint"]]), 3),
        "cmdR": round(float(term.joint_target_last[i, rai]) if term is not None else 0.0, 3),
        "actR": round(float(robot.data.joint_pos[i, ji["right_ankle_pitch_joint"]]), 3),
      })
    last_cmd = cmd_now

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
      for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
        death_rows[i] = list(obs_ring[i])
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh

  env.close()

  # ---- Q2 attribution for first FLC deaths ----
  norm = getattr(policy, "obs_normalizer", None)
  mean = getattr(norm, "_mean", None) if norm is not None else None
  std = getattr(norm, "_std", None) if norm is not None else None
  if mean is None and norm is not None:
    mean = getattr(norm, "mean", None)
    std = getattr(norm, "std", None)
  attributions = []
  if mean is not None and std is not None:
    mean = mean.reshape(-1).detach()
    std = std.reshape(-1).detach()
    def z(o):
      dev = o.device if torch.is_tensor(o) else mean.device
      m = mean[:o.shape[-1]].to(o.device if torch.is_tensor(o) else "cpu")
      s = std[:o.shape[-1]].to(o.device if torch.is_tensor(o) else "cpu")
      return (o - m) / (s + 1e-2)
    flc_envs = [i for i in range(n) if term_reason[i] == "forbidden_leg_contact" and i in death_rows and len(death_rows[i]) >= 7]
    for i in flc_envs[:6]:
      ring = death_rows[i]
      obs_jump = ring[-1].to(device)          # input that produced the jumping action
      obs_before = ring[-6].to(device)        # ~5 frames earlier
      x = z(obs_before.unsqueeze(0)).detach().requires_grad_()
      y = policy.mlp(x)
      y[0, lai].backward()
      g = x.grad[0]
      c = g * (z(obs_jump.unsqueeze(0))[0] - x.detach()[0])
      top = c.abs().topk(5).indices
      attributions.append({
        "env": i,
        "jump_cmd": frames[i][-1]["cmdL"] if frames.get(i) else None,
        "top5": [
          {"idx": int(k), "contrib": round(float(c[k]), 4), "z_jump": round(float(z(obs_jump.unsqueeze(0))[0, k]), 3)}
          for k in top
        ],
      })

  # ---- timeline printout for first 3 FLC deaths ----
  timelines = {}
  for i in [j for j in range(n) if term_reason[j] == "forbidden_leg_contact"][:3]:
    rows = frames.get(i, [])
    if not rows:
      continue
    tail = rows[-45:]
    timelines[i] = tail[-24::2]

  flc = [i for i in range(n) if term_reason[i] == "forbidden_leg_contact"]
  # unload-before-jump stats: for each FLC death, find last step where cmdL > -0.5
  # and compare FzL before that vs at death
  unload_first = 0
  for i in flc:
    rows = frames.get(i, [])
    if not rows:
      continue
    jump_idx = next((k for k, r in enumerate(rows) if r["cmdL"] <= -0.65), None)
    if jump_idx is None or jump_idx < 2:
      continue
    fz_before = min(r["fzLbw"] for r in rows[max(0, jump_idx - 5):jump_idx])
    if fz_before < 0.5 * rows[jump_idx - 1]["fzLbw"] or fz_before < 0.15:
      unload_first += 1
  result = {
    "checkpoint": checkpoint,
    "deterministic": deterministic,
    "episodes": n,
    "entered_final": sum(1 for t in enter_t if t >= 0),
    "flc_deaths": len(flc),
    "term_reasons": {k: sum(1 for r in term_reason if r == k) for k in set(term_reason)},
    "unload_before_jump": unload_first,
    "attributions": attributions,
    "obs_dim": int(ring[0].shape[-1]) if death_rows else None,
    "action_idx_left_ankle": int(lai),
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  np.savez_compressed(npz_out, **{f"env{i:03d}": np.array([[r[k] for k in ("t", "fzLbw", "fzRbw", "comX", "footLx", "footRx", "comToL", "cmdL", "actL", "cmdR", "actR")] for r in rows], dtype=np.float32) for i, rows in frames.items()})
  print(json.dumps({k: v for k, v in result.items() if k != "attributions"}, indent=2))
  print("attributions:", json.dumps(attributions, indent=1))
  for i, tl in timelines.items():
    print(f"--- env{i} death timeline (every 2nd of last 24 rows) ---")
    for r in tl:
      print(f"t{r['t']:5.2f} fzL{r['fzLbw']:5.2f} fzR{r['fzRbw']:5.2f} comX{r['comX']:6.3f} footL{r['footLx']:6.3f} comToL{r['comToL']:+.3f} cmdL{r['cmdL']:+.2f} actL{r['actL']:+.2f}")


if __name__ == "__main__":
  tyro.cli(main)
