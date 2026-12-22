"""Q3 foot placement check: are the feet splayed/asymmetric from sitting?

model_1147 deterministic, 16 envs. Record at STAND_FINAL entry and just before
death: world x/y of both ankle_roll frames, hip_yaw & hip_roll actual angles,
left/right foot Fz. Compare vs home default foot y (from a static reset).
"""
import sys, os, json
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
from dataclasses import asdict
from sit_stand.mdp.state import compute_metrics, get_state, PHASE_STAND_FINAL, robot_weight


def main(
    checkpoint: str,
    out: str = "logs/stage1a/q3_foot_place.json",
    episodes: int = 16,
    seed: int = 42,
    episode_length_s: float = 10.0,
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
  runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), str(Path(out).parent / "_q3f_tmp"), device)
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  robot = env.scene["robot"]
  st = get_state(env)
  names = list(robot.joint_names)
  ji = {n: k for k, n in enumerate(names)}
  bl = robot.body_names.index("left_ankle_roll_link")
  br = robot.body_names.index("right_ankle_roll_link")
  n = cfg.scene.num_envs
  dt = float(env.step_dt)
  steps = int(round(float(episode_length_s) / dt))
  bw = robot_weight(env).clamp(min=1.0)

  obs, _ = env_wrapped.reset()
  # home foot positions right after reset (before sitting)
  p0 = robot.data.body_link_pos_w
  home = {"footL_y": [round(float(p0[i, bl, 1]), 4) for i in range(n)],
          "footR_y": [round(float(p0[i, br, 1]), 4) for i in range(n)],
          "footL_x": [round(float(p0[i, bl, 0]), 4) for i in range(n)],
          "footR_x": [round(float(p0[i, br, 0]), 4) for i in range(n)]}

  entered = [-1] * n
  entry_rows = [None] * n
  death_rows = [None] * n
  finished = torch.zeros(n, dtype=torch.bool, device=device)
  tm = env.termination_manager
  term_names = list(getattr(tm, "active_terms", None) or [])
  term_reason = ["running"] * n

  def snap(i, m):
    p = robot.data.body_link_pos_w
    q = robot.data.joint_pos[i]
    return {
      "footL": [round(float(v), 4) for v in p[i, bl]],
      "footR": [round(float(v), 4) for v in p[i, br]],
      "L_yaw": round(float(q[ji["left_hip_yaw_joint"]]), 3),
      "R_yaw": round(float(q[ji["right_hip_yaw_joint"]]), 3),
      "L_roll": round(float(q[ji["left_hip_roll_joint"]]), 3),
      "R_roll": round(float(q[ji["right_hip_roll_joint"]]), 3),
      "fzLbw": round(float(m["left_foot_force"][i] / bw[i]), 3),
      "fzRbw": round(float(m["right_foot_force"][i] / bw[i]), 3),
    }

  for step in range(steps):
    with torch.no_grad():
      actions = policy(obs)  # stochastic sampling; foot placement stats don't need determinism
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    m = compute_metrics(env)
    active = ~finished
    in_final = (st.phase == PHASE_STAND_FINAL) & active
    for i in torch.nonzero(in_final, as_tuple=False).flatten().tolist():
      if entered[i] < 0:
        entered[i] = step
        entry_rows[i] = snap(i, m)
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
      for i in torch.nonzero(fresh, as_tuple=False).flatten().tolist():
        death_rows[i] = snap(i, m)
    if bool(dones.any()):
      env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
    finished = finished | fresh

  env.close()
  result = {
    "home_after_reset": home,
    "episodes": [
      {"env": i, "term": term_reason[i], "entry": entry_rows[i], "death": death_rows[i]}
      for i in range(n) if entry_rows[i] is not None
    ],
  }
  Path(out).parent.mkdir(parents=True, exist_ok=True)
  Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
  # summary
  splay_entry = [r["entry"]["footL"][1] - r["entry"]["footR"][1] for r in result["episodes"]]
  splay_death = [r["death"]["footL"][1] - r["death"]["footR"][1] for r in result["episodes"] if r["death"]]
  home_splay = [home["footL_y"][i] - home["footR_y"][i] for i in range(n)]
  print("home splay (L-R y):", [round(s, 3) for s in home_splay])
  print("entry splay:", [round(s, 3) for s in splay_entry])
  print("death splay:", [round(s, 3) for s in splay_death])
  for r in result["episodes"][:6]:
    print(f"env{r['env']} term={r['term']} entry L{r['entry']['footL']} R{r['entry']['footR']} yaw {r['entry']['L_yaw']}/{r['entry']['R_yaw']} | death L{r['death']['footL']} R{r['death']['footR']}")

if __name__ == "__main__":
  tyro.cli(main)
