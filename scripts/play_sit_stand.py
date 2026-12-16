#!/usr/bin/env python
"""Play back a Q1-SitStand-Stool-v0 policy from the standing pose.

The episode starts from the standing default pose via the task reset event.
During playback the robot root / joints are NEVER rewritten and nothing is
pinned: only ``env.step(actions)`` is called with the policy's actions.

Example:
  python scripts/play_sit_stand.py --checkpoint logs/.../model_100.pt \
      --render true --out-dir play_outputs
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from sit_stand.config import SitStandEnvCfg  # noqa: E402
from sit_stand.mdp.state import compute_metrics, get_state  # noqa: E402


@dataclass
class PlayArgs:
  checkpoint: str
  seconds: float = 15.0
  out_dir: str = "play_outputs"
  render: str = "false"
  seed: int = 0
  task_id: str = "Q1-SitStand-Stool-v0"


def main() -> None:
  args = tyro.cli(PlayArgs)
  render = args.render.lower() in ("true", "1", "yes")
  out_dir = Path(args.out_dir)
  if not out_dir.is_absolute():
    out_dir = ROOT / out_dir
  out_dir.mkdir(parents=True, exist_ok=True)

  cfg = load_env_cfg(args.task_id, play=True)
  assert isinstance(cfg, SitStandEnvCfg)
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  for group in cfg.observations.values():
    group.enable_corruption = False

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(
    cfg=cfg, device=device, render_mode="rgb_array" if render else None
  )
  env_wrapped = RslRlVecEnvWrapper(env)
  agent_cfg = load_rl_cfg(args.task_id)
  runner = MjlabOnPolicyRunner(
    env_wrapped, asdict(agent_cfg), str(out_dir / "_runner_tmp"), device
  )
  runner.load(args.checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()

  dt = float(env.step_dt)
  max_steps = int(round(args.seconds / dt))
  obs, _ = env_wrapped.reset()

  phase_names = ["stand_init", "squat", "sit", "rise", "stand_final"]
  phase_log = []
  contact_intervals = []
  cur_start = None
  frames = []
  keyframes = {}
  ever_contact = False
  last_contact = False

  for step in range(max_steps):
    t = step * dt
    with torch.no_grad():
      actions = policy(obs)
    obs, rewards, dones, extras = env_wrapped.step(actions)
    m = compute_metrics(env)
    st = get_state(env)
    ph = int(st.phase[0].item())
    if not phase_log or phase_log[-1]["phase"] != ph:
      phase_log.append({"time": round(t, 3), "phase": ph, "name": phase_names[ph]})

    seat = bool(m["seat_contact"][0].item())
    if seat and cur_start is None:
      cur_start = t
      ever_contact = True
      if "first_contact" not in keyframes and render:
        keyframes["first_contact"] = env.render()
    if not seat and cur_start is not None:
      contact_intervals.append([round(cur_start, 3), round(t, 3)])
      cur_start = None
    if last_contact and not seat and render and "left_seat" not in keyframes:
      keyframes["left_seat"] = env.render()
    last_contact = seat
    if bool(st.success[0].item()) and "success" not in keyframes and render:
      keyframes["success"] = env.render()
    if render:
      frames.append(env.render())
    if bool(dones[0].item()):
      break

  t_end = (step + 1) * dt
  if cur_start is not None:
    contact_intervals.append([round(cur_start, 3), round(t_end, 3)])

  final = compute_metrics(env)
  st = get_state(env)
  summary = {
    "checkpoint": args.checkpoint,
    "seconds": round(t_end, 3),
    "steps": step + 1,
    "phase_timeline": phase_log,
    "seat_contact_intervals": contact_intervals,
    "success": bool(st.success[0].item()),
    "ever_seat_contact": ever_contact,
    "final_pelvis_height": round(float(final["pelvis_z"][0].item()), 4),
    "final_torso_tilt_rad": round(float(final["torso_tilt"][0].item()), 4),
    "final_phase": phase_names[int(st.phase[0].item())],
    "note": "root/joint states were not rewritten during playback",
  }
  (out_dir / "play_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  if render and frames:
    import imageio.v2 as imageio

    video_path = out_dir / "play.mp4"
    writer = imageio.get_writer(
      str(video_path), fps=int(round(1.0 / dt)), macro_block_size=1
    )
    for fr in frames:
      writer.append_data(np.asarray(fr))
    writer.close()
    for tag, fr in keyframes.items():
      imageio.imwrite(str(out_dir / f"play_{tag}.png"), np.asarray(fr))
    summary["video"] = str(video_path)
    summary["keyframes"] = sorted(keyframes.keys())
    (out_dir / "play_summary.json").write_text(
      json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

  print(json.dumps(summary, indent=2, ensure_ascii=False))
  env.close()


if __name__ == "__main__":
  main()
