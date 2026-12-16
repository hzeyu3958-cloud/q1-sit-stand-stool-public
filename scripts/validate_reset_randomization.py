#!/usr/bin/env python
"""Validate randomized reset layouts: raw collision rate, per-env filtering and
per-episode friction randomization.

Runs only resets (no actions, no training) in the GPU simulator.

Usage (WSL conda env q1-train, from project root):
  python scripts/validate_reset_randomization.py --out logs/checks/reset_validation.json
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import tyro  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from sit_stand.config import SitStandEnvCfg, apply_stage_defaults  # noqa: E402
from sit_stand.mdp import state as sm  # noqa: E402


@dataclass
class Args:
  out: str = "logs/checks/reset_validation.json"
  seed: int = 42
  num_envs: int = 32
  resets: int = 32


OLD_WIDE = {
  "stool_dx": (-0.03, 0.03),
  "stool_dy": (-0.02, 0.02),
  "stool_z": (-0.02, 0.02),
  "robot_yaw": (-0.10, 0.10),
  "robot_xy": (-0.02, 0.02),
}


def _set_ranges(env, ranges: dict):
  params = env.event_manager.get_term_cfg("reset_sit_stand").params
  for k, v in ranges.items():
    params[k] = tuple(v)


def _set_filter(env, on: bool):
  params = env.event_manager.get_term_cfg("reset_sit_stand").params
  params["filter_initial_contacts"] = bool(on)


def _run_case(env, args, label: str, ranges: dict, filter_on: bool):
  _set_ranges(env, ranges)
  _set_filter(env, filter_on)
  sm.reset_reset_stats(env)
  torch.manual_seed(args.seed)
  direct_invalid = 0
  for _ in range(args.resets):
    env.reset()
    if not filter_on:
      # measure raw invalid layouts directly when the filter is disabled
      sm._refresh_contacts(env)
      direct_invalid += int(sm._layout_invalid(env).sum().item())
  stats = sm.get_reset_stats(env)
  raw_rejected = stats["raw_rejected"] if filter_on else direct_invalid
  # Check final state validity after the last reset batch.
  sm._refresh_contacts(env)
  invalid = sm._layout_invalid(env)
  n_final_invalid = int(invalid.sum().item())
  total = args.num_envs * args.resets
  out = {
    "label": label,
    "filter": filter_on,
    "ranges": {k: list(v) for k, v in ranges.items()},
    "num_envs": args.num_envs,
    "resets": args.resets,
    "layouts_total": total,
    "raw_rejected_layouts": raw_rejected,
    "raw_rejection_rate": round(raw_rejected / max(total, 1), 4),
    "envs_resampled": stats["envs_resampled"],
    "total_resamples": stats["total_resamples"],
    "max_tries_exceeded": stats["max_tries_exceeded"],
    "final_invalid_reported": stats["final_invalid"],
    "final_invalid_after_last_reset": n_final_invalid,
  }
  print(
    f"[{label}] layouts={total} raw_rejected={out['raw_rejected_layouts']} "
    f"({out['raw_rejection_rate']:.1%}) resampled_envs={out['envs_resampled']} "
    f"resamples={out['total_resamples']} exceeded={out['max_tries_exceeded']} "
    f"final_invalid={n_final_invalid}"
  )
  return out


def main() -> None:
  args = tyro.cli(Args)
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  assert isinstance(cfg, SitStandEnvCfg)
  apply_stage_defaults(cfg, "randomized")
  narrow = {k: getattr(cfg.rand, k) for k in OLD_WIDE}
  cfg.scene.num_envs = args.num_envs
  cfg.auto_reset = False
  cfg.seed = args.seed
  for group in cfg.observations.values():
    group.enable_corruption = False

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  results = []
  try:
    env.reset()
    # 1) old wide ranges without filter -> raw collision rate
    results.append(_run_case(env, args, "old_wide_no_filter", OLD_WIDE, False))
    # 2) old wide ranges with per-env filter -> should end with 0 invalid
    results.append(_run_case(env, args, "old_wide_with_filter", OLD_WIDE, True))
    # 3) current narrow ranges without filter
    results.append(_run_case(env, args, "narrow_no_filter", narrow, False))
    # 4) current narrow ranges with filter
    results.append(_run_case(env, args, "narrow_with_filter", narrow, True))
    # 5) boundary corner (all max) with filter -> expect resampling attempts
    corner_max = {
      "stool_dx": (0.03, 0.03), "stool_dy": (0.02, 0.02), "stool_z": (0.02, 0.02),
      "robot_yaw": (0.10, 0.10), "robot_xy": (-0.02, -0.02),
    }
    results.append(_run_case(env, args, "old_wide_corner_max_with_filter", corner_max, True))
    # 6) per-episode friction randomization on a single-env reset
    frictions = []
    try:
      seat_geom_idx = list(env.scene["stool"].geom_names).index("seat_geom")
      gids = env.scene["stool"].indexing.geom_ids
      gid = int(gids[seat_geom_idx].item())
      _set_ranges(env, narrow)
      _set_filter(env, True)
      for _ in range(6):
        env.reset()
        frictions.append(round(float(env.sim.model.geom_friction[0, gid, 0].item()), 4))
    except Exception as e:  # pragma: no cover
      frictions = [f"error: {e!r}"]
    print("seat friction across 6 resets:", frictions)

    out_path = Path(args.out)
    if not out_path.is_absolute():
      out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
      json.dumps(
        {"cases": results, "seat_friction_6_resets": frictions, "seed": args.seed},
        indent=2,
        ensure_ascii=False,
      ),
      encoding="utf-8",
    )
    print("saved ->", out_path)
  finally:
    env.close()


if __name__ == "__main__":
  main()
