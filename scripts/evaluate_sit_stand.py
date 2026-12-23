#!/usr/bin/env python
"""Evaluate a Q1-SitStand-Stool-v0 policy (retrain checklist compliant).

Example:
  python scripts/evaluate_sit_stand.py --checkpoint logs/.../model_100.pt \
      --stage sit --episodes 20 --seed 42 --render false

Protocol:
  * single environment, auto_reset disabled, observation noise off;
  * every episode starts from the standing pose (task reset event);
  * ``--stage`` is REQUIRED so the actual stage config is explicit; the actual
    sampled layout / seed / friction is saved next to the results;
  * effective weight bearing (upward seat support force / robot weight) is
    required for "sit stable"; continuous timers come from the MDP state
    machine (same criterion as training);
  * failure priority: any failure termination (tilt / forbidden / soft limit /
    penetration / non-finite) or unstable final state fails the episode even
    if success had been reached earlier; the first failure time & snapshot are
    saved;
  * records per-joint soft-limit excess and first violation time, support
    fraction, contact intervals, continuous sit / stand durations, final
    standing height & tilt, max joint velocity / action / penetration.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402
import yaml  # noqa: E402
import mujoco  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from sit_stand.config import (  # noqa: E402
  SitStandEnvCfg,
  apply_stage_defaults,
  sync_action_scale,
  sync_obs_extras,
  sync_reward_weights,
)
from sit_stand.mdp.state import (  # noqa: E402
  PHASE_NAMES,
  PHASE_SIT,
  PHASE_STAND_FINAL,
  compute_metrics,
  episode_passed,
  episode_passed_long,
  episode_passed_sit,
  get_state,
)


class _AnyTagLoader(yaml.SafeLoader):
  """Safe loader that keeps unknown python/* tags as plain values.

  mjlab's params/env.yaml contains !!python/name/object/apply/tuple tags for
  callables and tuples. We only need the plain configuration values for
  provenance, so every python tag is reduced to its scalar/list/dict value.
  """


def _any_python_tag(loader, _tag_suffix, node):
  if isinstance(node, yaml.ScalarNode):
    return loader.construct_scalar(node)
  if isinstance(node, yaml.SequenceNode):
    return loader.construct_sequence(node, deep=True)
  return loader.construct_mapping(node, deep=True)


_AnyTagLoader.add_multi_constructor("tag:yaml.org,2002:python/", _any_python_tag)


def _load_training_checkpoint_config(checkpoint: str, explicit: str = "") -> dict | None:
  """Load the TRUE training config saved next to a checkpoint (read-only).

  Returns a small provenance dict from ``params/env.yaml`` and
  ``params/agent.yaml`` (stage, actual reward weights/term weights,
  randomization, reference, thresholds, key agent settings), or None.
  """
  ckpt_path = Path(checkpoint)
  if not ckpt_path.is_absolute():
    ckpt_path = ROOT / ckpt_path
  env_yaml = Path(explicit) if explicit else ckpt_path.parent / "params" / "env.yaml"
  if not env_yaml.exists():
    return None
  try:
    env_d = yaml.load(env_yaml.read_text(encoding="utf-8"), Loader=_AnyTagLoader) or {}
  except Exception as exc:  # pragma: no cover - provenance is best effort
    return {"source_env_yaml": str(env_yaml), "load_error": str(exc)}
  out = {
    "source_env_yaml": str(env_yaml),
    "source_agent_yaml": None,
    "stage": env_d.get("stage"),
    "support_reward_require_sit_ok": env_d.get("support_reward_require_sit_ok"),
    "backward_penalty_until_sit_achieved": env_d.get(
      "backward_penalty_until_sit_achieved"
    ),
    "reward_weights": env_d.get("reward_weights"),
    "reward_term_weights": {
      k: (v.get("weight") if isinstance(v, dict) else None)
      for k, v in (env_d.get("rewards") or {}).items()
    },
    "reward_term_params_subset": {
      k: {
        pk: (vv if isinstance(vv, (int, float, bool, str, type(None))) else None)
        for pk, vv in (v.get("params") or {}).items()
      }
      for k, v in (env_d.get("rewards") or {}).items()
      if k in ("ref_tracking", "seat_support", "load_dense", "backward_pitch_angvel", "sit_progress")
      and isinstance(v, dict)
    },
    "randomization": env_d.get("rand"),
    "thresholds": env_d.get("thresholds"),
    "reference": env_d.get("reference"),
    "elbow_cap": env_d.get("elbow_cap"),
    "ankle_cap": env_d.get("ankle_cap"),
    "balance_tracking": env_d.get("balance_tracking"),
    "landing_gating": env_d.get("landing_gating"),
    "load_shaping": env_d.get("load_shaping"),
    "scale_rewards_by_dt": env_d.get("scale_rewards_by_dt"),
    "episode_length_s": env_d.get("episode_length_s"),
  }
  agent_yaml = ckpt_path.parent / "params" / "agent.yaml"
  if agent_yaml.exists():
    try:
      agent_d = yaml.load(agent_yaml.read_text(encoding="utf-8"), Loader=_AnyTagLoader) or {}
      out["source_agent_yaml"] = str(agent_yaml)
      out["agent"] = {
        k: agent_d.get(k)
        for k in (
          "seed",
          "max_iterations",
          "num_steps_per_env",
          "save_interval",
          "experiment_name",
          "logger",
        )
      }
    except Exception as exc:  # pragma: no cover
      out["agent_load_error"] = str(exc)
  return out


def _load_training_env_yaml(checkpoint: str, explicit: str = "") -> dict | None:
  """Return raw training params/env.yaml dict (for applying runtime config)."""
  ckpt_path = Path(checkpoint)
  if not ckpt_path.is_absolute():
    ckpt_path = ROOT / ckpt_path
  env_yaml = Path(explicit) if explicit else ckpt_path.parent / "params" / "env.yaml"
  if not env_yaml.exists():
    return None
  try:
    return yaml.load(env_yaml.read_text(encoding="utf-8"), Loader=_AnyTagLoader) or {}
  except Exception:
    return None


@dataclass
class EvalArgs:
  checkpoint: str
  stage: str  # required: "sit" | "rise15" | "full" | "randomized"
  episodes: int = 20
  seed: int = 42
  render: str = "false"  # "true"/"false" (string so `--render false` works)
  task_id: str = "Q1-SitStand-Stool-v0"
  out_dir: str = "eval_outputs"
  max_steps: int = 0  # 0 -> use episode_length_s from config
  train_env_yaml: str = ""  # optional explicit training params/env.yaml for provenance
  allow_missing_train_config: bool = False
  """Allow evaluating without the checkpoint's params/env.yaml (NOT recommended:
  the environment then uses the default reference/thresholds, not the trained
  ones)."""
  frame_log: bool = True
  """Write the per-frame audit log (jsonl) and run the host-side contact
  mirror. Turn OFF for screening runs: it is the dominant cost per step, so
  disabling it makes a 20-episode validation several times faster."""
  episode_length_s: float = 0.0  # 0 -> keep config; else override cfg.episode_length_s
  long_target_s: float = 0.0  # 0 -> legacy stage scoring; >0 -> long-hold acceptance
  spawn_seated_real_hold: bool = False
  """Acceptance mode: spawn seated (planted feet) but accrue the sit hold for
  real — the rise stays gated until the robot has actually held the seat for
  thresholds.sit_hold_time (15 s with stage rise15)."""


def _load_policy(env, env_wrapped, task_id: str, checkpoint: str, device: str, tmp_dir: Path):
  agent_cfg = load_rl_cfg(task_id)
  tmp_dir.mkdir(parents=True, exist_ok=True)
  runner = MjlabOnPolicyRunner(
    env_wrapped, asdict(agent_cfg), str(tmp_dir), device
  )
  runner.load(checkpoint)
  policy = runner.alg.get_policy()
  policy.eval()
  return policy


def _torso_pitch(quat: torch.Tensor) -> float:
  """Fore-aft torso pitch from quaternion (forward lean positive)."""
  w, x, y, z = [float(v) for v in quat]
  up_x = 2.0 * (x * z + w * y)
  up_z = 1.0 - 2.0 * (x * x + y * y)
  return math.atan2(up_x, up_z)


def _seat_friction(env) -> float | None:
  """Best-effort read of the stool seat friction for env 0."""
  try:
    stool = env.scene["stool"]
    geom_ids = getattr(stool.indexing, "geom_ids", None)
    if geom_ids is not None:
      gf = env.sim.model.geom_friction[0, geom_ids]
      # find the seat geom by name if names available
      names = getattr(stool, "geom_names", None)
      if names is not None and "seat_geom" in names:
        idx = list(names).index("seat_geom")
        return float(gf[idx][0].item())
      return float(gf[0][0].item())
  except Exception:
    return None
  return None


def main() -> None:
  args = tyro.cli(EvalArgs)
  if args.stage not in ("sit", "rise15", "rise_a", "full", "randomized"):
    raise SystemExit("--stage must be one of sit / rise15 / full / randomized")
  render = args.render.lower() in ("true", "1", "yes")
  out_dir = Path(args.out_dir)
  if not out_dir.is_absolute():
    out_dir = ROOT / out_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "failures").mkdir(exist_ok=True)
  (out_dir / "frames").mkdir(exist_ok=True)
  (out_dir / "videos").mkdir(exist_ok=True)
  (out_dir / "frame_logs").mkdir(exist_ok=True)

  cfg = load_env_cfg(args.task_id)
  assert isinstance(cfg, SitStandEnvCfg)
  apply_stage_defaults(cfg, args.stage)
  if args.spawn_seated_real_hold:
    _rs = cfg.events.get("reset_sit_stand")
    if _rs is None:
      raise SystemExit("spawn_seated_real_hold requires the reset_sit_stand event")
    _rs.params["init_seated"] = True
    _rs.params["preset_sit_hold"] = True  # obs stay exactly as trained
    _rs.params["seated_snapshot_file"] = "logs/stage1a/seated_snapshots_m399.npz"
    if bool(getattr(cfg, "wait_go_enabled", False)):
      # rise13: the release signal itself carries the acceptance gate.
      cfg.wait_go_fixed_s = float(args.long_target_s if args.long_target_s > 0.0 else 15.0)
    else:
      cfg.sit_hold_gate_s = float(args.long_target_s if args.long_target_s > 0.0 else 15.0)
  # Apply runtime config (elbow target cap, balance tracking, reference,
  # thresholds, control decimation) actually used to train the checkpoint,
  # so the evaluated environment matches training (not only in the report).
  applied_from_training: dict[str, str] = {}
  train_env_yaml = _load_training_env_yaml(args.checkpoint, args.train_env_yaml)
  if not train_env_yaml and not args.allow_missing_train_config:
    raise SystemExit(
      "[ERROR] training params/env.yaml not found next to the checkpoint:\n"
      f"        {Path(args.checkpoint).parent / 'params' / 'env.yaml'}\n"
      "        Without it the evaluation silently falls back to the DEFAULT\n"
      "        reference/thresholds (e.g. seated_pelvis_z=0.33 instead of the\n"
      "        trained 0.267) and every episode fails within ~2 s.\n"
      "        Use the ORIGINAL checkpoint path, pass --train-env-yaml, or add\n"
      "        --allow-missing-train-config if you really want the defaults."
    )
  if train_env_yaml:
    for key in ("elbow_cap", "ankle_cap", "balance_tracking", "landing_gating", "load_shaping", "reference", "thresholds", "wrist_clearance", "leg_clearance", "joint_soft_margin", "stool"):
      src = train_env_yaml.get(key)
      if isinstance(src, dict):
        dst = getattr(cfg, key)
        for k, v in src.items():
          if hasattr(dst, k):
            try:
              setattr(dst, k, v)
              applied_from_training[f"{key}.{k}"] = "training_env.yaml"
            except Exception:
              pass
    if isinstance(train_env_yaml.get("decimation"), (int, float)):
      cfg.decimation = int(train_env_yaml["decimation"])
      applied_from_training["decimation"] = "training_env.yaml"
    if "arm_waist_action_scale" in train_env_yaml:
      try:
        cfg.arm_waist_action_scale = float(train_env_yaml["arm_waist_action_scale"])
        sync_action_scale(cfg)
        applied_from_training["arm_waist_action_scale"] = "training_env.yaml"
      except Exception:
        pass
    if "arm_action_scale" in train_env_yaml:
      try:
        cfg.arm_action_scale = float(train_env_yaml["arm_action_scale"])
        sync_action_scale(cfg)
        applied_from_training["arm_action_scale"] = "training_env.yaml"
      except Exception:
        pass
    if "obs_extras" in train_env_yaml:
      _oe = train_env_yaml["obs_extras"]
      cfg.obs_extras = (
        _oe if isinstance(_oe, bool) else str(_oe).strip().lower() in ("1", "true", "yes")
      )
      applied_from_training["obs_extras"] = "training_env.yaml"
    if "pitch_ema_tau_s" in train_env_yaml:
      try:
        cfg.pitch_ema_tau_s = float(train_env_yaml["pitch_ema_tau_s"])
        applied_from_training["pitch_ema_tau_s"] = "training_env.yaml"
      except Exception:
        pass
    if "stand_final_bias_enabled" in train_env_yaml:
      cfg.stand_final_bias_enabled = bool(train_env_yaml["stand_final_bias_enabled"])
      applied_from_training["stand_final_bias_enabled"] = "training_env.yaml"
    if "stand_final_ref_bias" in train_env_yaml:
      _b = train_env_yaml["stand_final_ref_bias"]
      cfg.stand_final_ref_bias = dict(_b) if _b else {}
      applied_from_training["stand_final_ref_bias"] = "training_env.yaml"
    if "wait_go_enabled" in train_env_yaml:
      cfg.wait_go_enabled = bool(train_env_yaml["wait_go_enabled"])
      applied_from_training["wait_go_enabled"] = "training_env.yaml"
    for _k in ("wait_go_min_s", "wait_go_max_s", "early_leave_weight"):
      if _k in train_env_yaml:
        try:
          setattr(cfg, _k, float(train_env_yaml[_k]))
        except Exception:
          pass
    sync_reward_weights(cfg)
    sync_obs_extras(cfg)
    if str(train_env_yaml.get("stage", "")) == "rise_a" and bool(cfg.obs_extras):
      # Training ran with the rise_a stage which appends the rise_u observation
      # term (+1 dim). The eval stage may differ (e.g. rise15); restore the
      # term so the checkpoint obs dim matches (95 vs 94 crash otherwise).
      from sit_stand.config import ObservationTermCfg as _OTC
      from sit_stand.mdp import observations as _obs_mod
      for _gname in ("actor", "critic"):
        _grp = cfg.observations.get(_gname)
        if _grp is not None and "rise_u" not in _grp.terms:
          _grp.terms["rise_u"] = _OTC(func=_obs_mod.rise_u, params={})
      applied_from_training["rise_u_term"] = "training_env.yaml(stage=rise_a)"
  if args.episode_length_s > 0.0:
    cfg.episode_length_s = float(args.episode_length_s)
  cfg.scene.num_envs = 1
  cfg.auto_reset = False
  cfg.seed = args.seed
  for group in cfg.observations.values():
    group.enable_corruption = False

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(
    cfg=cfg, device=device, render_mode="rgb_array" if render else None
  )
  env_wrapped = RslRlVecEnvWrapper(env)
  policy = _load_policy(
    env, env_wrapped, args.task_id, args.checkpoint, device, out_dir / "_runner_tmp"
  )

  robot = env.scene["robot"]
  dt = float(env.step_dt)
  max_steps = args.max_steps or int(round(cfg.episode_length_s / dt))
  long_target_frames = (
    int(math.ceil(float(args.long_target_s) / dt - 1e-9))
    if args.long_target_s > 0.0 else 0
  )
  print(
    f"[INFO] control_dt={dt:.4f}s episode_length_s={cfg.episode_length_s} "
    f"max_steps={max_steps} long_target_s={args.long_target_s} "
    f"target_frames={long_target_frames} "
    f"milestone_frames(1/15/60s)="
    f"{int(math.ceil(1.0/dt-1e-9))}/{int(math.ceil(15.0/dt-1e-9))}/{int(math.ceil(60.0/dt-1e-9))}"
  )
  term_names = [n for n in env.termination_manager.active_terms if n != "time_out"]
  joint_names = list(robot.joint_names)
  # ---- resolved run configuration (what was actually trained/evaluated) ----
  try:
    obs_dims = {
      g: (list(dims) if isinstance(dims, tuple) else int(dims))
      for g, dims in env.observation_manager.group_obs_dim.items()
    }
  except Exception:
    obs_dims = {}
  act_cfg = cfg.actions["joint_pos"]
  scale_obj = getattr(act_cfg, "scale", None)
  try:
    action_scale = (
      {str(k): float(v) for k, v in scale_obj.items()}
      if isinstance(scale_obj, dict) else float(scale_obj)
    )
  except Exception:
    action_scale = str(scale_obj)
  # Two separate records:
  #  * evaluation_config  = config actually used to run the rollout below
  #    (stage defaults rebuilt from --stage; reward terms do NOT affect the
  #    deterministic policy actions or the termination checks).
  #  * training_checkpoint_config = true config saved with the checkpoint
  #    (params/env.yaml / agent.yaml of the training run), if available.
  evaluation_config = {
    "stage": args.stage,
    "stage_defaults_rebuilt": True,
    "obs_dims": obs_dims,
    "obs_terms_actor": list(cfg.observations["actor"].terms.keys()),
    "obs_terms_critic": list(cfg.observations["critic"].terms.keys()),
    "joint_names": joint_names,
    "action_scale": action_scale,
    "action_term": type(act_cfg).__name__,
    "support_reward_require_sit_ok": bool(cfg.support_reward_require_sit_ok),
    "backward_penalty_until_sit_achieved": bool(
      cfg.backward_penalty_until_sit_achieved
    ),
    "reward_weights": asdict(cfg.reward_weights),
    "reward_term_weights": {k: float(v.weight) for k, v in cfg.rewards.items()},
    "reward_params_subset": {
      k: dict(cfg.rewards[k].params)
      for k in ("ref_tracking", "seat_support", "load_dense", "backward_pitch_angvel", "sit_progress")
      if k in cfg.rewards
    },
    "reference": asdict(cfg.reference),
    "thresholds": asdict(cfg.thresholds),
    "randomization": asdict(cfg.rand),
    "stool": asdict(cfg.stool),
    "elbow_cap": asdict(cfg.elbow_cap),
    "ankle_cap": asdict(cfg.ankle_cap),
    "load_shaping": asdict(cfg.load_shaping),
    "balance_tracking": asdict(cfg.balance_tracking),
    "landing_gating": asdict(cfg.landing_gating),
    "action_elbow_cap_enabled": bool(
      getattr(act_cfg, "elbow_cap_enabled", None)
    ),
    "action_ankle_cap_enabled": bool(
      getattr(act_cfg, "ankle_cap_enabled", None)
    ),
    "action_elbow_soft_upper_margin": getattr(
      act_cfg, "elbow_soft_upper_margin", None
    ),
    "action_elbow_cap_k_below_u": getattr(act_cfg, "elbow_cap_k_below_u", None),
    "action_ankle_soft_margin": getattr(act_cfg, "ankle_soft_margin", None),
    "action_ankle_cap_k": getattr(act_cfg, "ankle_cap_k", None),
    "applied_from_training_checkpoint": applied_from_training,
    "control_dt": float(env.step_dt),
    "decimation": int(cfg.decimation),
    "episode_length_s": float(cfg.episode_length_s),
    "long_target_s": float(args.long_target_s),
    "scale_rewards_by_dt": bool(cfg.scale_rewards_by_dt),
    "note": (
      "Reward terms do not affect deterministic policy actions or termination "
      "in this evaluation; they are recorded for provenance only."
    ),
  }
  training_checkpoint_config = _load_training_checkpoint_config(
    args.checkpoint, args.train_env_yaml
  )
  soft_lo = robot.data.soft_joint_pos_limits[0, :, 0].detach().cpu().numpy()
  soft_hi = robot.data.soft_joint_pos_limits[0, :, 1].detach().cpu().numpy()
  elbow_names = ("left_elbow_joint", "right_elbow_joint")
  elbow_joint_idx = [joint_names.index(n) for n in elbow_names]
  torso_idx = list(robot.body_names).index("torso_link")
  action_term = env.action_manager.get_term("joint_pos")
  # ---- diagnostic joint set (hip/knee/ankle actual & target) ----
  diag_joint_names = (
    "left_hip_pitch_joint", "right_hip_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
  )
  diag_joint_idx = {
    nm: joint_names.index(nm) for nm in diag_joint_names if nm in joint_names
  }
  _tgt_names = [
    str(n).split("/")[-1] for n in getattr(action_term, "_target_names", [])
  ]
  diag_target_col = {
    nm: _tgt_names.index(nm) for nm in diag_joint_names if nm in _tgt_names
  }

  # ---- host MuJoCo mirror for per-frame contacts & wrist distance ---------
  mj_model = env.sim.mj_model
  mj_data = mujoco.MjData(mj_model)

  def _geom_body_name(gid: int) -> str:
    bid = int(mj_model.geom_bodyid[gid])
    return mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""

  def _geom_name(gid: int) -> str:
    return mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""

  stool_geoms = [i for i in range(mj_model.ngeom) if "stool" in _geom_body_name(i)]
  # foot collision geoms: used for the per-frame foot xy audit (lateral drift
  # diagnosis needs real foot positions, not the single-contact force reading)
  foot_geom_ids = {
    side: [
      i
      for i in range(mj_model.ngeom)
      if f"{side}_foot" in _geom_name(i) and "collision" in _geom_name(i)
    ]
    for side in ("left", "right")
  }
  wrist_geoms = [i for i in range(mj_model.ngeom) if "wrist" in _geom_body_name(i)]
  seat_geom_id = None
  for g in stool_geoms:
    if "seat_geom" in _geom_name(g):
      seat_geom_id = g
      break
  if seat_geom_id is None and stool_geoms:
    seat_geom_id = stool_geoms[0]
  wrist_verts: list[tuple[int, np.ndarray, float]] = []
  for g in wrist_geoms:
    gt = int(mj_model.geom_type[g])
    if gt == mujoco.mjtGeom.mjGEOM_MESH:
      mid = int(mj_model.geom_dataid[g])
      adr = int(mj_model.mesh_vertadr[mid])
      num = int(mj_model.mesh_vertnum[mid])
      verts = np.array(mj_model.mesh_vert[adr:adr + num], dtype=np.float64)
      wrist_verts.append((g, verts, 0.0))
    elif gt == mujoco.mjtGeom.mjGEOM_BOX:
      sx, sy, sz = [float(v) for v in mj_model.geom_size[g]]
      corners = np.array(
        [[sx * i, sy * j, sz * k]
         for i in (-1.0, 1.0) for j in (-1.0, 1.0) for k in (-1.0, 1.0)],
        dtype=np.float64,
      )
      wrist_verts.append((g, corners, 0.0))
    elif gt == mujoco.mjtGeom.mjGEOM_SPHERE:
      wrist_verts.append((g, np.zeros((1, 3), dtype=np.float64), float(mj_model.geom_size[g][0])))
    else:
      wrist_verts.append((g, np.zeros((1, 3), dtype=np.float64), float(mj_model.geom_rbound[g])))

  def _wrist_seat_distance() -> float:
    if seat_geom_id is None or not wrist_verts:
      return float("nan")
    gs = seat_geom_id
    sr = mj_data.geom_xmat[gs].reshape(3, 3)
    sp = mj_data.geom_xpos[gs]
    ssize = np.array(mj_model.geom_size[gs], dtype=np.float64)
    best = float("inf")
    for gw, verts, radius in wrist_verts:
      wr = mj_data.geom_xmat[gw].reshape(3, 3)
      wp = mj_data.geom_xpos[gw]
      pts = wp + verts @ wr.T
      local = (pts - sp) @ sr
      outside = np.maximum(np.abs(local) - ssize, 0.0)
      d = float(np.linalg.norm(outside, axis=1).min()) - radius
      best = min(best, d)
    return best

  def _sync_and_query() -> tuple[float, list[dict]]:
    qpos = env.sim.data.qpos[0].detach().cpu().numpy()
    qvel = env.sim.data.qvel[0].detach().cpu().numpy()
    mj_data.qpos[:] = qpos
    mj_data.qvel[:] = qvel
    try:
      mocap = env.sim.data.mocap_pos[0].detach().cpu().numpy()
      mj_data.mocap_pos[:] = np.asarray(mocap).reshape(mj_data.mocap_pos.shape)
      if hasattr(env.sim.data, "mocap_quat") and mj_data.mocap_quat.size:
        mq = env.sim.data.mocap_quat[0].detach().cpu().numpy()
        mj_data.mocap_quat[:] = np.asarray(mq).reshape(mj_data.mocap_quat.shape)
    except Exception:
      pass
    mujoco.mj_forward(mj_model, mj_data)
    contacts = []
    for ci in range(mj_data.ncon):
      c = mj_data.contact[ci]
      g1, g2 = int(c.geom1), int(c.geom2)
      b1, b2 = _geom_body_name(g1), _geom_body_name(g2)
      if ("stool" in b1) ^ ("stool" in b2):
        robot_body = b1 if "stool" in b2 else b2
        stool_geom = _geom_name(g1 if "stool" in b1 else g2)
        contacts.append({
          "part": robot_body.replace("robot/", ""),
          "stool_geom": stool_geom,
          "dist": round(float(c.dist), 5),
        })
    return _wrist_seat_distance(), contacts

  print(
    f"[INFO] Eval runtime config: elbow_cap_enabled="
    f"{getattr(action_term.cfg, 'elbow_cap_enabled', None)} "
    f"margin={getattr(action_term.cfg, 'elbow_soft_upper_margin', None)} "
    f"k={getattr(action_term.cfg, 'elbow_cap_k_below_u', None)}; "
    f"ankle_cap_enabled={getattr(action_term.cfg, 'ankle_cap_enabled', None)}; "
    f"load_dense_weight={cfg.rewards['load_dense'].weight if 'load_dense' in cfg.rewards else None}; "
    f"balance_tracking={cfg.balance_tracking.enabled}; "
    f"ref_tracking_params={cfg.rewards['ref_tracking'].params}; "
    f"from_training={len(applied_from_training)} fields; "
    f"reference(seated_pelvis_z={cfg.reference.seated_pelvis_z}, "
    f"seated_local_x={cfg.reference.seated_local_x}, "
    f"arm_forward_rad={cfg.reference.arm_forward_rad}); "
    f"control_dt={float(env.step_dt)} decimation={cfg.decimation}"
  )

  episodes_json: list[dict] = []
  first_failure_saved = False

  for ep in range(args.episodes):
    obs, _ = env_wrapped.reset()
    if args.spawn_seated_real_hold:
      from sit_stand.mdp.state import get_state as _get_state
      _get_state(env).long_sit_frames.zero_()
    # ---- episode initial layout (recorded for reproducibility) ----
    st0 = get_state(env)
    init_root = robot.data.root_link_pos_w[0].detach().cpu().numpy()
    init_quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
    init_yaw = float(
      2.0 * np.arctan2(init_quat[3], init_quat[0])
    )  # w,x,y,z
    layout = {
      "stool_pos": [round(float(x), 5) for x in st0.stool_pos[0].detach().cpu().numpy()],
      "seat_top_z": round(float(st0.seat_top_z[0].item()), 5),
      "robot_init_xy": [round(float(init_root[0]), 5), round(float(init_root[1]), 5)],
      "robot_init_yaw_rad": round(init_yaw, 5),
      "seat_friction": _seat_friction(env),
    }

    # ---- per-episode trackers ----
    cur_contact_start: float | None = None
    contact_intervals: list[list[float]] = []
    ever_contact = False
    ever_support_ok = False
    max_support_frac = 0.0
    support_time = 0.0
    left_seat = False
    left_seat_time: float | None = None
    ever_success = False
    success_time: float | None = None
    ever_sit_achieved = False
    sit_achieved_time: float | None = None
    max_joint_vel = 0.0
    max_action = 0.0
    max_penetration = 0.0
    last_seat_contact = False
    done = False
    terminal_reasons: list[str] = []
    truncated = False
    terminated = False
    first_failure_time: float | None = None
    first_failure_reason: str | None = None
    frames = []
    keyframes = {}
    # per-joint soft-limit excess
    joint_excess_max = np.zeros(len(joint_names), dtype=np.float64)
    joint_first_violation: list[float | None] = [None] * len(joint_names)
    # ---- 300-iter acceptance trackers ----
    first_left_foot_off_time: float | None = None
    first_right_foot_off_time: float | None = None
    first_foot_off_time: float | None = None
    first_foot_off_side: str | None = None
    left_foot_contact_frames = 0
    right_foot_contact_frames = 0
    both_feet_contact_frames = 0
    seat_contact_frames = 0
    support_ok_frames = 0
    sit_ok_frames = 0
    hip_support_start_time: float | None = None
    first_support_pelvis_local_xy: list[float] | None = None
    first_support_dxy: float | None = None
    min_dxy = float("inf")
    elbow_target_limited_frames = np.zeros(2, dtype=np.int64)
    elbow_first_target_limited_time: list[float | None] = [None, None]
    elbow_first_actual_exceed_time: list[float | None] = [None, None]
    elbow_actual_excess_max = np.zeros(2, dtype=np.float64)
    elbow_raw_target_max = np.zeros(2, dtype=np.float64)
    elbow_raw_last = np.zeros(2, dtype=np.float64)
    elbow_safe_last = np.zeros(2, dtype=np.float64)
    pitch_samples: list[tuple[float, float, float]] = []
    prev_pitch: float | None = None
    # ---- 4th-round landing/load audit fields ----
    first_enter_xy_range_time: float | None = None
    first_all_sit_conditions_time: float | None = None
    mutex_fail_frames = {
      "xy_only": 0,
      "feet_only": 0,
      "multiple": 0,
      "other": 0,
    }
    frame_log_path = out_dir / "frame_logs" / f"ep{ep:02d}.jsonl"
    frame_log_fh = (
      frame_log_path.open("w", encoding="utf-8")
      if args.frame_log
      else open(os.devnull, "w", encoding="utf-8")
    )
    min_wrist_dist_all = float("inf")

    for step in range(max_steps):
      # End-of-step physical time, unified with diagnose_rollout.py (the
      # metrics / contacts below belong to the state after this control step).
      t = (step + 1) * dt
      with torch.no_grad():
        actions = policy(obs)
      obs_next, rewards, dones, extras = env_wrapped.step(actions)
      obs = obs_next
      m = compute_metrics(env)
      st = get_state(env)

      seat = bool(m["seat_contact"][0].item())
      support_ok = bool(m["support_ok"][0].item())
      support_frac = float(m["support_frac"][0].item())
      left_foot = bool(m["left_foot"][0].item())
      right_foot = bool(m["right_foot"][0].item())
      both_feet = bool(m["both_feet"][0].item())
      sit_ok_now = bool(m["sit_ok"][0].item())
      dxy_now = float(m["dxy"][0].item())
      tilt_now = float(m["torso_tilt"][0].item())
      pen = float(m["seat_penetration"][0].item())
      max_penetration = max(max_penetration, pen)
      max_support_frac = max(max_support_frac, support_frac)
      max_joint_vel = max(
        max_joint_vel, float(robot.data.joint_vel[0].abs().max().item())
      )
      max_action = max(max_action, float(actions[0].abs().max().item()))
      ever_support_ok = ever_support_ok or support_ok
      if support_ok:
        support_time += dt
        support_ok_frames += 1
        if hip_support_start_time is None:
          hip_support_start_time = round(t, 3)
          p_local = m["pelvis_local"][0].detach().cpu().numpy()
          first_support_pelvis_local_xy = [round(float(p_local[0]), 4), round(float(p_local[1]), 4)]
          first_support_dxy = round(dxy_now, 4)
      if seat:
        seat_contact_frames += 1
      if left_foot:
        left_foot_contact_frames += 1
      if right_foot:
        right_foot_contact_frames += 1
      if both_feet:
        both_feet_contact_frames += 1
      if sit_ok_now:
        sit_ok_frames += 1
        if first_all_sit_conditions_time is None:
          first_all_sit_conditions_time = round(t, 3)
      min_dxy = min(min_dxy, dxy_now)
      if first_enter_xy_range_time is None and dxy_now < float(cfg.thresholds.sit_xy_max):
        first_enter_xy_range_time = round(t, 3)
      if support_ok and not sit_ok_now:
        xy_bad = dxy_now >= float(cfg.thresholds.sit_xy_max)
        feet_bad = not both_feet
        tilt_bad = tilt_now >= float(cfg.thresholds.sit_tilt_max)
        n_bad = int(xy_bad) + int(feet_bad) + int(tilt_bad)
        if n_bad >= 2:
          mutex_fail_frames["multiple"] += 1
        elif xy_bad:
          mutex_fail_frames["xy_only"] += 1
        elif feet_bad:
          mutex_fail_frames["feet_only"] += 1
        else:
          mutex_fail_frames["other"] += 1

      # first foot off ground (per side and first side)
      if not left_foot and first_left_foot_off_time is None:
        first_left_foot_off_time = round(t, 3)
        if first_foot_off_time is None:
          first_foot_off_time = round(t, 3)
          first_foot_off_side = "left"
      if not right_foot and first_right_foot_off_time is None:
        first_right_foot_off_time = round(t, 3)
        if first_foot_off_time is None:
          first_foot_off_time = round(t, 3)
          first_foot_off_side = "right"
        elif (
          first_foot_off_time == round(t, 3)
          and first_foot_off_side == "left"
        ):
          first_foot_off_side = "both"

      # soft-limit excess stats (per joint)
      q = robot.data.joint_pos[0].detach().cpu().numpy()
      exc = np.clip(q - soft_hi, 0.0, None) + np.clip(soft_lo - q, 0.0, None)
      joint_excess_max = np.maximum(joint_excess_max, exc)
      for j in np.nonzero((exc > 0.0) & np.array([v is None for v in joint_first_violation]))[0]:
        joint_first_violation[int(j)] = round(t, 3)

      # elbow target cap diagnostics + actual elbow angle excess
      raw_e = action_term.elbow_raw_target_last[0].detach().cpu().numpy()
      safe_e = action_term.elbow_safe_target_last[0].detach().cpu().numpy()
      lim_e = action_term.elbow_target_limited_last[0].detach().cpu().numpy().astype(bool)
      elbow_raw_last = np.asarray(raw_e, dtype=np.float64)
      elbow_safe_last = np.asarray(safe_e, dtype=np.float64)
      elbow_raw_target_max = np.maximum(elbow_raw_target_max, elbow_raw_last)
      elbow_target_limited_frames += lim_e.astype(np.int64)
      e_exc = np.zeros(2, dtype=np.float64)
      for ei in range(2):
        ji = elbow_joint_idx[ei]
        e_exc[ei] = max(
          float(q[ji] - soft_hi[ji]), float(soft_lo[ji] - q[ji]), 0.0
        )
        if lim_e[ei] and elbow_first_target_limited_time[ei] is None:
          elbow_first_target_limited_time[ei] = round(t, 3)
        if e_exc[ei] > 0.0 and elbow_first_actual_exceed_time[ei] is None:
          elbow_first_actual_exceed_time[ei] = round(t, 3)
      elbow_actual_excess_max = np.maximum(elbow_actual_excess_max, e_exc)

      # torso pitch rate samples (world-frame + angle-difference conventions)
      torso_quat = robot.data.body_link_quat_w[0, torso_idx].detach().cpu()
      pitch_now = _torso_pitch(torso_quat)
      diff_rate = 0.0 if prev_pitch is None else (pitch_now - prev_pitch) / dt
      prev_pitch = pitch_now
      w_y = float(robot.data.body_link_ang_vel_w[0, torso_idx, 1].item())
      world_back_deg = max(-math.degrees(w_y), 0.0)
      diff_back_deg = max(-math.degrees(diff_rate), 0.0)
      pitch_samples.append((t, world_back_deg, diff_back_deg))

      # seat contact intervals
      if seat and cur_contact_start is None:
        cur_contact_start = t
        ever_contact = True
        if "first_contact" not in keyframes and render:
          keyframes["first_contact"] = env.render()
      if not seat and cur_contact_start is not None:
        contact_intervals.append([round(cur_contact_start, 3), round(t, 3)])
        cur_contact_start = None
      if last_seat_contact and not seat:
        left_seat = True
        if left_seat_time is None:
          left_seat_time = t
      last_seat_contact = seat

      if bool(st.just_succeeded[0].item()) and success_time is None:
        success_time = t
        ever_success = True
        if render:
          keyframes["success"] = env.render()

      if bool(st.sit_achieved[0].item()) and not ever_sit_achieved:
        ever_sit_achieved = True
        sit_achieved_time = t
        if render:
          keyframes["sit_achieved"] = env.render()

      # failure terminations (after success too -> failure priority)
      if bool(dones[0].item()):
        done = True
        terminated = bool(env.reset_terminated[0].item())
        truncated = bool(env.reset_time_outs[0].item())
        for name in term_names:
          if bool(env.termination_manager.get_term(name)[0].item()):
            terminal_reasons.append(name)
        if terminal_reasons and first_failure_time is None:
          first_failure_time = round(t, 3)
          first_failure_reason = terminal_reasons[0]

      if render:
        frames.append(env.render())

      # ---- per-frame audit log (dxy/load/feet/tilt/wrist/contacts/terminal)
      lf_force = float(m["left_foot_force"][0].item()) if "left_foot_force" in m else None
      rf_force = float(m["right_foot_force"][0].item()) if "right_foot_force" in m else None
      lf_cnt = int(m["left_foot_contacts"][0].item()) if "left_foot_contacts" in m else None
      rf_cnt = int(m["right_foot_contacts"][0].item()) if "right_foot_contacts" in m else None
      p_local_now = m["pelvis_local"][0].detach().cpu().tolist()
      p_vel_w = robot.data.root_link_lin_vel_w[0].detach().cpu().tolist()
      _tgt_last = getattr(action_term, "joint_target_last", None)
      _tgt_np = (
        _tgt_last[0].detach().cpu().numpy() if _tgt_last is not None else None
      )
      joint_actual_now = {
        nm: round(float(q[jidx]), 4) for nm, jidx in diag_joint_idx.items()
      }
      joint_target_now = {
        nm: round(float(_tgt_np[col]), 4)
        for nm, col in diag_target_col.items()
        if _tgt_np is not None
      }
      if args.frame_log:
        wd_frame, stool_contacts = _sync_and_query()
      else:
        wd_frame, stool_contacts = float("nan"), []
      # ---- lateral-drift audit: pelvis yaw/roll + real foot xy + all joints ---
      foot_xy_now = {}
      for side, gids in foot_geom_ids.items():
        if gids:
          xs = [float(mj_data.geom_xpos[g][0]) for g in gids]
          ys = [float(mj_data.geom_xpos[g][1]) for g in gids]
          foot_xy_now[side] = [
            round(sum(xs) / len(xs), 4),
            round(sum(ys) / len(ys), 4),
          ]
      _qw, _qx, _qy, _qz = [
        float(v) for v in robot.data.root_link_quat_w[0].detach().cpu().numpy()
      ]
      pelvis_yaw_now = math.atan2(
        2.0 * (_qw * _qz + _qx * _qy), 1.0 - 2.0 * (_qy * _qy + _qz * _qz)
      )
      pelvis_roll_now = math.atan2(
        2.0 * (_qw * _qx + _qy * _qz), 1.0 - 2.0 * (_qx * _qx + _qy * _qy)
      )
      joint_all_actual = {
        nm: round(float(q[i]), 4) for i, nm in enumerate(joint_names)
      }
      joint_all_target = (
        {nm: round(float(_tgt_np[c]), 4) for c, nm in enumerate(_tgt_names)}
        if _tgt_np is not None
        else {}
      )
      if math.isfinite(wd_frame):
        min_wrist_dist_all = min(min_wrist_dist_all, wd_frame)
      frame_term = [
        name for name in term_names
        if bool(env.termination_manager.get_term(name)[0].item())
      ]
      frame_log_fh.write(
        json.dumps(
          {
            "t": round(t, 3),
            "phase": int(st.phase[0].item()),
            "dxy": round(dxy_now, 5),
            "support_frac": round(support_frac, 5),
            "support_ok": support_ok,
            "sit_ok": sit_ok_now,
            "both_feet": both_feet,
            "left_foot": left_foot,
            "right_foot": right_foot,
            "torso_tilt_rad": round(tilt_now, 5),
            "wrist_min_dist_m": None if not math.isfinite(wd_frame) else round(wd_frame, 5),
            "left_foot_force_n": None if lf_force is None else round(lf_force, 3),
            "right_foot_force_n": None if rf_force is None else round(rf_force, 3),
            "left_foot_contacts": lf_cnt,
            "right_foot_contacts": rf_cnt,
            "pelvis_local_xy_m": [round(float(p_local_now[0]), 5), round(float(p_local_now[1]), 5)],
            "pelvis_vel_w_m_s": [round(float(p_vel_w[0]), 4), round(float(p_vel_w[1]), 4), round(float(p_vel_w[2]), 4)],
            "torso_pitch_signed_rad": round(float(pitch_now), 5),
            "torso_angvel_w_y_rad_s": round(float(w_y), 5),
            "joint_target_rad": joint_target_now,
            "joint_actual_rad": joint_actual_now,
            "pelvis_yaw_rad": round(pelvis_yaw_now, 5),
            "pelvis_roll_rad": round(pelvis_roll_now, 5),
            "foot_xy_m": foot_xy_now,
            "joint_all_target_rad": joint_all_target,
            "joint_all_actual_rad": joint_all_actual,
            "seat_contact": seat,
            "forbidden_torso": bool(m["forbidden_torso_contact"][0].item()),
            "forbidden_leg": bool(m["forbidden_leg_contact"][0].item()),
            "stool_contacts": stool_contacts,
            "terminal": frame_term,
          },
          ensure_ascii=False,
        )
        + "\n"
      )
      if done:
        break

    frame_log_fh.close()
    t_end = (step + 1) * dt
    if cur_contact_start is not None:
      contact_intervals.append([round(cur_contact_start, 3), round(t_end, 3)])

    final = compute_metrics(env)
    final_st = get_state(env)
    final_stand_ok = bool(final["stand_ok"][0].item()) and int(final_st.phase[0].item()) == PHASE_STAND_FINAL
    final_sit_ok = bool(final["sit_ok"][0].item()) and int(final_st.phase[0].item()) == PHASE_SIT

    # ---- independent long-hold counters / stage 1-2 acceptance ----
    long_max_frames = int(final_st.long_sit_max_frames[0].item())
    long_final_frames = int(final_st.long_sit_frames[0].item())
    long_max_d = long_max_frames * dt
    long_final_d = long_final_frames * dt
    full_episode = bool(truncated and not terminated)
    n15 = int(math.ceil(15.0 / dt - 1e-9))
    n60 = int(math.ceil(60.0 / dt - 1e-9))
    hold_15_reached = long_max_frames >= n15
    hold_60_reached = long_max_frames >= n60
    hold_15_passed = bool(
      full_episode
      and episode_passed_long(15.0, long_max_frames, long_final_frames, terminal_reasons, final_sit_ok, dt)
    )
    hold_60_passed = bool(
      full_episode
      and episode_passed_long(60.0, long_max_frames, long_final_frames, terminal_reasons, final_sit_ok, dt)
    )
    long_pass = bool(
      full_episode
      and episode_passed_long(float(args.long_target_s), long_max_frames, long_final_frames, terminal_reasons, final_sit_ok, dt)
    ) if args.long_target_s > 0.0 else False
    t1 = float(final_st.long_sit_1s_time[0].item())
    t15 = float(final_st.long_sit_15s_time[0].item())
    t60 = float(final_st.long_sit_60s_time[0].item())
    elbow_actual_last = (
      robot.data.joint_pos[0, elbow_joint_idx].detach().cpu().numpy()
    )
    pre_peak_world = pre_peak_diff = post_peak_world = post_peak_diff = None
    available_after_support: float | None = None
    if hip_support_start_time is not None:
      t0 = hip_support_start_time
      pre = [s for s in pitch_samples if t0 - 0.2001 <= s[0] < t0]
      post = [s for s in pitch_samples if t0 <= s[0] <= t0 + 0.2001]
      if pre:
        pre_peak_world = round(max(s[1] for s in pre), 2)
        pre_peak_diff = round(max(s[2] for s in pre), 2)
      if post:
        post_peak_world = round(max(s[1] for s in post), 2)
        post_peak_diff = round(max(s[2] for s in post), 2)
      available_after_support = round(t_end - t0, 3)
    elbow_side_names = ("left", "right")

    # ---- outcome with failure priority (stage-specific scoring) ----
    is_sit_stage = args.stage == "sit"
    if is_sit_stage:
      if args.long_target_s > 0.0:
        passed = long_pass
        if terminal_reasons:
          failure_reason = terminal_reasons[0]
        elif not ever_sit_achieved:
          failure_reason = (
            "no_effective_support" if not ever_support_ok else "no_continuous_sit_1s"
          )
        elif not full_episode:
          failure_reason = "incomplete_episode"
        elif not final_sit_ok:
          failure_reason = "not_seated_at_end"
        elif long_final_frames < long_target_frames:
          failure_reason = "final_continuous_below_target"
        elif long_max_frames < long_target_frames:
          failure_reason = "target_not_reached"
        else:
          failure_reason = None
      else:
        passed = episode_passed_sit(ever_sit_achieved, terminal_reasons, final_sit_ok)
        if terminal_reasons:
          failure_reason = terminal_reasons[0]
        elif not ever_sit_achieved:
          failure_reason = (
            "no_effective_support" if not ever_support_ok else "no_continuous_sit_1s"
          )
        elif not final_sit_ok:
          failure_reason = "not_seated_at_end"
        else:
          failure_reason = None
    else:
      passed = episode_passed(ever_success, terminal_reasons, final_stand_ok)
      if terminal_reasons:
        failure_reason = terminal_reasons[0]
      elif ever_success and not final_stand_ok:
        failure_reason = "final_not_standing"
      elif ever_success:
        failure_reason = None
      elif not ever_support_ok:
        failure_reason = "no_effective_support"
      elif not bool(final_st.sit_achieved[0].item()):
        failure_reason = "no_continuous_sit_1s"
      elif not bool(final_st.left_seat[0].item()):
        failure_reason = "no_leave_seat"
      else:
        failure_reason = "no_final_stand"
    if first_failure_time is None and not passed:
      if terminal_reasons and first_failure_time is None:
        first_failure_time = round(t_end, 3)
      else:
        first_failure_time = round(t_end, 3)
      first_failure_reason = failure_reason

    sit_max_d = float(final_st.max_sit_frames[0].item()) * dt
    stand_max_d = float(final_st.max_stand_frames[0].item()) * dt
    rec = {
      "episode": ep,
      "success": passed,
      "ever_success": ever_success,
      "success_time": None if success_time is None else round(success_time, 3),
      "ever_sit_achieved": ever_sit_achieved,
      "sit_achieved_time": None if sit_achieved_time is None else round(sit_achieved_time, 3),
      "layout": layout,
      "reached_seat_contact": ever_contact,
      "seat_contact_intervals": contact_intervals,
      "seat_contact_total_time": round(sum(b - a for a, b in contact_intervals), 3),
      "ever_effective_support": ever_support_ok,
      "support_time": round(support_time, 3),
      "max_support_frac": round(max_support_frac, 4),
      "sit_stable_max_duration": round(sit_max_d, 3),
      "sit_achieved": bool(final_st.sit_achieved[0].item()),
      "sit_hold_required": float(cfg.thresholds.sit_hold_time),
      # ---- independent long-hold metrics (1 s / 15 s / 60 s) ----
      "long_sit_max_frames": long_max_frames,
      "long_sit_max_duration": round(long_max_d, 3),
      "long_sit_final_frames": long_final_frames,
      "long_sit_final_duration": round(long_final_d, 3),
      "long_sit_1s_first_time_s": None if t1 < 0 else round(t1, 3),
      "long_sit_15s_first_time_s": None if t15 < 0 else round(t15, 3),
      "long_sit_60s_first_time_s": None if t60 < 0 else round(t60, 3),
      "hold_15s_reached": bool(hold_15_reached),
      "hold_15s_pass": bool(hold_15_passed),
      "hold_60s_reached": bool(hold_60_reached),
      "hold_60s_pass": bool(hold_60_passed),
      "long_target_s": float(args.long_target_s),
      "long_target_reached": bool(
        args.long_target_s > 0.0 and long_max_frames >= long_target_frames
      ),
      "long_final_target_reached": bool(
        args.long_target_s > 0.0 and long_final_frames >= long_target_frames
      ),
      "hold_pass": bool(long_pass),
      "episode_completed_full": bool(full_episode),
      "stand_max_duration": round(stand_max_d, 3),
      "stand_hold_required": float(cfg.thresholds.stand_hold_time),
      "left_seat": bool(final_st.left_seat[0].item()),
      "left_seat_time": None if left_seat_time is None else round(left_seat_time, 3),
      "final_phase": int(final_st.phase[0].item()),
      "final_phase_name": PHASE_NAMES[int(final_st.phase[0].item())],
      "final_stand_ok": final_stand_ok,
      "final_sit_ok": final_sit_ok,
      "final_pelvis_height": round(float(final["pelvis_z"][0].item()), 4),
      "final_torso_tilt_rad": round(float(final["torso_tilt"][0].item()), 4),
      "final_root_tilt_rad": round(float(final["root_tilt"][0].item()), 4),
      "final_both_feet": bool(final["both_feet"][0].item()),
      "final_seat_contact": bool(final["seat_contact"][0].item()),
      "max_joint_vel": round(max_joint_vel, 3),
      "max_action_abs": round(max_action, 3),
      "max_penetration_m": round(max_penetration, 5),
      "soft_limit_excess_max_rad": {
        joint_names[i]: round(float(joint_excess_max[i]), 4)
        for i in range(len(joint_names))
        if joint_excess_max[i] > 0.0
      },
      "soft_limit_first_violation_s": {
        joint_names[i]: joint_first_violation[i]
        for i in range(len(joint_names))
        if joint_first_violation[i] is not None
      },
      "episode_time": round(t_end, 3),
      "steps": step + 1,
      "terminated": terminated,
      "truncated": truncated,
      "terminal_reasons": terminal_reasons,
      "failure_reason": failure_reason,
      "first_failure_time": first_failure_time,
      "first_failure_reason": first_failure_reason,
      "primary_terminal_reason": terminal_reasons[0] if terminal_reasons else None,
      # ---- 300-iter acceptance fields ----
      "first_foot_off_time_s": first_foot_off_time,
      "first_foot_off_side": first_foot_off_side,
      "first_left_foot_off_time_s": first_left_foot_off_time,
      "first_right_foot_off_time_s": first_right_foot_off_time,
      "left_foot_contact_frames": left_foot_contact_frames,
      "right_foot_contact_frames": right_foot_contact_frames,
      "both_feet_contact_frames": both_feet_contact_frames,
      "seat_contact_frames": seat_contact_frames,
      "support_ok_frames": support_ok_frames,
      "sit_ok_frames": sit_ok_frames,
      "episode_frames": step + 1,
      "hip_support_start_time_s": hip_support_start_time,
      "first_support_pelvis_local_xy": first_support_pelvis_local_xy,
      "first_support_dxy": first_support_dxy,
      "min_dxy": None if not math.isfinite(min_dxy) else round(min_dxy, 4),
      "final_dxy": round(float(final["dxy"][0].item()), 4),
      "elbow_target_limited_frames": {
        elbow_side_names[i]: int(elbow_target_limited_frames[i]) for i in range(2)
      },
      "elbow_first_target_limited_time_s": {
        elbow_side_names[i]: elbow_first_target_limited_time[i] for i in range(2)
      },
      "elbow_first_actual_exceed_time_s": {
        elbow_side_names[i]: elbow_first_actual_exceed_time[i] for i in range(2)
      },
      "elbow_actual_excess_max_rad": {
        elbow_side_names[i]: round(float(elbow_actual_excess_max[i]), 5) for i in range(2)
      },
      "elbow_raw_target_max_rad": {
        elbow_side_names[i]: round(float(elbow_raw_target_max[i]), 5) for i in range(2)
      },
      "elbow_raw_target_last_rad": {
        elbow_side_names[i]: round(float(elbow_raw_last[i]), 5) for i in range(2)
      },
      "elbow_capped_target_last_rad": {
        elbow_side_names[i]: round(float(elbow_safe_last[i]), 5) for i in range(2)
      },
      "elbow_actual_angle_last_rad": {
        elbow_side_names[i]: round(float(elbow_actual_last[i]), 5) for i in range(2)
      },
      "pre_support_peak_backward_world_deg_s": pre_peak_world,
      "post_support_peak_backward_world_deg_s": post_peak_world,
      "pre_support_peak_backward_diff_deg_s": pre_peak_diff,
      "post_support_peak_backward_diff_deg_s": post_peak_diff,
      "available_time_after_support_s": available_after_support,
      # ---- 4th-round landing/load audit fields ----
      "first_effective_support_time_s": hip_support_start_time,
      "first_enter_xy_range_time_s": first_enter_xy_range_time,
      "first_all_sit_conditions_time_s": first_all_sit_conditions_time,
      "support_ok_not_sit_ok_frames": int(support_ok_frames - sit_ok_frames),
      "mutex_fail_frames": dict(mutex_fail_frames),
      "mutex_fail_durations_s": {
        k: round(v * dt, 3) for k, v in mutex_fail_frames.items()
      },
      "min_wrist_dist_m": None if not math.isfinite(min_wrist_dist_all) else round(min_wrist_dist_all, 5),
      "frame_log": str(frame_log_path.relative_to(out_dir)),
    }
    episodes_json.append(rec)

    # ---- failure snapshot (saved for every failed episode; first failure JSON) ----
    if not passed:
      snap = {
        "episode": ep,
        "failure_reason": failure_reason,
        "first_failure_reason": first_failure_reason,
        "terminal_reasons": terminal_reasons,
        "time": round(t_end, 3),
        "first_failure_time": first_failure_time,
        "pelvis_z": rec["final_pelvis_height"],
        "torso_tilt_rad": rec["final_torso_tilt_rad"],
        "dxy": round(float(final["dxy"][0].item()), 4),
        "support_frac": round(float(final["support_frac"][0].item()), 4),
        "seat_penetration_m": rec["max_penetration_m"],
        "layout": layout,
        "joint_pos": robot.data.joint_pos[0].detach().cpu().numpy().tolist(),
        "joint_vel": robot.data.joint_vel[0].detach().cpu().numpy().tolist(),
        "stool_pos": final_st.stool_pos[0].detach().cpu().numpy().tolist(),
        "seat_top_z": float(final_st.seat_top_z[0].item()),
        "phase": int(final_st.phase[0].item()),
      }
      npz_path = out_dir / "failures" / f"ep{ep:02d}_failure.npz"
      np.savez(
        npz_path,
        qpos=env.sim.data.qpos[0].detach().cpu().numpy(),
        qvel=env.sim.data.qvel[0].detach().cpu().numpy(),
        joint_pos=robot.data.joint_pos[0].detach().cpu().numpy(),
        joint_vel=robot.data.joint_vel[0].detach().cpu().numpy(),
        pelvis_pos=robot.data.root_link_pos_w[0].detach().cpu().numpy(),
        stool_pos=final_st.stool_pos[0].detach().cpu().numpy().astype(np.float64),
      )
      rec["failure_snapshot_npz"] = str(npz_path.relative_to(out_dir))
      if not first_failure_saved:
        (out_dir / "first_failure.json").write_text(
          json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        first_failure_saved = True

    # ---- render outputs ----
    if render:
      import imageio.v2 as imageio

      if frames:
        video_path = out_dir / "videos" / f"ep{ep:02d}.mp4"
        writer = imageio.get_writer(
          str(video_path), fps=int(round(1.0 / dt)), macro_block_size=1
        )
        for fr in frames:
          writer.append_data(np.asarray(fr))
        writer.close()
        rec["video"] = str(video_path.relative_to(out_dir))
      for tag, fr in keyframes.items():
        img_path = out_dir / "frames" / f"ep{ep:02d}_{tag}.png"
        imageio.imwrite(str(img_path), np.asarray(fr))
      rec["keyframes"] = sorted(keyframes.keys())

    print(
      f"[EP {ep:02d}] pass={passed} sit_hold={ever_sit_achieved} "
      f"ever_success={ever_success} support={ever_support_ok} max_sup={rec['max_support_frac']} "
      f"sit_max={rec['sit_stable_max_duration']}s stand_max={rec['stand_max_duration']}s "
      f"left={rec['left_seat']} reason={rec['failure_reason']} t={rec['episode_time']}s "
      f"pelvis_z={rec['final_pelvis_height']} tilt={rec['final_torso_tilt_rad']}"
    )

  # ------------------------------------------------------------------ summary
  n = len(episodes_json)
  succ = [e for e in episodes_json if e["success"]]
  seated = [e for e in episodes_json if e["reached_seat_contact"]]
  supported = [e for e in episodes_json if e["ever_effective_support"]]
  sit_ok = [e for e in episodes_json if e["sit_achieved"]]
  sit_held = [e for e in episodes_json if e["ever_sit_achieved"]]
  left = [e for e in episodes_json if e["left_seat"]]
  reason_counts: dict[str, int] = {}
  all_reason_counts: dict[str, int] = {}
  for e in episodes_json:
    key = e["failure_reason"] or "success"
    reason_counts[key] = reason_counts.get(key, 0) + 1
    for tr in e.get("terminal_reasons", []):
      all_reason_counts[tr] = all_reason_counts.get(tr, 0) + 1
  sit_durations = [e["sit_stable_max_duration"] for e in episodes_json]
  elbow_exceed_episodes = sum(
    1
    for e in episodes_json
    if any(v is not None for v in e["elbow_first_actual_exceed_time_s"].values())
  )
  elbow_target_limited_episodes = sum(
    1
    for e in episodes_json
    if any(v > 0 for v in e["elbow_target_limited_frames"].values())
  )
  soft_limit_episodes = sum(
    1 for e in episodes_json if "joint_soft_limit" in e.get("terminal_reasons", [])
  )
  summary = {
    "task_id": args.task_id,
    "stage": args.stage,
    "checkpoint": args.checkpoint,
    "episodes": n,
    "seed": args.seed,
    "device": device,
    "time_convention": "t = (step + 1) * dt (end-of-step physical time)",
    "evaluation_config": evaluation_config,
    "training_checkpoint_config": training_checkpoint_config,
    "run_config": evaluation_config,  # deprecated alias: eval config only
    "config_rand": asdict(cfg.rand),
    "config_thresholds": asdict(cfg.thresholds),
    "config_reference": asdict(cfg.reference),
    "success_count": len(succ),
    "success_rate": round(len(succ) / max(n, 1), 4),
    "final_pass_seated_at_end_count": len(succ),
    "sit_hold_achieved_count": len(sit_held),
    "sit_hold_achieved_rate": round(len(sit_held) / max(n, 1), 4),
    # ---- stage 1-2 long-hold summary ----
    "long_target_s": float(args.long_target_s),
    "hold_pass_count": sum(1 for e in episodes_json if e.get("hold_pass")),
    "hold_pass_rate": round(
      sum(1 for e in episodes_json if e.get("hold_pass")) / max(n, 1), 4
    ),
    "hold_15s_reached_count": sum(1 for e in episodes_json if e.get("hold_15s_reached")),
    "hold_15s_pass_count": sum(1 for e in episodes_json if e.get("hold_15s_pass")),
    "hold_60s_reached_count": sum(1 for e in episodes_json if e.get("hold_60s_reached")),
    "hold_60s_pass_count": sum(1 for e in episodes_json if e.get("hold_60s_pass")),
    "median_long_sit_max_duration": round(
      float(np.median([e["long_sit_max_duration"] for e in episodes_json])), 4
    ) if episodes_json else 0.0,
    "max_long_sit_max_duration": max(
      (e["long_sit_max_duration"] for e in episodes_json), default=0.0
    ),
    "median_long_sit_final_duration": round(
      float(np.median([e["long_sit_final_duration"] for e in episodes_json])), 4
    ) if episodes_json else 0.0,
    "max_long_sit_final_duration": max(
      (e["long_sit_final_duration"] for e in episodes_json), default=0.0
    ),
    "full_episode_count": sum(1 for e in episodes_json if e.get("episode_completed_full")),
    "median_sit_stable_max_duration": round(float(np.median(sit_durations)), 4)
    if sit_durations else 0.0,
    "elbow_actual_exceed_episodes": elbow_exceed_episodes,
    "elbow_target_limited_episodes": elbow_target_limited_episodes,
    "joint_soft_limit_episodes": soft_limit_episodes,
    "seat_contact_episodes": len(seated),
    "effective_support_episodes": len(supported),
    "sit_achieved_episodes": len(sit_ok),
    "left_seat_episodes": len(left),
    "max_sit_stable_duration": max(
      (e["sit_stable_max_duration"] for e in episodes_json), default=0.0
    ),
    "max_stand_duration": max(
      (e["stand_max_duration"] for e in episodes_json), default=0.0
    ),
    "max_support_frac": max((e["max_support_frac"] for e in episodes_json), default=0.0),
    "max_joint_vel_overall": max(e["max_joint_vel"] for e in episodes_json),
    "max_action_overall": max(e["max_action_abs"] for e in episodes_json),
    "max_penetration_overall": max(
      e["max_penetration_m"] for e in episodes_json
    ),
    "failure_reason_counts": reason_counts,
    "terminal_reason_all_counts": all_reason_counts,
    "mutex_fail_frames_total": {
      k: sum(int(e["mutex_fail_frames"][k]) for e in episodes_json)
      for k in ("xy_only", "feet_only", "multiple", "other")
    },
    "mutex_fail_durations_total_s": {
      k: round(sum(int(e["mutex_fail_frames"][k]) for e in episodes_json) * dt, 3)
      for k in ("xy_only", "feet_only", "multiple", "other")
    },
    "support_ok_not_sit_ok_frames_total": sum(
      int(e["support_ok_not_sit_ok_frames"]) for e in episodes_json
    ),
    "first_failure": "",
    "episodes_detail": episodes_json,
  }
  ff_path = out_dir / "first_failure.json"
  if ff_path.exists():
    ff = json.loads(ff_path.read_text(encoding="utf-8"))
    summary["first_failure"] = {
      "episode": ff["episode"],
      "reason": ff["failure_reason"],
      "time": ff["time"],
      "first_failure_time": ff.get("first_failure_time"),
      "terminal_reasons": ff["terminal_reasons"],
    }

  (out_dir / "eval_results.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  print("\n=== EVAL SUMMARY ===")
  print(
    f"stage={args.stage} episodes={n} "
    f"sit_hold_achieved={len(sit_held)} ({summary['sit_hold_achieved_rate']:.1%}) "
    f"pass_seated_at_end={len(succ)} ({summary['success_rate']:.1%})"
  )
  print(
    f"seat_contact_episodes={len(seated)} effective_support_episodes={len(supported)} "
    f"sit_achieved_episodes={len(sit_ok)} left_seat_episodes={len(left)} "
    f"median_sit_max={summary['median_sit_stable_max_duration']}s "
    f"elbow_exceed_episodes={elbow_exceed_episodes} "
    f"elbow_target_limited_episodes={elbow_target_limited_episodes}"
  )
  print(f"max_sit_stable_duration={summary['max_sit_stable_duration']}s "
        f"max_stand_duration={summary['max_stand_duration']}s max_support_frac={summary['max_support_frac']}")
  print(f"max_joint_vel={summary['max_joint_vel_overall']} max_action={summary['max_action_overall']} "
        f"max_penetration={summary['max_penetration_overall']}")
  print(f"failure_reason_counts={reason_counts}")
  print(
    f"long_hold: target={args.long_target_s}s pass={summary['hold_pass_count']}/{n} "
    f"15s_pass={summary['hold_15s_pass_count']} 60s_pass={summary['hold_60s_pass_count']} "
    f"median_long_max={summary['median_long_sit_max_duration']}s "
    f"max_long_max={summary['max_long_sit_max_duration']}s "
    f"median_final_run={summary['median_long_sit_final_duration']}s "
    f"full_episodes={summary['full_episode_count']}/{n}"
  )
  print(f"result json: {out_dir / 'eval_results.json'}")
  env.close()


if __name__ == "__main__":
  main()
