#!/usr/bin/env python
"""Train Q1-SitStand-Stool-v0 with RSL-RL PPO (mjlab / MuJoCo Warp).

Usage (WSL conda env ``q1-train``, from project root):
  python scripts/train_sit_stand.py Q1-SitStand-Stool-v0 --help
  python scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \\
      --env.scene.num-envs=4 --agent.max-iterations=1 \\
      --agent.logger=tensorboard --agent.run-name=stool_smoke

Notes:
  * Every environment starts from the standing default pose; the phase timers
    reset to zero at every episode reset.
  * ``runner.learn(..., init_at_random_ep_len=False)`` is used on purpose
    (no mid-episode randomization of the episode length buffer).
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import tyro  # noqa: E402

import mjlab  # noqa: E402
import mjlab.tasks  # noqa: E402, F401
import sit_stand  # noqa: E402, F401  (registers Q1-SitStand-Stool-v0)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import (  # noqa: E402
  MjlabOnPolicyRunner,
  RslRlBaseRunnerCfg,
  RslRlVecEnvWrapper,
)
from mjlab.tasks.registry import (  # noqa: E402
  list_tasks,
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
)
from mjlab.utils.os import dump_yaml, get_checkpoint_path  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

from sit_stand.config import (  # noqa: E402
  SitStandEnvCfg,
  apply_stage_defaults,
  make_sit_stand_env_cfg,
  sync_action_scale,
  sync_obs_extras,
  sync_randomization,
  sync_reward_weights,
)
from sit_stand.registration import FIST_TASK_ID  # noqa: E402


@dataclass(frozen=True)
class TrainConfig:
  env: SitStandEnvCfg
  agent: RslRlBaseRunnerCfg
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  std_override: float = 0.0
  std_floor_enabled: bool = False
  """Clamp policy std per joint (0.35 for hip_pitch/knee/ankle_pitch, 0.20 otherwise)."""
  actor_freeze_iters: int = 0
  freeze_actor_obs_normalizer: bool = False
  """If True: permanently freeze the actor obs normalizer after resume (no online mean/std updates)."""
  load_optimizer: bool = True
  lr_force: float = 0.0
  """If >0: after load, force fixed-schedule LR to this value (E)."""
  dual_prefix: bool = False
  """If True: m399 sits live before go, trained policy acts only post-go; pre-go samples masked out of PPO."""
  dual_go_min_s: float = 2.0
  """dual_prefix: minimum go time in seconds of continuous filtered sit_ok."""
  dual_go_max_s: float = 18.0
  """dual_prefix: maximum go time in seconds of continuous filtered sit_ok."""
  dual_post_go_s: float = 10.0
  """dual_prefix: fixed episode duration in seconds after go."""
  dual_m399_ckpt: str = ""
  """dual_prefix: path of the m399 policy checkpoint (informational; loader uses the sit-stage default)."""
  dual_verbose: bool = True
  """dual_prefix: print post-go sample counts each computation."""
  """If False, resume loads actor/critic but not optimizer state."""
  """Freeze actor (including std) for the first N iterations to warm the critic."""
  """If > 0, overwrite the loaded policy Gaussian std_param with this value
  right after resume (for controlled small-noise fine-tuning experiments)."""

  @staticmethod
  def from_task(task_id: str, stage: str = "randomized") -> "TrainConfig":
    # Build the env cfg for the requested stage BEFORE tyro parses, so CLI
    # overrides (e.g. --env.reward_weights.backward_pitch_angvel) layer on top
    # of the real stage defaults instead of being wiped afterwards.
    env_cfg = make_sit_stand_env_cfg(
      stage, play=False, fist_assist=task_id == FIST_TASK_ID
    )
    agent_cfg = load_rl_cfg(task_id)
    assert isinstance(env_cfg, SitStandEnvCfg)
    return TrainConfig(env=env_cfg, agent=agent_cfg)


def _stage_from_argv(argv: list[str]) -> str:
  for i, a in enumerate(argv):
    if a.startswith("--env.stage="):
      return a.split("=", 1)[1]
    if a == "--env.stage" and i + 1 < len(argv):
      return argv[i + 1]
  return "randomized"


def _record_restore_state(log_dir: Path, resume_path: str, runner) -> None:
  """Record optimizer / observation-normalizer restoration for provenance."""
  import hashlib
  import json

  import torch

  raw = torch.load(resume_path, map_location="cpu", weights_only=False)
  sha = hashlib.sha256(Path(resume_path).read_bytes()).hexdigest()
  info: dict = {
    "resume_path": resume_path,
    "checkpoint_sha256": sha,
    "checkpoint_iter": raw.get("iter"),
    "runner_current_learning_iteration_after_load": int(
      runner.current_learning_iteration
    ),
    "checkpoint_keys": sorted(raw.keys()),
    "has_optimizer_state": raw.get("optimizer_state_dict") is not None,
    "optimizer_state_entries": (
      len(raw["optimizer_state_dict"].get("state", {}))
      if isinstance(raw.get("optimizer_state_dict"), dict)
      else 0
    ),
    "optimizer_param_groups": (
      len(raw["optimizer_state_dict"].get("param_groups", []))
      if isinstance(raw.get("optimizer_state_dict"), dict)
      else 0
    ),
  }
  for side in ("actor", "critic"):
    sd = raw.get(f"{side}_state_dict") or {}
    if isinstance(sd, dict):
      info[f"{side}_state_dict_keys"] = len(sd)
      info[f"{side}_obs_normalizer_restored"] = any(
        k.startswith("obs_normalizer.") for k in sd
      )
      if "obs_normalizer.count" in sd:
        cnt = sd["obs_normalizer.count"]
        info[f"{side}_obs_normalizer_count"] = (
          float(cnt.item()) if hasattr(cnt, "item") else float(cnt)
        )
      if "obs_normalizer._mean" in sd:
        mean = sd["obs_normalizer._mean"].float()
        info[f"{side}_obs_normalizer_mean_norm"] = round(float(mean.norm()), 5)
      if "obs_normalizer._std" in sd:
        std = sd["obs_normalizer._std"].float()
        info[f"{side}_obs_normalizer_std_minmax"] = [
          round(float(std.min()), 5),
          round(float(std.max()), 5),
        ]
  # Live state after load (the objects actually used for training).
  try:
    pol = runner.alg.policy
    norm = getattr(pol, "obs_normalizer", None)
    if norm is not None:
      info["live_actor_obs_normalizer_count"] = float(
        getattr(norm, "count", torch.tensor(-1)).item()
        if hasattr(getattr(norm, "count", None), "item")
        else -1
      )
  except Exception as exc:  # pragma: no cover - diagnostics only
    info["live_state_probe_error"] = repr(exc)
  out = log_dir / "params" / "restore_info.json"
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
  print(
    f"[INFO] Restore state: iter={info['checkpoint_iter']} "
    f"runner_iter_after_load={info['runner_current_learning_iteration_after_load']} "
    f"optimizer_entries={info['optimizer_state_entries']} "
    f"actor_obs_norm_restored={info.get('actor_obs_normalizer_restored')} "
    f"actor_obs_norm_count={info.get('actor_obs_normalizer_count')} "
    f"critic_obs_norm_count={info.get('critic_obs_normalizer_count')} "
    f"sha256={sha}"
  )


def _apply_std_override(value: float, runner, log_dir: Path) -> None:
  """Overwrite policy distribution std after checkpoint load."""
  import json
  import math

  import torch

  pol = runner.alg.get_policy()
  dist = getattr(pol, "distribution", None)
  if dist is None:
    raise RuntimeError("Policy has no distribution; cannot override std")
  with torch.no_grad():
    if hasattr(dist, "std_param") and isinstance(dist.std_param, torch.Tensor):
      before = dist.std_param.detach().clone()
      dist.std_param.fill_(float(value))
      mode = "std_param"
    elif hasattr(dist, "log_std_param"):
      before = dist.log_std_param.detach().clone()
      dist.log_std_param.fill_(float(math.log(max(value, 1e-8))))
      mode = "log_std_param"
    else:
      raise RuntimeError("Unknown policy distribution std parameter layout")
  after = dist.std_param.detach().clone() if mode == "std_param" else torch.exp(dist.log_std_param.detach())
  info = {
    "std_override": float(value),
    "mode": mode,
    "before_min": float(before.min()),
    "before_max": float(before.max()),
    "before_mean": float(before.mean()),
    "after_min": float(after.min()),
    "after_max": float(after.max()),
    "after_mean": float(after.mean()),
  }
  (log_dir / "params" / "std_override.json").write_text(
    json.dumps(info, indent=2), encoding="utf-8"
  )
  print(f"[INFO] Policy std override: {info}")


def _apply_std_floor_and_freeze(cfg: TrainConfig, env, runner, log_dir: Path) -> None:
  """Clamp per-joint std and optionally freeze the actor for critic warmup."""
  import json

  import torch

  alg = runner.alg
  actor = alg.actor
  dist = getattr(actor, "distribution", None)
  if dist is None:
    print("[WARN] no actor distribution; std floor / freeze skipped")
    return
  term = env.action_manager.get_term("joint_pos")
  names = list(getattr(term, "_target_names", None) or getattr(term, "target_names", []))
  if len(names) == 0:
    names = list(env.scene["robot"].joint_names)
  leg = torch.tensor(
    [any(k in str(nm) for k in ("hip_pitch", "knee", "ankle_pitch")) for nm in names],
    device=runner.device,
  )
  floor = torch.where(leg, 0.35, 0.20).float()
  if hasattr(dist, "std_param"):
    param = dist.std_param
    lo = floor
  elif hasattr(dist, "log_std_param"):
    param = dist.log_std_param
    lo = torch.log(floor)
  else:
    print("[WARN] unknown distribution std layout; skipped")
    return
  with torch.no_grad():
    param.clamp_(min=lo)

  freeze_n = int(cfg.actor_freeze_iters)
  freeze_norm = bool(getattr(cfg, "freeze_actor_obs_normalizer", False))
  state = {"n": 0, "frozen": False}
  orig_schedule = getattr(alg, "schedule", "adaptive")
  orig_lr = float(getattr(alg, "learning_rate", 0.0))
  orig_update_norm = getattr(actor, "update_normalization", None)

  def _freeze():
    for p in actor.parameters():
      p.requires_grad_(False)
    alg.schedule = "fixed"
    if orig_update_norm is not None:
      actor.update_normalization = lambda *a, **k: None
    state["frozen"] = True

  def _unfreeze():
    for p in actor.parameters():
      p.requires_grad_(True)
    alg.schedule = orig_schedule
    alg.learning_rate = orig_lr
    for g in alg.optimizer.param_groups:
      g["lr"] = orig_lr
    if orig_update_norm is not None:
      if freeze_norm:
        actor.update_normalization = lambda *a, **k: None
      else:
        actor.update_normalization = orig_update_norm
    state["frozen"] = False

  actor_snapshot = {k: v.detach().clone() for k, v in actor.state_dict().items()} if freeze_n > 0 else None
  if freeze_n > 0:
    _freeze()
  elif freeze_norm and orig_update_norm is not None:
    actor.update_normalization = lambda *a, **k: None

  def _norm_snapshot():
    sd = actor.state_dict()
    out = {}
    for key in ("obs_normalizer.count", "obs_normalizer._mean", "obs_normalizer._std"):
      if key in sd:
        t = sd[key].detach().float()
        if t.numel() == 1:
          out[key] = float(t.item())
        else:
          out[key] = t.clone().cpu().tolist()
    return out

  norm_snapshot = _norm_snapshot() if (freeze_norm or freeze_n > 0) else None
  orig_update = alg.update

  def update_and_clamp(*a, **k):
    out = orig_update(*a, **k)
    with torch.no_grad():
      param.clamp_(min=lo)
    state["n"] += 1
    if state["frozen"] and state["n"] >= freeze_n:
      if actor_snapshot is not None:
        md = max(float((v - actor_snapshot[k]).abs().max()) for k, v in actor.state_dict().items())
        print(f"[INFO] actor weight max change during critic warmup: {md:.3e}")
      _unfreeze()
      print(f"[INFO] actor unfrozen after {state['n']} iterations")
    return out

  alg.update = update_and_clamp
  info = {
    "std_floor_enabled": bool(cfg.std_floor_enabled),
    "actor_freeze_iters": freeze_n,
    "freeze_actor_obs_normalizer": freeze_norm,
    "joint_names": names,
    "leg_dims": leg.cpu().tolist(),
    "std_floor": floor.cpu().tolist(),
    "std_before": [float(v) for v in param.detach().flatten().cpu()],
  }
  if norm_snapshot is not None:
    info["actor_norm_before"] = norm_snapshot
  (log_dir / "params" / "std_floor.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
  print(
    f"[INFO] std floor enabled: leg={int(leg.sum())} dims @0.35, others @0.20; "
    f"actor freeze={freeze_n} iters; actor_obs_normalizer_frozen={freeze_norm}"
  )


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    seed = cfg.agent.seed + local_rank

  configure_torch_backends()
  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(
    f"[INFO] Training with: device={device} "
    f"(CUDA_VISIBLE_DEVICES={cuda_visible}), seed={seed}, "
    f"stage={cfg.env.stage}, num_envs={cfg.env.scene.num_envs}"
  )
  w = cfg.env.reward_weights
  r = cfg.env.rand
  print(
    f"[INFO] Stage config: weights(track={w.ref_tracking}, upright={w.upright}, "
    f"feet={w.feet_both}, support={w.seat_support}, sit_prog={w.sit_progress}, "
    f"rise_prep={w.rise_prep}, rise={w.rise_progress}, final={w.final_stand}, "
    f"success={w.success}, bwd_pitch_w={w.backward_pitch_angvel}, "
    f"support_require_sit_ok={cfg.env.support_reward_require_sit_ok}, "
    f"bwd_until_sit_achieved={cfg.env.backward_penalty_until_sit_achieved}) "
    f"reward_terms(backward_pitch_angvel="
    f"{cfg.env.rewards['backward_pitch_angvel'].weight}, "
    f"seat_support_require_sit_ok="
    f"{cfg.env.rewards['seat_support'].params.get('require_sit_ok')}, "
    f"bwd_until_sit_achieved_param="
    f"{cfg.env.rewards['backward_pitch_angvel'].params.get('active_until_sit_achieved')}) "
    f"rand(stool_dx={r.stool_dx}, stool_z={r.stool_z}, "
    f"robot_yaw={r.robot_yaw}, seat_friction={r.seat_friction})"
  )
  log_dir.mkdir(parents=True, exist_ok=True)
  print(f"[INFO] Log dir: {log_dir}")
  ec = cfg.env.elbow_cap
  bt = cfg.env.balance_tracking
  act_cfg = cfg.env.actions["joint_pos"]
  print(
    f"[INFO] 300-iter module config: elbow_cap(enabled={ec.enabled}, "
    f"soft_upper_margin={ec.soft_upper_margin}, k_below_u={ec.k_below_u}) "
    f"action_cfg(elbow_cap_enabled={act_cfg.elbow_cap_enabled}, "
    f"elbow_soft_upper_margin={act_cfg.elbow_soft_upper_margin}, "
    f"elbow_cap_k_below_u={act_cfg.elbow_cap_k_below_u}) "
    f"balance_tracking(enabled={bt.enabled}, g_clip_denom={bt.g_clip_denom}, "
    f"speed_sigma={bt.speed_sigma}, tilt_sigma={bt.tilt_sigma}, "
    f"w_speed={bt.w_speed}, w_feet={bt.w_feet}, w_tilt={bt.w_tilt}, "
    f"max_suppress={bt.max_suppress}) "
    f"ankle_cap(enabled={cfg.env.ankle_cap.enabled}, "
    f"soft_margin={cfg.env.ankle_cap.soft_margin}, k={cfg.env.ankle_cap.k_inside}) "
    f"load_dense(weight={cfg.env.reward_weights.load_dense}, "
    f"load_scale={cfg.env.load_shaping.load_scale}, "
    f"place_threshold={cfg.env.load_shaping.place_threshold}, "
    f"place_width={cfg.env.load_shaping.place_width}) "
    f"ref_tracking_params(balance_aware="
    f"{cfg.env.rewards['ref_tracking'].params.get('balance_aware')}, "
    f"max_suppress={cfg.env.rewards['ref_tracking'].params.get('max_suppress')}, "
    f"landing_gating={cfg.env.rewards['ref_tracking'].params.get('landing_gating')}) "
    f"landing_gating(enabled={cfg.env.landing_gating.enabled}, "
    f"down_start={cfg.env.landing_gating.down_start}, "
    f"place_threshold={cfg.env.landing_gating.place_threshold}, "
    f"place_width={cfg.env.landing_gating.place_width}, "
    f"load_threshold={cfg.env.landing_gating.load_threshold}, "
    f"max_suppress={cfg.env.landing_gating.max_suppress})"
  )

  env = ManagerBasedRlEnv(cfg=cfg.env, device=device, render_mode=None)
  env_wrapped = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  if bool(getattr(cfg, "dual_prefix", False)):
    from sit_stand.dual_prefix import DualPrefixEnv, load_m399_policy as _load_m399
    _p399 = _load_m399(device)
    env_wrapped = DualPrefixEnv(
      env_wrapped, _p399, device,
      go_min_s=float(cfg.dual_go_min_s), go_max_s=float(cfg.dual_go_max_s),
      post_go_s=float(cfg.dual_post_go_s),
    )
    print(f"[INFO] dual_prefix active: m399 live prefix, go U({cfg.dual_go_min_s},{cfg.dual_go_max_s})s of continuous filtered sit, post-go {cfg.dual_post_go_s}s")

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env_wrapped, asdict(cfg.agent), str(log_dir), device)

  log_root_path = log_dir.parent
  if cfg.agent.resume:
    resume_path = get_checkpoint_path(
      log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
    )
    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    _load_cfg = {
      "actor": True, "critic": True,
      "optimizer": bool(getattr(cfg, "load_optimizer", True)), "iteration": True,
    }
    runner.load(str(resume_path), load_cfg=_load_cfg)
    if not bool(getattr(cfg, "load_optimizer", True)):
      _lr = float(getattr(cfg.agent.algorithm, "learning_rate", 3e-4))
      for _g in runner.alg.optimizer.param_groups:
        _g["lr"] = _lr
      print(f"[INFO] optimizer state skipped; lr reset to {_lr}")
    if float(getattr(cfg, "lr_force", 0.0)) > 0.0:
      _lr = float(cfg.lr_force)
      try:
        runner.alg.schedule = "fixed"
      except Exception:
        pass
      runner.alg.learning_rate = _lr
      for _g in runner.alg.optimizer.param_groups:
        _g["lr"] = _lr
      print(f"[INFO] lr_force: schedule={getattr(runner.alg, 'schedule', '?')} lr={_lr} param_groups={[g['lr'] for g in runner.alg.optimizer.param_groups]}")
    _record_restore_state(log_dir, str(resume_path), runner)
    if float(getattr(cfg, "std_override", 0.0)) > 0.0:
      _apply_std_override(float(cfg.std_override), runner, log_dir)
    if (
      bool(getattr(cfg, "std_floor_enabled", False))
      or int(getattr(cfg, "actor_freeze_iters", 0)) > 0
      or bool(getattr(cfg, "freeze_actor_obs_normalizer", False))
    ):
      _apply_std_floor_and_freeze(cfg, env, runner, log_dir)

  dump_yaml(log_dir / "params" / "env.yaml", asdict(cfg.env))
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(cfg.agent))

  # ---- save checkpoints by COMPLETED iterations (not absolute it%interval) ----
  # RSL-RL numbers resumed iterations by the checkpoint's absolute `iter`
  # (e.g. 148 -> 447); native save_interval=50 would hit 150, 200, ... instead
  # of 50/100/... new iterations. Save extra files at it - start_it + 1 ==
  # 50, 100, ..., max_iterations; the native final save is kept as well.
  start_it = int(runner.current_learning_iteration)
  save_every = int(cfg.agent.save_interval)
  max_iters = int(cfg.agent.max_iterations)
  completed_targets = {
    start_it + k - 1: k
    for k in range(save_every, max_iters + 1, save_every)
  }
  print(
    f"[INFO] Resume start_it={start_it}, max_iterations={max_iters}; "
    f"completed-iteration checkpoint targets="
    f"{sorted(completed_targets.items())} (format absolute_it:completed)"
  )
  if completed_targets:
    orig_log = runner.logger.log
    saved_completed: set[int] = set()

    def _log_and_save_completed(*a, **kw):
      res = orig_log(*a, **kw)
      it = kw.get("it", a[0] if a else None)
      if it is not None and int(it) in completed_targets:
        completed = completed_targets[int(it)]
        if completed not in saved_completed:
          path = str(log_dir / f"model_{int(it)}.pt")
          runner.save(path)
          saved_completed.add(completed)
          print(
            f"[INFO] Saved completed-iteration checkpoint: "
            f"completed={completed}, it={int(it)}, path={path}"
          )
      return res

    runner.logger.log = _log_and_save_completed

  if bool(getattr(cfg, "dual_prefix", False)):
    from sit_stand.dual_prefix import patch_masked_ppo
    patch_masked_ppo(runner.alg, verbose=bool(getattr(cfg, "dual_verbose", True)))
    print("[INFO] dual_prefix: masked PPO (post-go only samples in loss)")

  # init_at_random_ep_len=False: phase timers start from zero for every env.
  runner.learn(
    num_learning_iterations=cfg.agent.max_iterations,
    init_at_random_ep_len=False,
  )
  env.close()


def launch_training(task_id: str, args: TrainConfig) -> None:
  log_root_path = ROOT / "logs" / "rsl_rl" / args.agent.experiment_name
  log_root_path.mkdir(parents=True, exist_ok=True)
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
  os.environ["MUJOCO_GL"] = "egl"

  run_train(task_id, args, log_dir)


def main() -> None:
  import mjlab.tasks  # noqa: F401
  import sit_stand  # noqa: F401, F811

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  stage_arg = _stage_from_argv(remaining_args)
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task, stage=stage_arg),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  # Stage defaults were already built into the cfg; push reward_weights
  # (including any CLI overrides) into the reward terms.
  if args.env.stage != stage_arg:
    apply_stage_defaults(args.env, args.env.stage)
  sync_reward_weights(args.env)
  # Initial-state perturbation overrides must survive the stage rebuild and be
  # pushed into the reset event params (evaluation never sets them).
  sync_randomization(args.env)
  sync_action_scale(args.env)
  sync_obs_extras(args.env)
  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
