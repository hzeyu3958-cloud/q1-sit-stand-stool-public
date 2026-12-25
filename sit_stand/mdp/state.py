"""Shared physical metrics, continuous-time phase machine and reset logic for
Q1-SitStand-Stool-v0.

Phase machine (per environment, frame counters reset at every episode reset):

  0 STAND_INIT   upright standing at the initial pose
  1 SQUAT        descending toward the stool (no seat contact yet)
  2 SIT          seat contact established; accumulates *continuous* sit frames
  3 RISE         left the seat after a continuous 1.0 s stable sit
  4 STAND_FINAL  upright standing again; accumulates continuous stand frames;
                 ``success`` becomes True once 0.8 s continuous stand is reached

Key properties (see D:\\Desktop\\DDC\\Q1_坐站任务_重训前复核与修正清单.md):
  * "sit stable" requires *effective weight bearing* on the seat (upward
    support force / robot weight >= support_frac_min), both feet grounded,
    torso tilt and landing position within limits, no forbidden contact and
    penetration below the limit. A raw contact flag is not enough.
  * Timers are continuous: any frame that fails the condition resets the
    counter to zero (not only loss of contact). ``sit_achieved`` is sticky so
    a normal unload/leave-seat is allowed after the 1.0 s hold.
  * The machine is updated exactly once per control step, on the same frame
    that termination / reward managers see (lazy call guarded by
    ``common_step_counter``), instead of as a mjlab "step" event that runs
    after reset/termination/reward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse

from sit_stand.reference import (
  ik_down_path_interp,
  ik_rise_path_interp,
  seated_joint_targets,
  smoothstep,
)

# Global evaluation toggle: causal 5-frame majority filter on support_frac.
# Set False before env creation to reproduce the pre-filter (original) gate.
SUPPORT_FILTER_ENABLED = True

PHASE_STAND_INIT = 0
PHASE_SQUAT = 1
PHASE_SIT = 2
PHASE_RISE = 3
PHASE_STAND_FINAL = 4
PHASE_NAMES = ("stand_init", "squat", "sit", "rise", "stand_final")
NUM_PHASES = 5

STOOL_GEOM_NAMES = ("seat_geom", "leg1_geom", "leg2_geom", "leg3_geom", "leg4_geom")

GRAVITY = 9.81


@dataclass
class SitStandState:
  phase: torch.Tensor            # [B] long
  phase_time: torch.Tensor       # [B] seconds in current phase
  phase_frames: torch.Tensor     # [B] long frames in current phase
  sit_frames: torch.Tensor       # [B] long continuous sit-ok frames
  stand_frames: torch.Tensor     # [B] long continuous stand-ok frames
  max_sit_frames: torch.Tensor   # [B] long longest continuous sit this episode
  max_stand_frames: torch.Tensor
  sit_achieved: torch.Tensor     # [B] bool, continuous sit hold reached (sticky)
  success: torch.Tensor          # [B] bool, full task reached (sticky)
  just_succeeded: torch.Tensor   # [B] bool, True only on the step success first fires
  time_frames: torch.Tensor      # [B] long frames since episode reset
  rise_frames: torch.Tensor      # [B] long frames since sit_achieved (rise path)
  seat_contact_time: torch.Tensor
  ever_seat_contact: torch.Tensor
  ever_support_ok: torch.Tensor  # [B] bool, first effective support reached (sticky)
  left_seat: torch.Tensor
  stool_pos: torch.Tensor        # [B,3] world
  seat_top_z: torch.Tensor       # [B]
  stand_local: torch.Tensor      # [B,3] standing pelvis in stool frame
  seat_local: torch.Tensor       # [B,3] seated pelvis target in stool frame
  home_joint_pos: torch.Tensor   # [B,nj]
  seated_joint_pos: torch.Tensor  # [B,nj]
  ref_joint_pos: torch.Tensor    # [B,nj] current reference joint targets
  ref_pelvis_local: torch.Tensor  # [B,3] current reference pelvis (stool frame)
  down_progress: torch.Tensor    # [B] 0..1 smoothstep progress of squat path
  rise_progress: torch.Tensor    # [B] 0..1 smoothstep progress of rise path
  last_update_step: torch.Tensor  # [B] long control-step id of last phase update
  # ---- independent long-hold counters (1 s / 15 s / 60 s milestones) ----
  # Same update rule as sit_frames (PHASE_SIT and sit_ok, once per control
  # step, per-env reset) but tracked separately so the original 1 s milestone
  # and observations keep their exact semantics.
  long_sit_frames: torch.Tensor     # [B] long current continuous sit-ok frames
  long_sit_max_frames: torch.Tensor  # [B] long longest continuous run
  long_sit_1s_time: torch.Tensor    # [B] float seconds of first 1 s run, -1 if never
  long_sit_15s_time: torch.Tensor   # [B] float seconds of first 15 s run, -1 if never
  long_sit_60s_time: torch.Tensor   # [B] float seconds of first 60 s run, -1 if never
  # ---- slow torso-pitch EMA (obs feature ``pitch_ema_trend``; obs_extras) --
  pitch_ema: torch.Tensor           # [B] float EMA of torso_pitch_signed (rad)
  # ---- rise_a (2026-12-22) ----------------------------------------------
  ref_pitch: torch.Tensor           # [B] reference pelvis/torso pitch (forward +)
  rise_phi_max: torch.Tensor        # [B] highest rise height fraction reached
  rise_seat_frames: torch.Tensor    # [B] long consecutive frames on seat in RISE
  unload_frames: torch.Tensor       # [B] long consecutive frames unloading while seated
  stand_anchor_xy: torch.Tensor     # [B,2] pelvis world xy at STAND_FINAL entry (hold anchor)
  # ---- rise13 wait-gate (2026-12-23) ------------------------------------
  go: torch.Tensor                  # [B] bool release signal (ref clock starts at go)
  go_frames: torch.Tensor           # [B] long release time in control frames
  sf_hist: torch.Tensor             # [B,5] bool, causal last-5 (support_frac>=min) buffer
  snap_seated_joint_pos: torch.Tensor  # [B,nJ] env's own seated pose (wait ref anchor)
  snap_seat_local: torch.Tensor        # [B,3] env's own seated pelvis local


def _cfg_parts(env):
  """Thresholds and reference config from env.cfg (lazy import avoids cycles)."""
  cfg = getattr(env, "cfg", None)
  th = getattr(cfg, "thresholds", None)
  ref = getattr(cfg, "reference", None)
  if th is None or ref is None:
    from sit_stand.config import ReferenceCfg, ThresholdsCfg
    th = th or ThresholdsCfg()
    ref = ref or ReferenceCfg()
  return th, ref


def get_state(env) -> SitStandState:
  st = getattr(env, "sit_stand_state", None)
  if st is not None and st.phase.shape[0] == env.num_envs:
    return st
  b = env.num_envs
  dev = env.device
  robot = env.scene["robot"]

  def z():
    return torch.zeros(b, dtype=torch.float32, device=dev)

  def l():
    return torch.zeros(b, dtype=torch.long, device=dev)

  def zb():
    return torch.zeros(b, dtype=torch.bool, device=dev)

  home = robot.data.default_joint_pos.clone()
  seated_init = seated_joint_targets(robot)
  st = SitStandState(
    phase=l(),
    phase_time=z(),
    phase_frames=l(),
    sit_frames=l(),
    stand_frames=l(),
    max_sit_frames=l(),
    max_stand_frames=l(),
    sit_achieved=zb(),
    success=zb(),
    just_succeeded=zb(),
    time_frames=l(),
    rise_frames=l(),
    seat_contact_time=z(),
    ever_seat_contact=zb(),
    ever_support_ok=zb(),
    left_seat=zb(),
    stool_pos=torch.zeros(b, 3, dtype=torch.float32, device=dev),
    seat_top_z=z(),
    stand_local=torch.zeros(b, 3, dtype=torch.float32, device=dev),
    seat_local=torch.zeros(b, 3, dtype=torch.float32, device=dev),
    home_joint_pos=home,
    seated_joint_pos=seated_init,
    ref_joint_pos=home.clone(),
    ref_pelvis_local=torch.zeros(b, 3, dtype=torch.float32, device=dev),
    down_progress=z(),
    rise_progress=z(),
    last_update_step=torch.full((b,), -1, dtype=torch.long, device=dev),
    long_sit_frames=l(),
    long_sit_max_frames=l(),
    long_sit_1s_time=torch.full((b,), -1.0, dtype=torch.float32, device=dev),
    long_sit_15s_time=torch.full((b,), -1.0, dtype=torch.float32, device=dev),
    long_sit_60s_time=torch.full((b,), -1.0, dtype=torch.float32, device=dev),
    pitch_ema=z(),
    ref_pitch=z(),
    rise_phi_max=z(),
    rise_seat_frames=l(),
    unload_frames=l(),
    stand_anchor_xy=torch.zeros(b, 2, dtype=torch.float32, device=dev),
    go=torch.ones(b, dtype=torch.bool, device=dev),
    go_frames=torch.zeros(b, dtype=torch.long, device=dev),
    sf_hist=torch.zeros(b, 5, dtype=torch.bool, device=dev),
    snap_seated_joint_pos=seated_init.clone(),
    snap_seat_local=torch.zeros(b, 3, dtype=torch.float32, device=dev),
  )
  env.sit_stand_state = st
  return st


def reset_state(
  env,
  env_ids,
  stool_pos: torch.Tensor,
  seat_top_z: torch.Tensor,
  stand_pelvis_world: torch.Tensor,
  init_seated: bool = False,
  preset_sit_hold: bool = True,
  stand_snapshot_ids=None,
  stand_snapshot_pelvis=None,
  stand_snapshot_stool_pos=None,
) -> None:
  """Reset all per-env state. ``stand_pelvis_world`` is the initial pelvis [x,y,z]."""
  st = get_state(env)
  th, ref = _cfg_parts(env)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  dev = env.device
  robot = env.scene["robot"]

  st.phase[env_ids] = PHASE_STAND_INIT
  st.phase_time[env_ids] = 0.0
  st.phase_frames[env_ids] = 0
  st.sit_frames[env_ids] = 0
  st.stand_frames[env_ids] = 0
  st.max_sit_frames[env_ids] = 0
  st.max_stand_frames[env_ids] = 0
  st.sit_achieved[env_ids] = False
  st.success[env_ids] = False
  st.just_succeeded[env_ids] = False
  st.time_frames[env_ids] = 0
  st.rise_frames[env_ids] = 0
  st.long_sit_frames[env_ids] = 0
  st.sf_hist[env_ids] = False
  st.long_sit_max_frames[env_ids] = 0
  st.long_sit_1s_time[env_ids] = -1.0
  st.long_sit_15s_time[env_ids] = -1.0
  st.long_sit_60s_time[env_ids] = -1.0
  st.seat_contact_time[env_ids] = 0.0
  st.pitch_ema[env_ids] = 0.0
  st.ref_pitch[env_ids] = 0.0
  st.rise_phi_max[env_ids] = 0.0
  st.rise_seat_frames[env_ids] = 0
  st.unload_frames[env_ids] = 0
  st.stand_anchor_xy[env_ids] = 0.0
  st.go_frames[env_ids] = 0
  st.go[env_ids] = True
  st.ever_seat_contact[env_ids] = False
  st.ever_support_ok[env_ids] = False
  st.left_seat[env_ids] = False
  st.stool_pos[env_ids] = stool_pos
  st.seat_top_z[env_ids] = seat_top_z

  # Stool frame (stool yaw is fixed at 0 in this task).
  local = stand_pelvis_world.clone()
  local[:, 0] = stand_pelvis_world[:, 0] - stool_pos[:, 0]
  local[:, 1] = stand_pelvis_world[:, 1] - stool_pos[:, 1]
  st.stand_local[env_ids] = local
  seat_local = torch.zeros((len(env_ids), 3), device=dev)
  seat_local[:, 0] = ref.seated_local_x
  seat_local[:, 1] = 0.0
  seat_local[:, 2] = ref.seated_pelvis_z
  st.seat_local[env_ids] = seat_local
  # rise13: default wait-ref anchor = the analytic seated pose (analytic
  # spawns sit exactly there). Snapshot spawns overwrite it below.
  st.snap_seated_joint_pos[env_ids] = st.seated_joint_pos[env_ids]
  st.snap_seat_local[env_ids] = seat_local

  home = robot.data.default_joint_pos[env_ids].clone()
  seated = seated_joint_targets(robot, ref)[env_ids]
  st.home_joint_pos[env_ids] = home
  st.seated_joint_pos[env_ids] = seated
  st.ref_joint_pos[env_ids] = home
  st.ref_pelvis_local[env_ids] = local
  st.down_progress[env_ids] = 0.0
  st.rise_progress[env_ids] = 0.0
  st.last_update_step[env_ids] = int(getattr(env, "common_step_counter", 0))

  if init_seated:
    # Stage A (rise_a): start from the planted-feet seated pose, already
    # held long enough that the rise is allowed from the first control step.
    hold_frames = int(round(float(th.sit_hold_time) / 0.02))
    st.phase[env_ids] = PHASE_SIT
    st.phase_time[env_ids] = 0.0
    st.phase_frames[env_ids] = 0
    if preset_sit_hold:
      st.sit_frames[env_ids] = hold_frames
      st.sit_achieved[env_ids] = True
    # else: seated spawn but the sit hold accrues for real (acceptance mode:
    # the rise stays gated until the robot has actually held the seat).
    st.ref_joint_pos[env_ids] = seated
    # rise13: seated-spawn envs wait for a per-env release time before the
    # rise reference may start. The ref clock stays frozen at the seated
    # frame until go (phase gate); the sit counters keep their preset
    # (saturated) values so the obs stay exactly in-distribution.
    _wg_cfg = getattr(env, "cfg", None)
    if bool(getattr(_wg_cfg, "wait_go_enabled", False)):
      _fixed = float(getattr(_wg_cfg, "wait_go_fixed_s", 0.0) or 0.0)
      _dt = float(env.step_dt)
      if _fixed > 0.0:
        gf = torch.full((len(env_ids),), int(round(_fixed / _dt)), dtype=torch.long, device=dev)
      else:
        _lo = max(1, int(round(float(_wg_cfg.wait_go_min_s) / _dt)))
        _hi = max(_lo, int(round(float(_wg_cfg.wait_go_max_s) / _dt)))
        gf = torch.randint(_lo, _hi + 1, (len(env_ids),), dtype=torch.long, device=dev)
      _pre = float(getattr(_wg_cfg, "wait_go_pre_rise_frac", 0.0) or 0.0)
      if _pre > 0.0:
        _pm = torch.rand(len(env_ids), device=dev) < _pre
        gf = torch.where(_pm, torch.zeros_like(gf), gf)
      st.go_frames[env_ids] = gf
      st.go[env_ids] = st.time_frames[env_ids] >= gf
    st.ref_pelvis_local[env_ids] = seat_local
    st.down_progress[env_ids] = 1.0
    st.rise_frames[env_ids] = 0
    st.rise_progress[env_ids] = 0.0

  if stand_snapshot_ids is not None and len(stand_snapshot_ids) > 0:
    # Mixed-slot (2026-12-22): these envs start directly from a stand-entry
    # snapshot; jump the machine to STAND_FINAL with everything consistent.
    ids = stand_snapshot_ids
    st.phase[ids] = PHASE_STAND_FINAL
    st.phase_time[ids] = 0.0
    st.phase_frames[ids] = 0
    st.sit_achieved[ids] = True
    st.success[ids] = False
    st.just_succeeded[ids] = False
    st.down_progress[ids] = 1.0
    st.rise_progress[ids] = 1.0
    # Preset the rise clock to COMPLETED so s_rise=1 and the time-driven
    # reference sits at the final stand pose (rise_time_s for rise_a).
    try:
      _rise_t = float(ref.rise_time_s)
    except Exception:
      _rise_t = 1.5
    st.rise_frames[ids] = int(round(_rise_t / 0.02))
    st.stand_frames[ids] = 0
    st.long_sit_frames[ids] = 0
    st.sf_hist[ids] = False
    st.unload_frames[ids] = 0
    st.pitch_ema[ids] = 0.0
    st.ref_pitch[ids] = 0.0
    st.seat_contact_time[ids] = 0.0
    if stand_snapshot_pelvis is not None and stand_snapshot_stool_pos is not None:
      _loc = stand_snapshot_pelvis.clone()
      _loc[:, 0] = stand_snapshot_pelvis[:, 0] - stand_snapshot_stool_pos[:, 0]
      _loc[:, 1] = stand_snapshot_pelvis[:, 1] - stand_snapshot_stool_pos[:, 1]
      st.stand_local[ids] = _loc
      st.ref_pelvis_local[ids] = _loc
      st.stand_anchor_xy[ids, 0] = stand_snapshot_pelvis[:, 0]
      st.stand_anchor_xy[ids, 1] = stand_snapshot_pelvis[:, 1]
    st.stool_pos[ids] = (
      stand_snapshot_stool_pos if stand_snapshot_stool_pos is not None else st.stool_pos[ids]
    )

  # Invalidate the per-step metrics cache: the environments were just reset,
  # so metrics computed earlier in this control step are stale.
  env._ss_metrics_epoch = int(getattr(env, "_ss_metrics_epoch", 0)) + 1
  env._ss_metrics_cache = None


def _get_index(env, key: str, fn):
  cache = getattr(env, "_ss_index_cache", None)
  if cache is None:
    cache = {}
    env._ss_index_cache = cache
  if key not in cache:
    cache[key] = fn()
  return cache[key]


def _foot_index(env, side: str) -> int:
  robot = env.scene["robot"]
  return _get_index(
    env, f"{side}_foot_body_idx", lambda: robot.body_names.index(f"{side}_ankle_roll_link")
  )


def _torso_index(env) -> int:
  robot = env.scene["robot"]
  return _get_index(env, "torso_idx", lambda: robot.body_names.index("torso_link"))


def _wrist_index(env, side: str) -> int:
  robot = env.scene["robot"]
  return _get_index(
    env,
    f"{side}_wrist_body_idx",
    lambda s=side: robot.body_names.index(f"{s}_wrist_yaw_link"),
  )


def _joint_index(env, name: str) -> int:
  robot = env.scene["robot"]
  return _get_index(env, f"joint_idx:{name}", lambda n=name: list(robot.joint_names).index(n))


def _shin_body_index(env, side: str) -> int:
  robot = env.scene["robot"]
  return _get_index(
    env, f"{side}_knee_body_idx", lambda s=side: robot.body_names.index(f"{s}_knee_link")
  )


def _sensor_found(env, name: str) -> torch.Tensor:
  sensor = env.scene[name]
  found = sensor.data.found
  if found is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  f = found > 0
  if f.dim() == 1:
    return f
  return f.any(dim=-1).reshape(env.num_envs)


def _sensor_upward_force(env, name: str) -> torch.Tensor:
  """Upward (world +z) force applied on the robot by the secondary entity."""
  sensor = env.scene[name]
  f = sensor.data.force
  if f is None:
    return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
  if f.dim() == 2:
    f = f.unsqueeze(1)
  return torch.clamp(-f[..., 2].sum(dim=1), min=0.0)


def _sensor_penetration(env, name: str) -> torch.Tensor:
  sensor = env.scene[name]
  dist = sensor.data.dist
  if dist is None:
    return torch.zeros(env.num_envs, device=env.device)
  # MuJoCo contact.dist is negative when penetrating.
  return torch.clamp(-dist, min=0.0).amax(dim=-1)


def _any_sensor_found(env, names) -> torch.Tensor:
  out = None
  for name in names:
    f = _sensor_found(env, name)
    out = f if out is None else (out | f)
  assert out is not None
  return out


def robot_weight(env) -> torch.Tensor:
  """Total robot weight (N) per env, cached (includes placeholder mods)."""
  w = getattr(env, "_ss_robot_weight", None)
  if w is None or w.shape[0] != env.num_envs:
    robot = env.scene["robot"]
    body_ids = robot.indexing.body_ids
    masses = env.sim.model.body_mass[:, body_ids].sum(dim=-1)
    w = masses * GRAVITY
    env._ss_robot_weight = w
  return w


def _raw_metrics(env) -> dict[str, torch.Tensor]:
  """Compute cheap per-env metrics (no phase update)."""
  st = get_state(env)
  th, _ = _cfg_parts(env)
  robot = env.scene["robot"]
  d = robot.data
  dev = env.device
  b = env.num_envs

  pelvis = d.root_link_pos_w  # [B,3]
  root_quat = d.root_link_quat_w  # [B,4]
  torso_quat = d.body_link_quat_w[:, _torso_index(env)]  # [B,4]

  g_w = torch.tensor([0.0, 0.0, -1.0], dtype=pelvis.dtype, device=dev).expand(b, 3)
  g_torso = quat_apply_inverse(torso_quat, g_w)
  g_root = quat_apply_inverse(root_quat, g_w)
  torso_tilt = torch.acos(torch.clamp(-g_torso[:, 2], -1.0, 1.0))
  # Signed fore-aft torso pitch (forward lean positive). ``torso_tilt`` is an
  # unsigned angle, so it cannot tell "leaning back" from "leaning forward";
  # the 2026-12-20 audit showed the failures go through pitch ~0.15 -> 0 and
  # then topple backwards, so the signed value is what the guard needs.
  _tw, _tx, _ty, _tz = torso_quat.unbind(dim=-1)
  torso_pitch_signed = torch.atan2(
    2.0 * (_tx * _tz + _tw * _ty), 1.0 - 2.0 * (_tx * _tx + _ty * _ty)
  )
  torso_angvel_w_y = d.body_link_ang_vel_w[:, _torso_index(env), 1]
  root_tilt = torch.acos(torch.clamp(-g_root[:, 2], -1.0, 1.0))

  seat_contact = _sensor_found(env, "seat_contact")
  seat_penetration = _sensor_penetration(env, "seat_contact")

  # World-frame upward support force exerted by the seat on the allowed
  # bearing bodies (pelvis + hip links). mjlab's "netforce" reports the force
  # applied by the primary (robot) on the secondary (stool) in world frame,
  # i.e. downward when sitting -> upward support = -F_z, summed over primaries.
  sup_sensor = env.scene["seat_support"]
  f = sup_sensor.data.force
  if f is None:
    support_force = torch.zeros(b, device=dev)
  else:
    if f.dim() == 2:
      f = f.unsqueeze(1)
    support_force = torch.clamp(-f[..., 2].sum(dim=1), min=0.0)
  support_frac = support_force / torch.clamp(robot_weight(env), min=1.0)

  left_foot = _sensor_found(env, "left_foot_contact")
  right_foot = _sensor_found(env, "right_foot_contact")
  both_feet = left_foot & right_foot
  # Foot normal force (N, upward) and raw contact-point counts for the
  # post-sit unloading audit / dense foot-unload reward.
  #
  # Force MUST come from the ``*_foot_support`` (reduce="netforce") sensors:
  # the ``*_foot_contact`` sensors use reduce="none", num_slots=1 and only
  # report ONE arbitrary contact point (measured 0-3 N while the real per-foot
  # load was 84 N), which silently corrupted every force-based reward.
  # Contact booleans / counts still come from ``*_foot_contact`` (found).
  left_foot_force = _sensor_upward_force(env, "left_foot_support")
  right_foot_force = _sensor_upward_force(env, "right_foot_support")

  def _contact_count(sensor_name: str) -> torch.Tensor:
    data = env.scene[sensor_name].data.found
    if data is None:
      return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    hit = data > 0
    if hit.dim() == 1:
      return hit.long()
    return hit.reshape(env.num_envs, -1).sum(dim=-1).long()

  left_foot_contacts = _contact_count("left_foot_contact")
  right_foot_contacts = _contact_count("right_foot_contact")

  # How far each foot has walked away from where it was planted at reset.
  # 2026-12-20 audit: during the hold the left foot stays put while the right
  # foot creeps ~42 mm inward and the pelvis yaws ~5 deg about the left foot,
  # which is what drives dxy into the 0.10 limit.
  left_foot_drift = torch.zeros(b, device=dev)
  right_foot_drift = torch.zeros(b, device=dev)
  left_foot_speed = torch.zeros(b, device=dev)
  right_foot_speed = torch.zeros(b, device=dev)
  foot_home = getattr(env, "_ss_foot_home_xy", None)
  if foot_home is not None:
    try:
      lp = d.body_link_pos_w[:, _foot_index(env, "left"), :2]
      rp = d.body_link_pos_w[:, _foot_index(env, "right"), :2]
      left_foot_drift = torch.linalg.norm(lp - foot_home[:, 0], dim=-1)
      right_foot_drift = torch.linalg.norm(rp - foot_home[:, 1], dim=-1)
      lv = d.body_link_lin_vel_w[:, _foot_index(env, "left"), :2]
      rv = d.body_link_lin_vel_w[:, _foot_index(env, "right"), :2]
      left_foot_speed = torch.linalg.norm(lv, dim=-1)
      right_foot_speed = torch.linalg.norm(rv, dim=-1)
    except Exception:
      pass

  # Pelvis yaw relative to the reset facing: the 2026-12-20 audit showed the
  # hold pivoting about one foot (+5.1 deg in 10 s) while the position
  # penalty could not see it.
  _qw, _qx, _qy, _qz = root_quat.unbind(dim=-1)
  pelvis_yaw = torch.atan2(
    2.0 * (_qw * _qz + _qx * _qy), 1.0 - 2.0 * (_qy * _qy + _qz * _qz)
  )
  yaw_home = getattr(env, "_ss_yaw_home", None)
  if yaw_home is not None:
    _dy = pelvis_yaw - yaw_home
    pelvis_yaw_drift = torch.abs(torch.atan2(torch.sin(_dy), torch.cos(_dy)))
  else:
    pelvis_yaw_drift = torch.abs(pelvis_yaw)

  forbidden_torso = _any_sensor_found(
    env, [f"forbidden_torso_contact__{g}" for g in STOOL_GEOM_NAMES]
  )
  forbidden_leg = _any_sensor_found(
    env, [f"forbidden_leg_contact__{g}" for g in STOOL_GEOM_NAMES]
  )

  # ---- switchable double-fist support trial (default off) ----------------
  fist_assist = bool(
    getattr(getattr(env, "cfg", None), "fist_assist_enabled", False)
  )
  zb0 = torch.zeros(b, dtype=torch.bool, device=dev)
  zf0 = torch.zeros(b, dtype=torch.float32, device=dev)
  left_fist = zb0
  right_fist = zb0
  left_fist_force = zf0
  right_fist_force = zf0
  fist_phase_ok = zb0
  wrist_bad = zb0
  if fist_assist:
    try:
      left_fist = _sensor_found(env, "left_fist_support")
      right_fist = _sensor_found(env, "right_fist_support")
      left_fist_force = _sensor_upward_force(env, "left_fist_support")
      right_fist_force = _sensor_upward_force(env, "right_fist_support")
      fist_phase_ok = (
        (st.phase == PHASE_SQUAT)
        | (st.phase == PHASE_SIT)
        | (st.phase == PHASE_RISE)
      )
      thr = float(getattr(th, "fist_support_min_n", 0.25))
      # Allowed only in expected support phases AND with real upward support
      # force; a side/edge touch without upward force or out-of-phase touch
      # remains forbidden.
      wrist_bad = (
        left_fist & ~(fist_phase_ok & (left_fist_force >= thr))
      ) | (
        right_fist & ~(fist_phase_ok & (right_fist_force >= thr))
      )
      # Wrist contact with stool legs is always forbidden.
      for g in STOOL_GEOM_NAMES:
        if g == "seat_geom":
          continue
        try:
          wrist_bad = wrist_bad | _sensor_found(
            env, f"forbidden_wrist_contact__{g}"
          )
        except Exception:
          pass
    except Exception:
      pass
  forbidden_torso = forbidden_torso | wrist_bad

  seat_xy = st.stool_pos[:, :2]
  dxy = torch.sqrt(torch.sum((pelvis[:, :2] - seat_xy) ** 2, dim=-1) + 1e-12)
  seat_top = torch.stack([st.stool_pos[:, 0], st.stool_pos[:, 1], st.seat_top_z], dim=-1)
  seat_rel_b = quat_apply_inverse(root_quat, seat_top - pelvis)

  # Effective weight bearing: upward support force >= fraction of robot weight,
  # raw contact present, no forbidden contact and penetration within limit.
  # Causal 5-frame majority filter on the support_frac threshold
  # (记录 2026-12-25): same as offline support_ok_filtered():
  # sum over current frame + previous 4 frames of (support_frac>=min) > 2.
  # Buffer is maintained in _step_phase_machine (once per control step) and
  # cleared per env in reset_state.
  if SUPPORT_FILTER_ENABLED:
    _sf_filt = st.sf_hist.sum(dim=-1) >= 3
  else:
    _sf_filt = support_frac >= th.support_frac_min
  support_ok = (
    seat_contact
    & _sf_filt
    & ~forbidden_torso
    & ~forbidden_leg
    & (seat_penetration <= th.max_seat_penetration)
  )
  sit_ok = (
    support_ok
    & both_feet
    & (torso_tilt < th.sit_tilt_max)
    & (dxy < th.sit_xy_max)
  )
  stand_ok = (
    ~seat_contact
    & both_feet
    & (torso_tilt < th.stand_tilt_max)
    & (pelvis[:, 2] >= th.stand_height - th.stand_height_tol)
    & ~forbidden_torso
    & ~forbidden_leg
  )
  _sfmin = float(getattr(th, "stand_foot_load_min", 0.0))
  if _sfmin > 0.0:
    _rw = robot_weight(env)
    stand_ok = stand_ok & (left_foot_force >= _sfmin * _rw) & (right_foot_force >= _sfmin * _rw)

  # Reference error in the stool frame (stool yaw = 0).
  pelvis_local = torch.stack(
    [pelvis[:, 0] - st.stool_pos[:, 0], pelvis[:, 1] - st.stool_pos[:, 1], pelvis[:, 2]],
    dim=-1,
  )
  ref_err = pelvis_local - st.ref_pelvis_local

  # Paw/wrist clearance to the seat slab (box SDF from the wrist_yaw_link
  # origin, min over both sides; 0 inside the slab). Stool yaw is fixed 0 in
  # this task (same assumption as the stool frame above). Consumed by the
  # dense wrist_seat_clearance reward (default weight 0 = off).
  stool_cfg = getattr(getattr(env, "cfg", None), "stool", None)
  _hx = 0.5 * float(getattr(stool_cfg, "seat_depth", 0.30))
  _hy = 0.5 * float(getattr(stool_cfg, "seat_width", 0.42))
  _hz = 0.5 * float(getattr(stool_cfg, "seat_thickness", 0.04))
  wrist_clearance = torch.full((b,), 10.0, device=dev)
  try:
    _cx = st.stool_pos[:, 0]
    _cy = st.stool_pos[:, 1]
    _cz = st.seat_top_z - _hz
    for _side in ("left", "right"):
      _p = d.body_link_pos_w[:, _wrist_index(env, _side), :]
      _q = torch.stack(
        [
          torch.abs(_p[:, 0] - _cx) - _hx,
          torch.abs(_p[:, 1] - _cy) - _hy,
          torch.abs(_p[:, 2] - _cz) - _hz,
        ],
        dim=-1,
      )
      _dist = torch.linalg.norm(torch.clamp(_q, min=0.0), dim=-1)
      wrist_clearance = torch.minimum(wrist_clearance, _dist)
  except Exception:
    pass

  # Shin/knee clearance to the stool boxes (knee_link + ankle_roll_link origins
  # minus the shin capsule radius, min over both legs). Consumed by the dense
  # leg_seat_clearance reward (default weight 0 = off).
  leg_clearance = torch.full((b,), 10.0, device=dev)
  try:
    _leg_cfg = getattr(getattr(env, "cfg", None), "leg_clearance", None)
    _shin_r = float(getattr(_leg_cfg, "shin_radius", 0.038))
    _sx0 = st.stool_pos[:, 0]
    _sy0 = st.stool_pos[:, 1]
    _leg_inset = float(getattr(stool_cfg, "leg_inset", 0.02))
    _leg_size = float(getattr(stool_cfg, "leg_size", 0.04))
    _leg_h = float(getattr(stool_cfg, "seat_height", 0.24)) - float(getattr(stool_cfg, "seat_thickness", 0.04))
    _lx = _hx - _leg_inset - 0.5 * _leg_size
    _ly = _hy - _leg_inset - 0.5 * _leg_size
    _boxes = [(_cx, _cy, _cz, _hx, _hy, _hz)]
    for _sx in (-1.0, 1.0):
      for _sy in (-1.0, 1.0):
        _boxes.append(
          (_sx0 + _sx * _lx, _sy0 + _sy * _ly, 0.5 * _leg_h, 0.5 * _leg_size, 0.5 * _leg_size, 0.5 * _leg_h)
        )
    for _side in ("left", "right"):
      for _bidx in (_shin_body_index(env, _side), _foot_index(env, _side)):
        _p = d.body_link_pos_w[:, _bidx, :]
        for _bx, _by, _bz, _bhx, _bhy, _bhz in _boxes:
          _q = torch.stack(
            [
              torch.abs(_p[:, 0] - _bx) - _bhx,
              torch.abs(_p[:, 1] - _by) - _bhy,
              torch.abs(_p[:, 2] - _bz) - _bhz,
            ],
            dim=-1,
          )
          _dist = torch.linalg.norm(torch.clamp(_q, min=0.0), dim=-1) - _shin_r
          leg_clearance = torch.minimum(leg_clearance, _dist)
  except Exception:
    pass

  return {
    "pelvis_pos": pelvis,
    "pelvis_z": pelvis[:, 2],
    "pelvis_local": pelvis_local,
    "dxy": dxy,
    "seat_rel_b": seat_rel_b,
    "seat_top_z": st.seat_top_z,
    "torso_tilt": torso_tilt,
    "torso_pitch_signed": torso_pitch_signed,
    "torso_angvel_w_y": torso_angvel_w_y,
    "root_tilt": root_tilt,
    "seat_contact": seat_contact,
    "seat_penetration": seat_penetration,
    "seat_support_force": support_force,
    "support_frac": support_frac,
    "support_ok": support_ok,
    "sit_ok": sit_ok,
    "stand_ok": stand_ok,
    "ref_err": ref_err,
    "left_foot": left_foot,
    "right_foot": right_foot,
    "both_feet": both_feet,
    "left_foot_force": left_foot_force,
    "right_foot_force": right_foot_force,
    "left_foot_contacts": left_foot_contacts,
    "right_foot_contacts": right_foot_contacts,
    "left_foot_drift": left_foot_drift,
    "right_foot_drift": right_foot_drift,
    "left_foot_speed": left_foot_speed,
    "right_foot_speed": right_foot_speed,
    "pelvis_yaw": pelvis_yaw,
    "pelvis_yaw_drift": pelvis_yaw_drift,
    "forbidden_torso_contact": forbidden_torso,
    "forbidden_leg_contact": forbidden_leg,
    "fist_assist_enabled": fist_assist,
    "left_fist_contact": left_fist,
    "right_fist_contact": right_fist,
    "left_fist_support_force": left_fist_force,
    "right_fist_support_force": right_fist_force,
    "fist_support_force": left_fist_force + right_fist_force,
    "fist_phase_ok": fist_phase_ok,
    "wrist_seat_clearance": wrist_clearance,
    "leg_seat_clearance": leg_clearance,
  }


def ensure_phase_updated(env) -> None:
  """Advance the phase machine exactly once per control step, for all envs.

  Called lazily from :func:`compute_metrics` (which the termination / reward /
  observation managers all use), so every consumer in a control step sees the
  same updated state. Environments reset in the current step are skipped
  because ``reset_state`` stamps them with the current step counter.
  """
  st = get_state(env)
  step_id = int(getattr(env, "common_step_counter", 0))
  pending = st.last_update_step != step_id
  if not bool(pending.any()):
    return
  ids = pending.nonzero(as_tuple=False).squeeze(-1)
  _step_phase_machine(env, ids)
  st.last_update_step[ids] = step_id


def update_phase_state(env, env_ids=None, **kwargs) -> None:
  """Compatibility wrapper (used by the mjlab step event as a no-op fallback)."""
  ensure_phase_updated(env)


def _step_phase_machine(env, ids: torch.Tensor) -> None:
  st = get_state(env)
  th, ref = _cfg_parts(env)
  m = _raw_metrics(env)
  dt = float(env.step_dt)
  b = env.num_envs
  dev = env.device
  act = torch.zeros(b, dtype=torch.bool, device=dev)
  act[ids] = True

  # Causal 5-frame majority filter on the support_frac threshold (once per
  # control step): shift each env's buffer with this step's raw value and
  # rebuild support_ok/sit_ok in m so the whole phase machine & metrics use
  # the filtered definition.
  _sf_ok = m["support_frac"] >= float(th.support_frac_min)
  _hist_new = torch.cat([st.sf_hist[:, 1:], _sf_ok.unsqueeze(-1)], dim=-1)
  st.sf_hist = torch.where(act.unsqueeze(-1), _hist_new, st.sf_hist)
  if SUPPORT_FILTER_ENABLED:
    _sf_filt = st.sf_hist.sum(dim=-1) >= 3
  else:
    _sf_filt = _sf_ok
  m["support_ok"] = (
    m["seat_contact"] & _sf_filt
    & ~m["forbidden_torso_contact"] & ~m["forbidden_leg_contact"]
    & (m["seat_penetration"] <= float(th.max_seat_penetration))
  )
  m["sit_ok"] = (
    m["support_ok"] & m["both_feet"]
    & (m["torso_tilt"] < float(th.sit_tilt_max))
    & (m["dxy"] < float(th.sit_xy_max))
  )

  hold_sit = max(1, int(round(th.sit_hold_time / dt)))
  hold_stand = max(1, int(round(th.stand_hold_time / dt)))

  seat = m["seat_contact"]
  feet = m["both_feet"]
  tilt = m["torso_tilt"]
  z = m["pelvis_z"]
  sit_ok = m["sit_ok"]
  stand_ok = m["stand_ok"]

  # ---- clocks -----------------------------------------------------------
  st.time_frames[act] += 1
  # rise13: latch the release signal (ref clock starts at go)
  st.go = st.go | (act & (st.time_frames >= st.go_frames))
  st.phase_frames[act] += 1
  st.phase_time[act] += dt
  st.seat_contact_time[act] += dt * seat[act].float()
  st.ever_seat_contact = st.ever_seat_contact | (act & seat)
  st.ever_support_ok = st.ever_support_ok | (act & m["support_ok"])
  st.just_succeeded = st.just_succeeded & ~act

  # ---- slow torso-pitch EMA (obs feature pitch_ema_trend) ------------------
  # Updated exactly once per control step, before any observation computes
  # trend = pitch - EMA. Time constant from cfg.pitch_ema_tau_s (4 s default).
  _tau = float(getattr(getattr(env, "cfg", None), "pitch_ema_tau_s", 4.0))
  _pitch = m.get("torso_pitch_signed")
  if _tau > 0.0 and _pitch is not None:
    _alpha = 1.0 - math.exp(-dt / _tau)
    st.pitch_ema = torch.where(
      act,
      st.pitch_ema + _alpha * (_pitch - st.pitch_ema),
      st.pitch_ema,
    )

  zeros_f = torch.zeros(b, dtype=torch.float32, device=dev)
  zeros_l = torch.zeros(b, dtype=torch.long, device=dev)
  phase = st.phase

  def _enter(mask, new_phase):
    nonlocal phase
    phase = torch.where(mask, torch.full_like(phase, new_phase), phase)
    st.phase_time = torch.where(mask, zeros_f, st.phase_time)
    st.phase_frames = torch.where(mask, zeros_l, st.phase_frames)

  # 0 -> 1 : start descending
  _enter(act & (phase == PHASE_STAND_INIT) & (z < th.stand_height - th.stand_descend_tol), PHASE_SQUAT)

  # 1 -> 2 : seat contact established (raw contact; sit frames only count sit_ok)
  m12 = act & (phase == PHASE_SQUAT) & seat
  _enter(m12, PHASE_SIT)
  st.sit_frames = torch.where(m12, zeros_l, st.sit_frames)

  # 2 SIT : continuous sit frames; any failing frame resets the counter to zero
  in_sit = phase == PHASE_SIT
  st.sit_frames = torch.where(
    act,
    torch.where(in_sit & sit_ok, st.sit_frames + 1, zeros_l),
    st.sit_frames,
  )
  st.max_sit_frames = torch.where(
    act, torch.maximum(st.max_sit_frames, st.sit_frames), st.max_sit_frames
  )
  newly_sit = act & in_sit & (st.sit_frames >= hold_sit) & ~st.sit_achieved
  st.sit_achieved = st.sit_achieved | newly_sit

  _rise_locked_phase = bool(getattr(getattr(env, "cfg", None), "rise_locked", False))
  if _rise_locked_phase:
    # Stage A: unload detected by seat support force (raw contact flickers on reset)
    _unl = in_sit & st.sit_achieved & (m["support_frac"] < 0.05) & (m["pelvis_z"] > 0.27)
    st.unload_frames = torch.where(
      act, torch.where(_unl, st.unload_frames + 1, zeros_l), st.unload_frames
    )
    lost = act & in_sit & ((~seat & ~st.sit_achieved) | (st.unload_frames >= 5))
  else:
    lost = act & in_sit & ~seat
  _gate_s = float(getattr(getattr(env, "cfg", None), "sit_hold_gate_s", 0.0) or 0.0)
  if bool(getattr(getattr(env, "cfg", None), "wait_go_enabled", False)):
    # rise13: release only when this env's go signal has fired.
    ready = lost & st.sit_achieved & st.go
  elif _gate_s > 0.0:
    # Acceptance mode: the rise stays gated until the robot has really held
    # the seat for _gate_s seconds (independent long_sit counter). The obs
    # remain exactly as in training (sit_frames preset saturated).
    ready = lost & st.sit_achieved & (
      st.time_frames >= int(round(_gate_s / 0.02))
    )
  else:
    ready = lost & st.sit_achieved
  not_ready = lost & ~st.sit_achieved
  _enter(ready, PHASE_RISE)
  _enter(not_ready, PHASE_SQUAT)
  st.sit_frames = torch.where(not_ready, zeros_l, st.sit_frames)
  st.left_seat = st.left_seat | ready

  # 3 RISE : regain contact -> back to SIT (must re-hold 1 s);
  #          stood up stably -> STAND_FINAL
  in_rise = phase == PHASE_RISE
  if _rise_locked_phase:
    # Stage A: reseat = support force on seat > 15% body weight for 3 frames
    st.rise_seat_frames = torch.where(
      act,
      torch.where(
        in_rise & (m["support_frac"] > 0.15) & (m["pelvis_z"] < 0.29),
        st.rise_seat_frames + 1,
        zeros_l,
      ),
      st.rise_seat_frames,
    )
    regain = torch.zeros_like(seat)
  else:
    st.rise_seat_frames = torch.where(
      act,
      torch.where(in_rise & seat, st.rise_seat_frames + 1, zeros_l),
      st.rise_seat_frames,
    )
    regain = act & in_rise & seat
  _enter(regain, PHASE_SIT)
  st.sit_frames = torch.where(regain, zeros_l, st.sit_frames)
  st.sit_achieved = torch.where(regain, torch.zeros_like(st.sit_achieved), st.sit_achieved)

  up_ok = (
    act
    & in_rise
    & ~seat
    & feet
    & (tilt < th.stand_tilt_max)
    & (z >= th.stand_height - th.stand_height_tol)
    & ~m["forbidden_torso_contact"]
    & ~m["forbidden_leg_contact"]
  )
  _enter(up_ok, PHASE_STAND_FINAL)
  st.stand_frames = torch.where(up_ok, zeros_l, st.stand_frames)
  # Anchor the hold: pelvis xy at the STAND_FINAL entry frame drives the
  # stand_hold position term (backward drift toward the stool decays it).
  if bool(up_ok.any()):
    _scene = getattr(env, 'scene', None)
    if _scene is not None:
      _pxy = _scene['robot'].data.root_link_pos_w[:, :2]
      st.stand_anchor_xy = torch.where(
        up_ok.unsqueeze(-1), _pxy.to(st.stand_anchor_xy.dtype), st.stand_anchor_xy
      )

  # 4 STAND_FINAL : continuous stand frames -> success (first time only)
  in_final = phase == PHASE_STAND_FINAL
  st.stand_frames = torch.where(
    act,
    torch.where(in_final & stand_ok, st.stand_frames + 1, zeros_l),
    st.stand_frames,
  )
  st.max_stand_frames = torch.where(
    act, torch.maximum(st.max_stand_frames, st.stand_frames), st.max_stand_frames
  )
  newly_ok = act & in_final & ~st.success & (st.stand_frames >= hold_stand)
  st.success = st.success | newly_ok
  st.just_succeeded = st.just_succeeded | newly_ok

  sit_again = act & in_final & seat
  _enter(sit_again, PHASE_SIT)
  st.sit_frames = torch.where(sit_again, zeros_l, st.sit_frames)
  st.stand_frames = torch.where(sit_again, zeros_l, st.stand_frames)
  st.sit_achieved = torch.where(sit_again, torch.zeros_like(st.sit_achieved), st.sit_achieved)

  dropped = act & in_final & ~stand_ok & ~seat & (z < th.stand_height - th.stand_height_tol)
  _enter(dropped, PHASE_SQUAT)
  st.stand_frames = torch.where(dropped, zeros_l, st.stand_frames)

  st.phase = phase

  # ---- independent long-hold counters (1 s / 15 s / 60 s milestones) ----
  # Updated exactly once per control step on the end-of-step phase/sit_ok.
  long_ok = act & (phase == PHASE_SIT) & sit_ok
  st.long_sit_frames = torch.where(
    act,
    torch.where(long_ok, st.long_sit_frames + 1, zeros_l),
    st.long_sit_frames,
  )
  st.long_sit_max_frames = torch.where(
    act,
    torch.maximum(st.long_sit_max_frames, st.long_sit_frames),
    st.long_sit_max_frames,
  )
  t_end = st.time_frames.float() * dt
  for target_s, field in (
    (1.0, st.long_sit_1s_time),
    (15.0, st.long_sit_15s_time),
    (60.0, st.long_sit_60s_time),
  ):
    target_frames = int(math.ceil(target_s / dt - 1e-9))
    hit = act & (field < 0) & (st.long_sit_frames >= target_frames)
    field.copy_(torch.where(hit, t_end, field))

  # ---- time-driven reference pose --------------------------------------
  stage = getattr(getattr(env, "cfg", None), "stage", "randomized")
  allow_rise = stage != "sit"
  # rise13 (2026-12-23): the rise reference clock must start at go, not at
  # reset. Smoke test caught the ref playing the rise animation during the
  # wait (phase still SIT) — ref_tracking then dragged the robot off the
  # seat ~1 s in. Frozen at the seated frame until the release fires.
  inc_rise = act & st.sit_achieved & ~st.success & allow_rise
  if bool(getattr(getattr(env, "cfg", None), "wait_go_enabled", False)):
    inc_rise = inc_rise & st.go
  st.rise_frames = torch.where(inc_rise, st.rise_frames + 1, st.rise_frames)

  u_down = torch.clamp(st.time_frames.float() * dt / max(ref.down_time_s, 1e-6), 0.0, 1.0)
  s_down = smoothstep(u_down)
  if not allow_rise:
    s_down = torch.where(st.sit_achieved, torch.ones_like(s_down), s_down)
    use_rise = torch.zeros_like(st.sit_achieved)
  else:
    use_rise = st.sit_achieved
  u_rise = torch.clamp(st.rise_frames.float() * dt / max(ref.rise_time_s, 1e-6), 0.0, 1.0)
  s_rise = smoothstep(u_rise)

  down_j = st.home_joint_pos + s_down.unsqueeze(-1) * (st.seated_joint_pos - st.home_joint_pos)
  ref_down = st.stand_local + s_down.unsqueeze(-1) * (st.seat_local - st.stand_local)
  if bool(getattr(ref, "ik_down_path", False)):
    # Planted-feet IK descent: feet stay flat/planted, the CoM stays over the
    # feet during the squat, and the pelvis slides back onto the seat only at
    # the end (table end = seated pose). Only the 6 leg pitch joints + pelvis
    # x/z come from the table; all other joints keep the smoothstep blend.
    _px, _pz, _hip, _knee, _ank = ik_down_path_interp(u_down, device=st.ref_joint_pos.device)
    down_j = down_j.clone()
    for _side in ("left", "right"):
      down_j[:, _joint_index(env, f"{_side}_hip_pitch_joint")] = _hip
      down_j[:, _joint_index(env, f"{_side}_knee_joint")] = _knee
      down_j[:, _joint_index(env, f"{_side}_ankle_pitch_joint")] = _ank
    _dl = st.stand_local.clone()
    _dl[:, 0] = st.stand_local[:, 0] + (_px - 0.22)
    _dl[:, 2] = st.stand_local[:, 2] + (_pz - 0.42)
    ref_down = _dl
    if not allow_rise:
      down_j = torch.where(st.sit_achieved.unsqueeze(-1), st.seated_joint_pos, down_j)
      ref_down = torch.where(st.sit_achieved.unsqueeze(-1), st.seat_local, ref_down)
  rise_j = st.seated_joint_pos + s_rise.unsqueeze(-1) * (st.home_joint_pos - st.seated_joint_pos)
  ref_up = st.seat_local + s_rise.unsqueeze(-1) * (st.stand_local - st.seat_local)
  rise_pitch = torch.zeros_like(u_rise)
  if bool(getattr(ref, "ik_rise_path", False)):
    # 3-phase planted-feet rise reference: lean forward while seated ->
    # lift off -> extend knees; feet flat on the floor, CoM crosses the
    # heels before lift-off (2026-12-22).
    _rpx, _rpz, _rhip, _rknee, _rank, _rarm, _rpitch = ik_rise_path_interp(
      u_rise, device=st.ref_joint_pos.device
    )
    rise_j = rise_j.clone()
    for _side in ("left", "right"):
      rise_j[:, _joint_index(env, f"{_side}_hip_pitch_joint")] = _rhip
      rise_j[:, _joint_index(env, f"{_side}_knee_joint")] = _rknee
      rise_j[:, _joint_index(env, f"{_side}_ankle_pitch_joint")] = _rank
      rise_j[:, _joint_index(env, f"{_side}_shoulder_pitch_joint")] = _rarm
    _ul = st.stand_local.clone()
    _ul[:, 0] = st.stand_local[:, 0] + (_rpx - 0.22)
    _ul[:, 1] = st.stand_local[:, 1]
    _ul[:, 2] = st.stand_local[:, 2] + (_rpz - 0.42)
    ref_up = _ul
    rise_pitch = _rpitch
  elif bool(getattr(ref, "ik_down_path", False)):
    # Sit-to-stand along the reversed IK table: the same planted-feet pose
    # sequence as the descent, traversed backwards (seat -> squat forward ->
    # stand). The plain smoothstep blend pushes the feet up to 3.9 cm into the
    # floor and slides them 3 cm at mid-rise, which blocked rise attempts.
    _rpx, _rpz, _rhip, _rknee, _rank = ik_down_path_interp(
      1.0 - u_rise, device=st.ref_joint_pos.device
    )
    rise_j = rise_j.clone()
    for _side in ("left", "right"):
      rise_j[:, _joint_index(env, f"{_side}_hip_pitch_joint")] = _rhip
      rise_j[:, _joint_index(env, f"{_side}_knee_joint")] = _rknee
      rise_j[:, _joint_index(env, f"{_side}_ankle_pitch_joint")] = _rank
    _ul = st.stand_local.clone()
    _ul[:, 0] = st.stand_local[:, 0] + (_rpx - 0.22)
    _ul[:, 2] = st.stand_local[:, 2] + (_rpz - 0.42)
    ref_up = _ul
  if bool(getattr(getattr(env, "cfg", None), "wait_go_enabled", False)):
    # rise13: while waiting (phase SIT, pre-go) hold the reference at the
    # env's own seated pose. The analytic table seat is ~13 cm lower —
    # tracking it crushed the robot into the stool. At go the ref returns
    # to the standard table-driven rise path (already ridden from 0.37).
    _waiting = (phase == PHASE_SIT) & (~st.go)
    if bool(_waiting.any()):
      rise_j = torch.where(_waiting.unsqueeze(-1), st.snap_seated_joint_pos, rise_j)
      ref_up = torch.where(_waiting.unsqueeze(-1), st.snap_seat_local, ref_up)
  ref_j = torch.where(use_rise.unsqueeze(-1), rise_j, down_j)
  st.ref_joint_pos = torch.where(act.unsqueeze(-1), ref_j, st.ref_joint_pos)
  # STAND_FINAL static reference bias (2026-12-22): gravity-compensation
  # offset baked into the reference table (residual-equivalent, deployment-
  # legal). Blended in over stand_final_bias_blend_s from phase entry.
  _bias_vec = _stand_bias_vec(env, st.ref_joint_pos.shape[-1], st.ref_joint_pos.device)
  if bool((_bias_vec != 0.0).any()):
    _in_final_b = phase == PHASE_STAND_FINAL
    if bool(_in_final_b.any()):
      _blend_s = max(float(getattr(env.cfg, "stand_final_bias_blend_s", 0.25)), 1e-3)
      _blend = (st.phase_time / _blend_s).clamp(0.0, 1.0).unsqueeze(-1)
      st.ref_joint_pos = torch.where(
        _in_final_b.unsqueeze(-1),
        st.ref_joint_pos + _blend * _bias_vec.unsqueeze(0),
        st.ref_joint_pos,
      )
  ref_local = torch.where(use_rise.unsqueeze(-1), ref_up, ref_down)
  st.ref_pelvis_local = torch.where(act.unsqueeze(-1), ref_local, st.ref_pelvis_local)
  ref_pitch_now = torch.where(use_rise, rise_pitch, torch.zeros_like(rise_pitch))
  st.ref_pitch = torch.where(act, ref_pitch_now, st.ref_pitch)
  st.down_progress = torch.where(act, s_down, st.down_progress)
  st.rise_progress = torch.where(act, s_rise, st.rise_progress)


def episode_passed(
  ever_success: bool, failure_terms: list[str] | tuple[str, ...], final_stand_ok: bool
) -> bool:
  """Evaluation outcome with failure priority (full sit-stand task).

  An episode passes only if success was reached, no failure termination ever
  fired (before or after success) and the final state is still a stable stand.
  """
  return bool(ever_success) and len(failure_terms) == 0 and bool(final_stand_ok)


def episode_passed_sit(
  ever_sit_achieved: bool,
  failure_terms: list[str] | tuple[str, ...],
  final_sit_ok: bool,
) -> bool:
  """Evaluation outcome for the sit-only task (stage ``sit``).

  Passes if continuous sit hold (1 s) was reached, no failure termination ever
  fired and the robot is still stably seated (effective weight bearing, feet
  grounded, tilt/position within limits) at the end of the episode.
  """
  return (
    bool(ever_sit_achieved)
    and len(failure_terms) == 0
    and bool(final_sit_ok)
  )


def episode_passed_long(
  target_s: float,
  max_continuous_frames: int,
  final_continuous_frames: int,
  failure_terms: list[str] | tuple[str, ...],
  final_sit_ok: bool,
  dt: float,
) -> bool:
  """Stage 1/2 long-hold acceptance (continuous sit for ``target_s``).

  Pass requires: full episode ran, no failure termination ever fired, the
  final frame still satisfies sit_ok, and the final uninterrupted run reaches
  ceil(target_s / dt) frames.  Earlier achievements do not count if the run
  later broke; only the continuous run active at the end is used.
  """
  target_frames = int(math.ceil(float(target_s) / float(dt) - 1e-9))
  return (
    len(failure_terms) == 0
    and bool(final_sit_ok)
    and int(max_continuous_frames) >= target_frames
    and int(final_continuous_frames) >= target_frames
  )


def compute_metrics(env) -> dict[str, torch.Tensor]:
  """Metrics with the phase machine advanced for the current control step.

  The result is cached per control step: every reward / observation /
  termination term calls this function (~40 times per step) and recomputing
  all sensor reads each time was the dominant cost of both training and
  evaluation. The cache is keyed by ``common_step_counter`` and a reset epoch
  (bumped in :func:`reset_state`), so it can never serve values from before a
  reset. Consumers must treat the returned dict as read-only.
  """
  ensure_phase_updated(env)
  step_id = int(getattr(env, "common_step_counter", 0))
  epoch = int(getattr(env, "_ss_metrics_epoch", 0))
  cache = getattr(env, "_ss_metrics_cache", None)
  if cache is not None and cache[0] == step_id and cache[1] == epoch:
    return cache[2]
  m = _raw_metrics(env)
  env._ss_metrics_cache = (step_id, epoch, m)
  return m


# ---------------------------------------------------------------------------
# Reset event: place robot & stool, reject layouts with initial collisions.
# ---------------------------------------------------------------------------


def _sample(r, n, dev):
  lo, hi = float(r[0]), float(r[1])
  if hi <= lo:
    return torch.full((n,), lo, device=dev)
  return torch.rand(n, device=dev) * (hi - lo) + lo


def _write_pose(
  env,
  env_ids,
  origins,
  robot,
  stool,
  dx,
  dy,
  dz,
  yaw,
  rx,
  ry,
  stand_height,
  stool_x,
  stool_y,
  stool_yaw,
  sel: torch.Tensor | None = None,
):
  """Write robot & stool poses for ``sel`` (subset of env_ids)."""
  dev = env.device
  if sel is None:
    sel = torch.ones(len(env_ids), dtype=torch.bool, device=dev)
  ids = env_ids[sel]
  n = len(ids)
  o = origins[sel]

  root_state = torch.zeros((n, 13), device=dev)
  root_state[:, 0] = o[:, 0] + rx[sel]
  root_state[:, 1] = o[:, 1] + ry[sel]
  root_state[:, 2] = stand_height
  root_state[:, 3] = torch.cos(yaw[sel] / 2.0)
  root_state[:, 6] = torch.sin(yaw[sel] / 2.0)
  robot.write_root_state_to_sim(root_state, env_ids=ids)

  q = robot.data.default_joint_pos[ids].clone()
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)

  stool_pos = torch.zeros((n, 3), device=dev)
  stool_pos[:, 0] = o[:, 0] + stool_x + dx[sel]
  stool_pos[:, 1] = o[:, 1] + stool_y + dy[sel]
  stool_pos[:, 2] = dz[sel]
  yaw_t = torch.full((n,), float(stool_yaw), device=dev)
  mocap = torch.zeros((n, 7), device=dev)
  mocap[:, 0:3] = stool_pos
  mocap[:, 3] = torch.cos(yaw_t / 2.0)
  mocap[:, 6] = torch.sin(yaw_t / 2.0)
  stool.write_mocap_pose_to_sim(mocap, env_ids=ids)


def _refresh_contacts(env) -> None:
  """Push written state to sim, run forward & invalidate sensor caches."""
  env.scene.write_data_to_sim()
  env.sim.forward()
  sensors = getattr(env.scene, "_sensors", None)
  if sensors is None:
    sensors = getattr(env.scene, "sensors", {})
  for s in sensors.values():
    try:
      s.update(0.0)
    except Exception:
      pass


def _layout_invalid(env) -> torch.Tensor:
  """True for envs with any robot-stool contact or feet not both grounded."""
  any_contact = _any_sensor_found(
    env, [f"robot_stool_contact__{g}" for g in STOOL_GEOM_NAMES]
  )
  feet = _sensor_found(env, "left_foot_contact") & _sensor_found(env, "right_foot_contact")
  return any_contact | ~feet


def get_reset_stats(env) -> dict[str, int]:
  return dict(getattr(env, "_ss_reset_stats", {}))


def reset_reset_stats(env) -> None:
  env._ss_reset_stats = {
    "envs_total": 0,
    "raw_rejected": 0,
    "envs_resampled": 0,
    "total_resamples": 0,
    "max_tries_exceeded": 0,
    "final_invalid": 0,
  }


def _get_seated_snapshots(env, path: str):
  """Lazily load the seated state snapshot npz (Stage A reset)."""
  if not path:
    return None
  import os

  import numpy as np

  if not os.path.isabs(path):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), path)
  cache = getattr(env, "_ss_snap_cache", None)
  if cache is None:
    cache = {}
    env._ss_snap_cache = cache
  if path in cache:
    return cache[path]
  if not os.path.exists(path):
    print(f"[WARN] snapshot file not found: {path}; falling back to analytic pose")
    cache[path] = None
    return None
  d = np.load(path)
  snap = {k: torch.from_numpy(np.asarray(d[k], dtype=np.float32)) for k in d.files}
  print(f"[INFO] loaded snapshots: {path} n={snap['root_rel'].shape[0]}")
  cache[path] = snap
  return snap


def _write_seated_snapshot_pose(
  env, env_ids, origins, robot, stool, dx, dy, dz, yaw, rx, ry,
  stool_x, stool_y, stool_yaw, snap, q_noise, qd_noise, z_bump=0.0,
  vel_noise=0.05,
):
  """Stage A reset: write a real seated snapshot (model_399) with perturbations."""
  dev = env.device
  n = len(env_ids)
  names = list(robot.joint_names)
  qstd = torch.full((len(names),), float(q_noise), device=dev)
  _arm_floor = max(float(q_noise), 0.05) if float(q_noise) > 0.0 else 0.0
  qstd = torch.where(
    torch.tensor([("shoulder" in nm or "elbow" in nm) for nm in names], device=dev),
    torch.full((len(names),), _arm_floor, device=dev),
    qstd,
  )

  root = torch.zeros((n, 13), device=dev)
  base_root = snap["root_rel"]
  root[:, 0] = origins[:, 0] + base_root[:, 0] + rx
  root[:, 1] = origins[:, 1] + base_root[:, 1] + ry
  root[:, 2] = base_root[:, 2] + float(z_bump)

  # yaw perturbation applied on top of the snapshot orientation (world z)
  q0 = snap["quat"]
  hw = torch.cos(yaw / 2.0)
  hz = torch.sin(yaw / 2.0)
  w, x, y, z = q0.unbind(-1)
  nw = hw * w - hz * z
  nx = hw * x - hz * y
  ny = hw * y + hz * x
  nz = hw * z + hz * w
  root[:, 3] = nw
  root[:, 4] = nx
  root[:, 5] = ny
  root[:, 6] = nz
  root[:, 7:10] = snap["linvel"] + (torch.rand((n, 3), device=dev) * 2.0 - 1.0) * float(vel_noise)
  root[:, 10:13] = snap["angvel"] + (torch.rand((n, 3), device=dev) * 2.0 - 1.0) * (2.0 * float(vel_noise))
  robot.write_root_state_to_sim(root, env_ids=env_ids)

  qn = (torch.rand((n, len(names)), device=dev) * 2.0 - 1.0) * qstd.unsqueeze(0)
  q = snap["qpos"] + qn
  qd = snap["qvel"] + (torch.rand((n, len(names)), device=dev) * 2.0 - 1.0) * float(qd_noise)
  robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)

  stool_pos = torch.zeros((n, 3), device=dev)
  stool_pos[:, 0] = origins[:, 0] + float(stool_x) + dx
  stool_pos[:, 1] = origins[:, 1] + float(stool_y) + dy
  stool_pos[:, 2] = dz
  mocap = torch.zeros((n, 7), device=dev)
  mocap[:, 0:3] = stool_pos
  yaw_t = float(stool_yaw)
  mocap[:, 3] = math.cos(yaw_t / 2.0)
  mocap[:, 6] = math.sin(yaw_t / 2.0)
  stool.write_mocap_pose_to_sim(mocap, env_ids=env_ids)


def _write_seated_pose(
  env,
  env_ids,
  origins,
  robot,
  stool,
  dx,
  dy,
  dz,
  yaw,
  rx,
  ry,
  stool_x,
  stool_y,
  stool_yaw,
  seat_height,
  q_noise,
  qd_noise,
):
  """Stage A reset: write the robot into the planted-feet seated pose on the stool."""
  dev = env.device
  n = len(env_ids)
  cfg = getattr(env, "cfg", None)
  ref = getattr(cfg, "reference", None)
  if ref is None:
    from sit_stand.config import ReferenceCfg

    ref = ReferenceCfg()
  sx = float(getattr(ref, "seated_local_x", 0.03))
  sz = float(getattr(ref, "seated_pelvis_z", 0.2387))

  stool_pos = torch.zeros((n, 3), device=dev)
  stool_pos[:, 0] = origins[:, 0] + stool_x + dx
  stool_pos[:, 1] = origins[:, 1] + stool_y + dy
  stool_pos[:, 2] = dz

  root = torch.zeros((n, 13), device=dev)
  root[:, 0] = stool_pos[:, 0] + sx + rx
  root[:, 1] = stool_pos[:, 1] + ry
  root[:, 2] = sz + dz
  root[:, 3] = torch.cos(yaw / 2.0)
  root[:, 6] = torch.sin(yaw / 2.0)
  robot.write_root_state_to_sim(root, env_ids=env_ids)

  q = seated_joint_targets(robot, ref)[env_ids].clone()
  qn = float(q_noise)
  if qn > 0.0:
    q = q + (torch.rand_like(q) * 2.0 - 1.0) * qn
  qd = torch.zeros_like(q)
  qdn = float(qd_noise)
  if qdn > 0.0:
    qd = (torch.rand_like(q) * 2.0 - 1.0) * qdn
  robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)

  mocap = torch.zeros((n, 7), device=dev)
  mocap[:, 0:3] = stool_pos
  yaw_t = float(stool_yaw)
  mocap[:, 3] = math.cos(yaw_t / 2.0)
  mocap[:, 6] = math.sin(yaw_t / 2.0)
  stool.write_mocap_pose_to_sim(mocap, env_ids=env_ids)


def _stand_bias_vec(env, nj: int, dev) -> "torch.Tensor":
  """Build (and cache) the STAND_FINAL reference bias vector [nj]."""
  cached = getattr(env, "_ss_stand_bias", None)
  if cached is not None:
    return cached
  robot = None
  try:
    robot = env.scene["robot"]
  except Exception:
    robot = None
  names = list(getattr(robot, "joint_names", []) or [])
  vec = torch.zeros(nj, device=dev)
  if not names:
    env._ss_stand_bias = vec
    return vec
  cfg = getattr(env, "cfg", None)
  bias_map = getattr(cfg, "stand_final_ref_bias", None) or {}
  for name, val in bias_map.items():
    if name in names:
      vec[names.index(name)] = float(val)
  env._ss_stand_bias = vec
  return vec


def reset_sit_stand(
  env,
  env_ids=None,
  stand_height: float = 0.42,
  stool_x: float = -0.22,
  stool_y: float = 0.0,
  stool_yaw: float = 0.0,
  seat_height: float = 0.24,
  stool_dx: tuple[float, float] = (0.0, 0.0),
  stool_dy: tuple[float, float] = (0.0, 0.0),
  stool_z: tuple[float, float] = (0.0, 0.0),
  robot_yaw: tuple[float, float] = (0.0, 0.0),
  robot_xy: tuple[float, float] = (0.0, 0.0),
  filter_initial_contacts: bool = True,
  max_resample: int = 8,
  init_seated: bool = False,
  preset_sit_hold: bool = True,
  seated_q_noise: float = 0.0,
  seated_qd_noise: float = 0.0,
  seated_vel_noise: float = 0.05,
  seated_snapshot_file: str = "",
  stand_snapshot_file: str = "",
  stand_snapshot_frac: float = 0.0,
  stand_q_noise: float = 0.02,
  stand_qd_noise: float = 0.05,
) -> None:
  """Reset-event: place robot in default stand pose and stool at sampled pose.

  With ``filter_initial_contacts`` each env is checked for any robot-stool
  contact and both feet grounded; invalid envs are resampled individually (up
  to ``max_resample`` extra tries). Statistics are accumulated on
  ``env._ss_reset_stats`` (see :func:`get_reset_stats`).
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  n = len(env_ids)
  dev = env.device
  origins = env.scene.env_origins[env_ids]
  robot = env.scene["robot"]
  stool = env.scene["stool"]

  dx = _sample(stool_dx, n, dev)
  dy = _sample(stool_dy, n, dev)
  dz = _sample(stool_z, n, dev)
  yaw = _sample(robot_yaw, n, dev)
  rx = _sample(robot_xy, n, dev)
  ry = _sample(robot_xy, n, dev)

  if not hasattr(env, "_ss_reset_stats"):
    reset_reset_stats(env)
  stats = env._ss_reset_stats
  stats["envs_total"] += n

  snap_used = None
  _clock_ids = None
  stand_env_ids = None
  stand_snap_used = None
  stool_pos_bk = None
  pelvis_bk = None
  if init_seated:
    # Mixed-slot reset (2026-12-22 实验结论): the first
    # stand_snapshot_frac of the env slots start directly from stand-entry
    # snapshots (PHASE_STAND_FINAL); the rest run the full sit->rise chain.
    _stand_snap = (
      _get_seated_snapshots(env, stand_snapshot_file)
      if (stand_snapshot_file and stand_snapshot_frac > 0.0)
      else None
    )
    _k = int(round(float(stand_snapshot_frac) * env.num_envs)) if _stand_snap is not None else 0
    _ids_list = env_ids.tolist() if torch.is_tensor(env_ids) else list(env_ids)
    _stand_list = [i for i in _ids_list if i < _k]
    _seated_list = [i for i in _ids_list if i >= _k]

    stool_pos_bk = torch.zeros((n, 3), device=dev)
    pelvis_bk = torch.zeros((n, 3), device=dev)

    _stand_pos = torch.tensor([_ids_list.index(i) for i in _stand_list], dtype=torch.long, device=dev)
    _seated_pos = torch.tensor([_ids_list.index(i) for i in _seated_list], dtype=torch.long, device=dev)
    if _stand_list:
      stand_env_ids = torch.tensor(_stand_list, dtype=torch.long, device=dev)
      _m = len(_stand_list)
      _pick = torch.randint(0, int(_stand_snap["root_rel"].shape[0]), (_m,))
      stand_snap_used = {k: v[_pick].to(dev) for k, v in _stand_snap.items()}
      _sdx = _sample(stool_dx, _m, dev)
      _sdy = _sample(stool_dy, _m, dev)
      _sdz = _sample(stool_z, _m, dev)
      _syaw = _sample(robot_yaw, _m, dev)
      _srx = _sample(robot_xy, _m, dev)
      _sry = _sample(robot_xy, _m, dev)
      _stand_origins = env.scene.env_origins[stand_env_ids]
      _stand_z_bump = 0.012  # clear the STAND_FINAL dropped threshold (0.389)
      _write_seated_snapshot_pose(
        env, stand_env_ids, _stand_origins, robot, stool,
        _sdx, _sdy, _sdz, _syaw, _srx, _sry,
        stool_x, stool_y, stool_yaw, stand_snap_used,
        stand_q_noise, stand_qd_noise, z_bump=_stand_z_bump,
      )
      stool_pos_bk[_stand_pos, 0] = _stand_origins[:, 0] + float(stool_x) + _sdx
      stool_pos_bk[_stand_pos, 1] = _stand_origins[:, 1] + float(stool_y) + _sdy
      stool_pos_bk[_stand_pos, 2] = _sdz
      pelvis_bk[_stand_pos, 0] = _stand_origins[:, 0] + stand_snap_used["root_rel"][:, 0] + _srx
      pelvis_bk[_stand_pos, 1] = _stand_origins[:, 1] + stand_snap_used["root_rel"][:, 1] + _sry
      pelvis_bk[_stand_pos, 2] = stand_snap_used["root_rel"][:, 2] + _stand_z_bump

    if _seated_list:
      _seated_ids = torch.tensor(_seated_list, dtype=torch.long, device=dev)
      _snap = _get_seated_snapshots(env, seated_snapshot_file)
      _o = env.scene.env_origins[_seated_ids]
      _sdx = _sample(stool_dx, len(_seated_list), dev)
      _sdy = _sample(stool_dy, len(_seated_list), dev)
      _sdz = _sample(stool_z, len(_seated_list), dev)
      _syaw = _sample(robot_yaw, len(_seated_list), dev)
      _srx = _sample(robot_xy, len(_seated_list), dev)
      _sry = _sample(robot_xy, len(_seated_list), dev)
      if _snap is not None:
        _pick = torch.randint(0, int(_snap["root_rel"].shape[0]), (len(_seated_list),))
        snap_used = {k: v[_pick].to(dev) for k, v in _snap.items()}
        _clock_ids = _seated_ids
        _write_seated_snapshot_pose(
          env, _seated_ids, _o, robot, stool,
          _sdx, _sdy, _sdz, _syaw, _srx, _sry,
          stool_x, stool_y, stool_yaw, snap_used, seated_q_noise, seated_qd_noise,
          vel_noise=seated_vel_noise,
        )
        stool_pos_bk[_seated_pos, 0] = _o[:, 0] + float(stool_x) + _sdx
        stool_pos_bk[_seated_pos, 1] = _o[:, 1] + float(stool_y) + _sdy
        stool_pos_bk[_seated_pos, 2] = _sdz
        pelvis_bk[_seated_pos, 0] = _o[:, 0] + snap_used["root_rel"][:, 0] + _srx
        pelvis_bk[_seated_pos, 1] = _o[:, 1] + snap_used["root_rel"][:, 1] + _sry
        pelvis_bk[_seated_pos, 2] = snap_used["root_rel"][:, 2]
      else:
        _write_seated_pose(
          env, _seated_ids, _o, robot, stool,
          _sdx, _sdy, _sdz, _syaw, _srx, _sry,
          stool_x, stool_y, stool_yaw, seat_height,
          seated_q_noise, seated_qd_noise,
        )
        stool_pos_bk[_seated_pos, 0] = _o[:, 0] + float(stool_x) + _sdx
        stool_pos_bk[_seated_pos, 1] = _o[:, 1] + float(stool_y) + _sdy
        stool_pos_bk[_seated_pos, 2] = _sdz
        pelvis_bk[_seated_pos, 0] = _o[:, 0] + _srx
        pelvis_bk[_seated_pos, 1] = _o[:, 1] + _sry
        pelvis_bk[_seated_pos, 2] = stand_height
    _refresh_contacts(env)
  elif filter_initial_contacts:
    attempts = torch.zeros(n, dtype=torch.long, device=dev)
    pending = torch.ones(n, dtype=torch.bool, device=dev)
    failed = torch.zeros(n, dtype=torch.bool, device=dev)
    first = True
    while True:
      _write_pose(
        env, env_ids, origins, robot, stool,
        dx, dy, dz, yaw, rx, ry,
        stand_height, stool_x, stool_y, stool_yaw, sel=pending,
      )
      _refresh_contacts(env)
      invalid = _layout_invalid(env)[env_ids] & pending
      if first:
        stats["raw_rejected"] += int(invalid.sum().item())
        first = False
      failed = failed | (invalid & (attempts >= max_resample))
      pending = invalid & (attempts < max_resample)
      if not bool(pending.any()):
        break
      attempts[pending] += 1
      dx[pending] = _sample(stool_dx, n, dev)[pending]
      dy[pending] = _sample(stool_dy, n, dev)[pending]
      dz[pending] = _sample(stool_z, n, dev)[pending]
      yaw[pending] = _sample(robot_yaw, n, dev)[pending]
      rx[pending] = _sample(robot_xy, n, dev)[pending]
      ry[pending] = _sample(robot_xy, n, dev)[pending]

    stats["envs_resampled"] += int((attempts > 0).sum().item())
    stats["total_resamples"] += int(attempts.sum().item())
    stats["max_tries_exceeded"] += int(failed.sum().item())
    stats["final_invalid"] += int(failed.sum().item())
  else:
    _write_pose(
      env, env_ids, origins, robot, stool,
      dx, dy, dz, yaw, rx, ry,
      stand_height, stool_x, stool_y, stool_yaw,
    )
    _refresh_contacts(env)

  # Final poses for state bookkeeping.
  if init_seated and stool_pos_bk is not None:
    stool_pos = stool_pos_bk
    stand_pelvis = pelvis_bk
  else:
    stool_pos = torch.zeros((n, 3), device=dev)
    stool_pos[:, 0] = origins[:, 0] + stool_x + dx
    stool_pos[:, 1] = origins[:, 1] + stool_y + dy
    stool_pos[:, 2] = dz
    stand_pelvis = torch.zeros((n, 3), device=dev)
    stand_pelvis[:, 0] = origins[:, 0] + rx
    stand_pelvis[:, 1] = origins[:, 1] + ry
    stand_pelvis[:, 2] = stand_height
  seat_top_z = dz + float(seat_height)

  # Remember where the feet were planted, for the foot-drift penalty.
  try:
    home = torch.zeros((env.num_envs, 2, 2), device=dev)
    for si, side in enumerate(("left", "right")):
      pos = robot.data.body_link_pos_w[:, _foot_index(env, side), :2]
      home[env_ids, si] = pos[env_ids]
    env._ss_foot_home_xy = home
  except Exception:
    pass
  try:
    _q = robot.data.root_link_quat_w
    _qw, _qx, _qy, _qz = _q.unbind(dim=-1)
    yaw = torch.atan2(
      2.0 * (_qw * _qz + _qx * _qy), 1.0 - 2.0 * (_qy * _qy + _qz * _qz)
    )
    yaw_home = torch.zeros(env.num_envs, device=dev)
    yaw_home[env_ids] = yaw[env_ids]
    env._ss_yaw_home = yaw_home
  except Exception:
    pass

  reset_state(
    env, env_ids, stool_pos, seat_top_z, stand_pelvis,
    init_seated=init_seated,
    preset_sit_hold=preset_sit_hold,
    stand_snapshot_ids=stand_env_ids,
    stand_snapshot_pelvis=(pelvis_bk[torch.tensor([_ids_list.index(i) for i in stand_env_ids.tolist()], dtype=torch.long, device=dev)] if stand_env_ids is not None else None),
    stand_snapshot_stool_pos=(stool_pos_bk[torch.tensor([_ids_list.index(i) for i in stand_env_ids.tolist()], dtype=torch.long, device=dev)] if stand_env_ids is not None else None),
  )

  if snap_used is not None and _clock_ids is not None:
    # Restore the state-machine clocks/EMA of the real seated snapshot so the
    # resumed policy sees the same observation distribution it was trained on.
    # (Mixed-slot: seated subset only; stand slots stay in STAND_FINAL.)
    st = get_state(env)
    st.phase[_clock_ids] = PHASE_SIT
    st.sit_achieved[_clock_ids] = True
    _wg_on = bool(getattr(getattr(env, "cfg", None), "wait_go_enabled", False))
    st.phase_time[_clock_ids] = snap_used["phase_time"]
    st.phase_frames[_clock_ids] = torch.clamp((snap_used["phase_time"] / 0.02).long(), 0, 1000)
    st.sit_frames[_clock_ids] = snap_used["sit_frames"].long()
    st.sf_hist[_clock_ids] = False
    if _wg_on:
      st.long_sit_frames[_clock_ids] = 0
      st.long_sit_max_frames[_clock_ids] = 0
    else:
      st.long_sit_frames[_clock_ids] = snap_used["long_sit_frames"].long()
      st.long_sit_max_frames[_clock_ids] = torch.maximum(st.long_sit_max_frames[_clock_ids], snap_used["long_sit_frames"].long())
    st.pitch_ema[_clock_ids] = snap_used["pitch_ema"]
    st.seat_contact_time[_clock_ids] = snap_used["seat_contact_time"]
    if "time_frames" in snap_used:
      if _wg_on:
        # E handoff time spec: go clock + sit-hold counters start at the
        # handoff moment, NOT from the pool recording time.
        st.time_frames[_clock_ids] = 0
      else:
        st.time_frames[_clock_ids] = snap_used["time_frames"].long()
    if "ref_pelvis_local" in snap_used:
      st.ref_pelvis_local[_clock_ids] = snap_used["ref_pelvis_local"]
    if bool(getattr(getattr(env, "cfg", None), "wait_go_enabled", False)):
      # Wait-ref anchor = the pose the robot actually spawns in (snapshot
      # joints + spawn noise). Zero tracking error at t=0; a real pose
      # model_399 held for 20 s with sit_ok.
      _root = robot.data.root_link_pos_w[_clock_ids]
      _stool = st.stool_pos[_clock_ids]
      _sl = torch.zeros((len(_clock_ids), 3), device=dev)
      _sl[:, 0] = _root[:, 0] - _stool[:, 0]
      _sl[:, 1] = _root[:, 1] - _stool[:, 1]
      _sl[:, 2] = _root[:, 2]
      # Clamp the wait-ref into the soft-limit safe band: the m399 snapshot
      # sits DEEP (hip_pitch ~-2.18) and tracking it pushed hip_pitch past
      # its soft lower limit (~-1.825) -> joint_soft_limit deaths while
      # seated. Tracking a clamped ref pulls the joints back inside.
      _sjl = robot.data.soft_joint_pos_limits[_clock_ids]
      _lo = _sjl[..., 0] + 0.08
      _hi = _sjl[..., 1] - 0.08
      st.snap_seated_joint_pos[_clock_ids] = torch.clamp(
        robot.data.joint_pos[_clock_ids], _lo, _hi
      )
      st.snap_seat_local[_clock_ids] = _sl
    # replay fix (实验结论 2026-12-23 19:42): restore the remaining
    # per-env state that the policy observes or the solver warm-starts from.
    _am = getattr(env, "action_manager", None)
    if _am is not None and "last_action" in snap_used:
      _am.action[_clock_ids] = snap_used["last_action"].to(
        device=_am.action.device, dtype=_am.action.dtype
      )
    _sim = getattr(env, "sim", None)
    if _sim is not None:
      if "ctrl" in snap_used:
        _sim.data.ctrl[_clock_ids] = snap_used["ctrl"].to(
          device=_sim.data.ctrl.device, dtype=_sim.data.ctrl.dtype
        )
      _sim.forward()
      if "qacc_warmstart" in snap_used:
        _sim.data.qacc_warmstart[_clock_ids] = snap_used["qacc_warmstart"].to(
          device=_sim.data.qacc_warmstart.device, dtype=_sim.data.qacc_warmstart.dtype
        )
    _om = getattr(env, "observation_manager", None)
    if _om is not None:
      _om._obs_buffer = None
    # replay fix 2 (实验结论 2026-12-23 19:42): action-delay buffers
    # (0..10 physics steps stochastic lag, per-env history + lag state)
    _acts = getattr(robot, "actuators", None)
    if _acts is not None:
      for _di, _a in enumerate(_acts):
        _dbs = getattr(_a, "_delay_buffers", None)
        if not _dbs:
          continue
        for _db in _dbs.values():
          _k = "delay%d" % _di
          if _k + "_buf" not in snap_used:
            continue
          _cb = _db._buffer
          _b = snap_used[_k + "_buf"].to(dev)
          _shape = (int(_cb._max_len), int(env.num_envs)) + tuple(_b.shape[2:])
          if _cb._buffer is None or tuple(_cb._buffer.shape) != _shape:
            _cb._buffer = torch.zeros(_shape, device=dev, dtype=_b.dtype)
          # Align per-slot circular history to the current global pointer:
          # pool slots were sampled at different pointers while CircularBuffer
          # keeps ONE scalar pointer for the whole batch.  B_new[j] =
          # B_orig[(j + p_slot - p_global) mod L].
          _p_slot = snap_used[_k + "_ptr"].to(dev).long()
          _g = int(getattr(_cb, "_pointer", -1) or -1)
          if _g < 0:
            _g = 0
          _L = int(_cb._max_len)
          _ar = torch.arange(_L, device=dev)
          _gidx = (_ar.unsqueeze(0) + _p_slot.unsqueeze(1) - _g) % _L
          _b_al = torch.gather(_b, 1, _gidx.unsqueeze(-1).expand(-1, -1, _b.shape[-1]))
          _cb._buffer[:, _clock_ids] = _b_al.permute(1, 0, 2)
          if int(getattr(_cb, "_pointer", -1)) < 0:
            _cb._pointer = _g
          _cb._num_pushes[_clock_ids] = snap_used[_k + "_num_pushes"].to(dev).long()
          _db._current_lags[_clock_ids] = snap_used[_k + "_lags"].to(dev).long()
          _db._step_count[_clock_ids] = snap_used[_k + "_step_count"].to(dev).long()
          if _k + "_phase" in snap_used:
            _db._phase_offsets[_clock_ids] = snap_used[_k + "_phase"].to(dev).long()
