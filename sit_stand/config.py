"""Configuration for Q1-SitStand-Stool-v0 (independent sit-stand-on-stool task)."""

from __future__ import annotations

from dataclasses import dataclass, field

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import GaussianNoiseCfg as GaussianNoise
from mjlab.viewer import ViewerConfig

from sit_stand import mdp as smdp
from sit_stand.actions import ReferenceJointPositionActionCfg
from sit_stand.robot import ModParamsCfg, get_q1_robot_cfg_mod
from sit_stand.stool import StoolCfg, get_stool_entity_cfg

from src.assets.robots import Q1_ACTION_SCALE


@dataclass
class RandomizationCfg:
  """Per-episode randomization ranges (sampled at every reset).

  Defaults are all zero = fixed layout. The "randomized" stage starts with the
  narrow ranges validated in the retrain checklist appendix (0/1024 initial
  collisions with seed 42) and still passes through the per-env reset
  collision filter (``reset_sit_stand``); widen item by item only after
  re-running the reset validation script with several seeds / range bounds.
  """

  stool_dx: tuple[float, float] = (0.0, 0.0)
  stool_dy: tuple[float, float] = (0.0, 0.0)
  stool_z: tuple[float, float] = (0.0, 0.0)
  robot_yaw: tuple[float, float] = (0.0, 0.0)
  robot_xy: tuple[float, float] = (0.0, 0.0)
  seat_friction: tuple[float, float] = (0.6, 0.6)
  seated_q_noise: float = 0.0
  seated_qd_noise: float = 0.0


def randomization_for_stage(stage: str) -> RandomizationCfg:
  """Small, collision-free-by-construction ranges (stage 'randomized')."""
  if stage == "randomized":
    return RandomizationCfg(
      stool_dx=(-0.005, 0.005),   # stool front-back distance (m)
      stool_dy=(-0.005, 0.005),   # stool lateral offset (m)
      stool_z=(-0.005, 0.005),    # seat height delta (m)
      robot_yaw=(-0.02, 0.02),    # robot initial facing yaw (rad)
      robot_xy=(-0.005, 0.005),   # robot initial xy offset (m)
      seat_friction=(0.5, 0.7),   # per-episode, per-env seat friction
    )
  if stage == "rise_a":
    # Stage A: start in the seated pose with small perturbations.
    return RandomizationCfg(
      stool_dx=(-0.004, 0.004),
      stool_dy=(-0.004, 0.004),
      stool_z=(-0.003, 0.003),
      robot_yaw=(-0.05, 0.05),
      robot_xy=(-0.01, 0.01),
      seat_friction=(0.5, 0.8),
      seated_q_noise=0.03,
      seated_qd_noise=0.15,
    )
  return RandomizationCfg()


@dataclass
class ThresholdsCfg:
  """Task thresholds (meters / radians / seconds)."""

  stand_height: float = 0.42
  sit_tilt_max: float = 0.45
  sit_xy_max: float = 0.10
  sit_hold_time: float = 1.0
  stand_tilt_max: float = 0.35
  stand_height_tol: float = 0.03
  stand_descend_tol: float = 0.03
  stand_hold_time: float = 0.8
  max_tilt_rad: float = 0.85
  min_pelvis_height: float = 0.18
  max_seat_penetration: float = 0.06
  seat_penetration_tol: float = 0.005
  max_joint_velocity: float = 12.0
  upright_std: float = 0.25
  support_frac_min: float = 0.20
  """Effective weight bearing threshold: upward seat support force / robot weight."""
  stand_foot_load_min: float = 0.0
  """Per-foot upward force fraction of body weight required in stand_ok
  (0 = off; rise_a uses 0.30)."""
  fist_support_min_n: float = 0.25
  """Trial only (fist assist): minimum upward wrist force counted as real
  support on the seat top surface. Side/lateral wrist contact has ~0 upward
  force and stays forbidden."""


@dataclass
class ReferenceCfg:
  """Time-driven squat / rise reference path (stool frame)."""

  seated_local_x: float = 0.06
  """Seated pelvis x in the stool frame (m): 6 cm in front of the seat centre."""
  seated_pelvis_z: float = 0.2387
  """Seated pelvis height (m); from the IK scan (root z=0.33, no forbidden
  contact, ~1 mm seat penetration, feet flat)."""
  down_time_s: float = 2.0
  """Duration of the standing -> seated reference path (s)."""
  rise_time_s: float = 1.5
  """Duration of the seated -> standing reference path after sit_achieved (s)."""
  seated_hip_pitch: float = -1.6150  # -92.5 deg (IK seated pose, seat_height 0.21 m)
  seated_knee: float = 1.7470        # 100.1 deg (seat_height 0.21 m)
  seated_ankle_pitch: float = -0.2520  # -14.4 deg (seat_height 0.21 m)
  arm_forward_rad: float = 0.0
  """Both shoulder_pitch targets; negative swings wrists forward (avoid stool)."""
  ik_rise_path: bool = False
  """Use the 3-phase planted-feet IK rise table (IK_RISE_PATH): lean
  forward while seated, lift off after the CoM crosses the heels, then
  extend. Off by default so historical runs are unchanged."""
  ik_down_path: bool = False
  """Use the planted-feet IK descent table (``reference.IK_DOWN_PATH``) instead
  of the single smoothstep home->seated interpolation. The table keeps both
  feet flat/planted on the floor, holds the CoM over the feet during the squat
  and only shifts the pelvis back onto the seat once the butt is about to
  contact it. Off by default so historical runs are unchanged."""

  seated_hip_roll_left: float | None = None
  seated_hip_roll_right: float | None = None
  seated_hip_yaw_left: float | None = None
  seated_hip_yaw_right: float | None = None
  seated_ankle_roll_left: float | None = None
  seated_ankle_roll_right: float | None = None
  """Optional seated targets (rad) for the lateral joints, per side.

  Default None = keep the standing value (the joints are then frozen in the
  reference and carry a permanent PD preload during the hold). Setting them to
  ``home + measured PD error`` removes that preload without changing the pose
  the policy already found.
  """


@dataclass
class ElbowCapCfg:
  """Smooth upper cap for the two elbow targets (300-iteration run)."""

  enabled: bool = True
  soft_upper_margin: float = 0.03
  """U = soft_upper - soft_upper_margin (rad)."""
  k_below_u: float = 0.05
  """K = U - k_below_u; target is compressed by k*tanh((t-K)/k) above K."""


@dataclass
class AnkleCapCfg:
  """Optional smooth target cap for left/right ankle pitch (default OFF)."""

  enabled: bool = False
  soft_margin: float = 0.03
  """Distance kept inside both soft limits (lower+margin, upper-margin)."""
  k_inside: float = 0.05
  """Width of the tanh compression region near each margin."""


@dataclass
class TargetCapCfg:
  """Hard clamp of ALL joint targets inside the soft limits (default ON).

  2026-12-22: the adapted standing policy held a systematic post-stand bias
  (right_ankle_roll up to +0.52 rad vs a 0.3142 soft limit; after clamping
  roll it redirected to left_ankle_pitch past -0.724). Clamping every target
  to soft-limit minus margin removes all command-driven soft-limit
  terminations while the joint_soft_margin reward still pulls the policy
  away from riding the clamp edges.
  """

  enabled: bool = True
  soft_margin: float = 0.012


@dataclass
class LoadShapingCfg:
  """Dense landing-position + load reward (new term ``load_dense``; weight 0
  by default, so existing stages/runs are unchanged unless enabled)."""

  load_scale: float = 0.40
  """load = clip(support_frac / load_scale, 0, 1)."""
  place_threshold: float = 0.14
  place_width: float = 0.05
  """place = clip((place_threshold - dxy) / place_width, 0, 1)."""
  down_start: float = 0.75
  """gate = clip((down_progress - down_start) / (1 - down_start), 0, 1)."""
  deficit_target: float = 0.35
  """load deficit penalty target support_frac (below this penalized)."""
  deficit_down_start: float = 0.75
  stop_after_achieved: bool = False
  foot_unload_min_frac: float = 0.15
  """Per-foot target upward normal force as fraction of robot weight for
  the dense ``foot_unload`` penalty (0.15 = 15% of body weight per foot)."""


@dataclass
class LongHoldCfg:
  """Long-hold shaping for the new ``long_sit_progress`` reward term.

  Training-side only: the term pays 0..1 for the current continuous sit-ok run
  measured against ``target_s`` (default 15 s = the acceptance window), so the
  policy is rewarded for holding longer instead of saturating at 1 s. No
  acceptance criterion (sit_ok / support_ok / 1 s milestone / terminations) is
  changed by this term; its weight defaults to 0.0 (off).
  """

  target_s: float = 15.0
  """Continuous sit-ok window (seconds) the progress reward grows over."""


@dataclass
class SeatedDriftCfg:
  """Seated-creep damping for the new ``seated_drift`` penalty (default off)."""

  pelvis_speed_scale: float = 0.10
  """Pelvis speed (m/s) that scores 1.0 of the penalty."""
  pitch_rate_scale: float = 0.5
  """Torso pitch rate (rad/s, either direction) that scores 1.0."""
  active_only_in_sit: bool = True
  """Penalise drift only in PHASE_SIT (descent keeps the original shaping)."""
  active_only_after_sit_achieved: bool = False
  """If True, penalise drift only after ``sit_achieved`` (hold only). PHASE_SIT
  starts at the first seat contact, where pelvis speeds are ~20x the hold
  creep; needed for weights strong enough to fight the creep."""
  max_penalty: float = 5.0


@dataclass
class LandingImpactCfg:
  """Landing-impact damping for the new ``landing_impact`` penalty (default off)."""

  max_support: float = 0.85
  """Seat load (fraction of body weight) above which the landing is an impact."""
  max_down_speed: float = 0.06
  """Pelvis downward speed (m/s) above which the landing is an impact."""
  active_only_before_sit: bool = True
  """Only penalise until ``sit_achieved`` (landing), never during the hold."""
  max_penalty: float = 5.0


@dataclass
class LoadBalanceCfg:
  """Weight-distribution shaping (``seat_load_band`` / ``foot_lr_imbalance``)."""

  low: float = 0.30
  """Seat load fraction below which the two-sided hinge penalty starts."""
  high: float = 0.70
  """Seat load fraction above which the two-sided hinge penalty starts."""
  band_scale: float = 0.10
  """Load-fraction excess that scores 1.0 of the band penalty."""
  lr_deadzone: float = 0.15
  """|F_L - F_R| / robot weight below which the imbalance penalty is zero."""
  lr_scale: float = 0.15
  """Imbalance excess that scores 1.0 of the imbalance penalty."""
  active_only_in_sit: bool = True
  max_penalty: float = 5.0


@dataclass
class FootDriftCfg:
  """Foot-position keeping for the ``foot_drift`` penalty (default off)."""

  deadzone: float = 0.02
  """Foot displacement (m) from the reset position that costs nothing."""
  scale: float = 0.03
  """Excess displacement (m) that scores 1.0 of the penalty."""
  active_only_in_sit: bool = True
  max_penalty: float = 5.0
  slip_speed_scale: float = 0.05
  """Foot sliding speed (m/s) that scores 1.0 of the ``foot_slip`` penalty."""
  yaw_deadzone: float = 0.026
  """Pelvis yaw drift (rad, ~1.5 deg) that costs nothing."""
  yaw_scale: float = 0.035
  """Yaw drift excess (rad, ~2 deg) that scores 1.0 of the yaw penalty."""
  yaw_active_only_in_sit: bool = True
  pitch_floor: float = 0.18
  """Signed torso pitch (rad, forward lean positive) below which the
  lean-back guard starts."""
  pitch_floor_scale: float = 0.10
  pitch_floor_active_only_in_sit: bool = True


@dataclass
class WristClearanceCfg:
  """Dense paw/wrist clearance to the seat box (training-side shaping, off by
  default: ``RewardWeightsCfg.wrist_seat_clearance = 0.0``).

  2026-12-21 R1 audit: the remaining late failures were feet unloading and
  then the right wrist_yaw_link touching the seat (forbidden_torso_contact).
  The box-SDF clearance (min over both wrists to the seat slab) gives a smooth
  gradient before that contact happens.
  """

  d0: float = 0.10
  """Surface clearance (m) below which the penalty starts (0..1 over d0)."""
  min_sit_frames: int = 0
  """Control frames into PHASE_SIT before the penalty activates (gate)."""
  active_only_in_sit: bool = True
  max_penalty: float = 5.0


@dataclass
class LegClearanceCfg:
  """Dense shin/knee clearance to the stool (training-side shaping, off by
  default: ``RewardWeightsCfg.leg_seat_clearance = 0.0``).

  2026-12-21 V-round audit: the reference descent passes the shin/knee only
  2-5 cm from the seat front edge and ``forbidden_leg_contact`` only fires at
  contact (no gradient before it), so deterministic rollouts clipped the stool
  at 1.7 s. This box-SDF clearance (knee + ankle link origins minus the 3.8 cm
  shin radius, min over both legs to all stool boxes) gives a smooth gradient.
  Active from t=0 (no phase gate) so it shapes the descent too.
  """

  d0: float = 0.06
  """Surface clearance (m) below which the penalty starts (0..1 over d0)."""
  max_penalty: float = 5.0
  shin_radius: float = 0.038
  """Shin/knee capsule radius subtracted from the link-origin box SDF."""


@dataclass
class JointSoftMarginCfg:
  """Dense hinge penalty for approaching soft joint position limits
  (training-side shaping, off by default: ``RewardWeightsCfg.joint_soft_margin = 0.0``).

  2026-12-21 from-scratch audit: left/right shoulder_roll home (0.180 rad) is
  only 0.123 rad above its soft lower limit, elbow 0.132 rad below its soft
  upper limit and knee 0.098 rad above its soft lower limit (factor 0.9).
  From-scratch exploration can therefore cross a soft limit at low cost, and
  once surviving has negative value the policy exploits it to terminate early.
  The running ``joint_limit`` reward only fires AFTER the soft limit is crossed
  (= termination), so it gives no gradient before the cliff. This term is the
  smooth band before the cliff.
  """

  margin: float = 0.08
  """Distance (rad) to the soft limit below which the penalty ramps 0 -> 1."""
  max_penalty: float = 5.0


@dataclass
class SeatXyMarginCfg:
  """Position-margin damping for the new ``seat_xy_margin`` penalty (default off)."""

  margin: float = 0.06
  """dxy (m) below which the penalty is zero (default = seated reference offset)."""
  scale: float = 0.04
  """dxy excess (m) that scores 1.0 of the penalty."""
  active_only_in_sit: bool = True
  """Penalise only in PHASE_SIT (the descent keeps the original shaping)."""
  max_penalty: float = 5.0


@dataclass
class BalanceTrackingCfg:
  """Balance-quality modulation of the pelvis tracking reward near sitting."""

  enabled: bool = True
  g_clip_denom: float = 0.5
  """g = clip(down_progress / g_clip_denom, 0, 1)."""
  speed_sigma: float = 1.0
  """speed_ok = exp(-(w_back / speed_sigma)^2), w_back = max(-w_y, 0) rad/s."""
  tilt_sigma: float = 0.35
  """tilt_ok = exp(-(torso_tilt / tilt_sigma)^2)."""
  w_speed: float = 0.4
  w_feet: float = 0.4
  w_tilt: float = 0.2
  """quality = w_speed*speed_ok + w_feet*feet_ok + w_tilt*tilt_ok."""
  max_suppress: float = 0.7
  """tracking = Phi * (1 - max_suppress * g * (1 - quality))."""


@dataclass
class LandingGatingCfg:
  """Trial B (default OFF): landing-position + load gating on ref_tracking.

  Multiplies the existing (balance-aware) tracking score by

    gate  = clip((down_progress - down_start) / (1 - down_start), 0, 1)
    place = clip((place_threshold - dxy) / place_width, 0, 1)
    load  = clip(support_frac / load_threshold, 0, 1)
    valid = seat_contact & both_feet & ~forbidden_torso & ~forbidden_leg
            & (seat_penetration <= max_seat_penetration) & (torso_tilt < sit_tilt_max)
    quality = where(valid, place * load, 0)
    tracking_B = tracking_A * (1 - max_suppress * gate * (1 - quality))

  Default ``enabled=False``: A group / all existing runs are unchanged.
  """

  enabled: bool = False
  down_start: float = 0.75
  """gate starts rising once down_progress > down_start (full at 1.0)."""
  place_threshold: float = 0.14
  place_width: float = 0.05
  """place = clip((place_threshold - dxy) / place_width, 0, 1)."""
  load_threshold: float = 0.20
  """load = clip(support_frac / load_threshold, 0, 1); above it no extra gain."""
  max_suppress: float = 0.40
  """At gate=1 and quality=0 the score keeps only (1 - max_suppress)."""


@dataclass
class RewardWeightsCfg:
  """Per-control-step reward weights (scale_rewards_by_dt=False).

  Follows the retrain checklist §三:
    r_down = 2.0*Phi + 0.1*upright + 0.1*both_feet - 0.005*sum((a_t-a_{t-1})^2)
  plus effective weight bearing +2, continuous sit progress 0..+2, rise prep
  +1, rise progress +2, final stand +2, one-time success +3.
  Penalty weights are the per-step equivalents of the earlier dt-scaled ones.
  """

  ref_tracking: float = 2.0
  upright: float = 0.1
  feet_both: float = 0.1
  seat_support: float = 2.0
  sit_progress: float = 2.0
  long_sit_progress: float = 0.0
  """Long-hold progress reward (0..1 over ``long_hold.target_s``; 0 = off)."""
  seated_drift: float = 0.0
  """Penalty weight for pelvis/torso drift while seated (negative = penalty)."""
  landing_impact: float = 0.0
  """Penalty weight for slamming onto the seat during landing (negative)."""
  seat_xy_margin: float = 0.0
  """Penalty weight for the pelvis drifting toward the sit_xy_max limit (negative)."""
  load_dense: float = 0.0
  """Dense landing-position x load reward (0 = off; new experiment)."""
  load_deficit: float = 0.0
  """Penalty weight for being below deficit_target support during landing (negative = penalty)."""
  rise_prep: float = 1.0
  rise_progress: float = 2.0
  final_stand: float = 2.0
  success: float = 3.0
  stand_hold: float = 0.0
  """Dense reward per step in a stable stand (STAND_FINAL + stand_ok)."""
  backward_pitch_angvel: float = 0.0
  """Experimental (trial B): weight on backward torso pitch rate before first support."""
  joint_vel_l2: float = -4e-5
  action_rate_l2: float = -0.005
  joint_limit: float = -0.04
  forbidden_contact: float = -0.06
  foot_lift: float = -0.004
  foot_unload: float = 0.0
  """Dense smooth penalty for single-foot unloading after sit_achieved
  (returns 0..1; use a NEGATIVE weight, default 0 = off)."""
  seat_load_band: float = 0.0
  """Two-sided hinge penalty keeping the seat load inside [low, high]
  (use a NEGATIVE weight, default 0 = off)."""
  foot_lr_imbalance: float = 0.0
  """Penalty on |F_L - F_R| / weight beyond a deadzone (NEGATIVE, default off)."""
  foot_drift: float = 0.0
  """Penalty for the feet walking away from their reset position
  (NEGATIVE, default off)."""
  foot_slip: float = 0.0
  """Penalty on foot sliding speed while in contact (NEGATIVE, default off)."""
  pelvis_yaw: float = 0.0
  """Penalty on pelvis yaw drift from the reset facing (NEGATIVE, default off)."""
  torso_pitch_floor: float = 0.0
  """One-sided guard against leaning back while seated (NEGATIVE, default off)."""
  wrist_seat_clearance: float = 0.0
  """Dense paw/wrist-to-seat clearance penalty (NEGATIVE, default off)."""
  leg_seat_clearance: float = 0.0
  """Dense shin/knee-to-stool clearance penalty (NEGATIVE, default off)."""
  joint_soft_margin: float = 0.0
  """Dense hinge penalty for approaching soft joint position limits
  (NEGATIVE, default off; see JointSoftMarginCfg)."""
  seat_penetration: float = -0.1
  excessive_joint_vel: float = -0.001


def weights_for_stage(stage: str) -> RewardWeightsCfg:
  """Stage-specific reward weights.

  - ``sit``: fixed-layout sit only. r_down + effective support + sit progress;
    bare contact, rise prep/progress, final stand and success are zero.
  - ``full`` / ``randomized``: full stand -> sit -> rise -> stand task.
  """
  w = RewardWeightsCfg()
  if stage == "sit":
    w.rise_prep = 0.0
    w.rise_progress = 0.0
    w.final_stand = 0.0
    w.success = 0.0
  if stage == "rise_a":
    # Stage A: seated-init -> rise -> stand only (10 s episodes).
    w.seat_support = 0.0
    w.sit_progress = 0.0
    w.long_sit_progress = 0.0
    w.ref_tracking = 2.0
    w.upright = 0.3
    w.feet_both = 0.1
    w.rise_prep = 0.0  # 记录 2026-12-22: snapshot already earns 0.82 at reset; remove free reward
    w.rise_progress = 8.0
    w.final_stand = 8.0
    w.stand_hold = 5.0
    w.success = 200.0
    w.joint_soft_margin = -5.0
    w.leg_seat_clearance = -1.5
    w.wrist_seat_clearance = -1.0
    w.action_rate_l2 = -0.02
  return w


@dataclass
class SitStandEnvCfg(ManagerBasedRlEnvCfg):
  """ManagerBasedRlEnvCfg with extra sit-stand task configuration."""

  stage: str = "randomized"
  support_reward_require_sit_ok: bool = True
  """If True, the +2 seat-support reward requires PHASE_SIT + full sit_ok
  (feet grounded, torso tilt and landing xy within limits); physical
  ``support_ok`` statistics are still kept separately. Default for stage
  ``sit`` is True, for ``full``/``randomized`` False (preserve old behavior)."""
  backward_penalty_until_sit_achieved: bool = False
  """If True, the backward pitch-rate penalty also stays active after the
  first effective support until continuous sit hold (``sit_achieved``)."""
  backward_penalty_after_sit_achieved: bool = False
  """If True, the backward pitch-rate penalty stays active for the whole
  episode, including after ``sit_achieved`` (long seated hold experiments)."""
  backward_penalty_only_after_sit_achieved: bool = False
  """If True, the backward pitch-rate penalty is active ONLY after
  ``sit_achieved``; descent/landing logic is left untouched (task-book B)."""
  soft_limit_terminate: bool = True
  """If False, leaving the soft joint limits is no longer a termination
  (dense joint_soft_margin penalty stays active). Default True keeps
  existing behavior/tests."""
  fist_assist_enabled: bool = False
  """Switchable double-fist support trial (default False; main task still
  treats any wrist-stool contact as forbidden).

  Only when True:
    * wrist_yaw_link contact with the seat TOP surface is allowed during the
      expected support phases (SQUAT / SIT / RISE) and only with real upward
      support force >= thresholds.fist_support_min_n;
    * elbow / shoulder / torso / waist / head contact with any stool geom is
      still forbidden; wrist contact with stool legs or seat side/side faces
      (no upward force) is still forbidden;
    * wrist support force is measured separately from hip support
      (``seat_support`` still only sums pelvis + hip links).
  """
  stool: StoolCfg = field(default_factory=StoolCfg)
  mods: ModParamsCfg = field(default_factory=ModParamsCfg)
  rand: RandomizationCfg = field(default_factory=RandomizationCfg)
  thresholds: ThresholdsCfg = field(default_factory=ThresholdsCfg)
  reference: ReferenceCfg = field(default_factory=ReferenceCfg)
  reward_weights: RewardWeightsCfg = field(default_factory=RewardWeightsCfg)
  elbow_cap: ElbowCapCfg = field(default_factory=ElbowCapCfg)
  ankle_cap: AnkleCapCfg = field(default_factory=AnkleCapCfg)
  target_cap: TargetCapCfg = field(default_factory=TargetCapCfg)
  balance_tracking: BalanceTrackingCfg = field(default_factory=BalanceTrackingCfg)
  landing_gating: LandingGatingCfg = field(default_factory=LandingGatingCfg)
  load_shaping: LoadShapingCfg = field(default_factory=LoadShapingCfg)
  long_hold: LongHoldCfg = field(default_factory=LongHoldCfg)
  seated_drift: SeatedDriftCfg = field(default_factory=SeatedDriftCfg)
  landing_impact: LandingImpactCfg = field(default_factory=LandingImpactCfg)
  seat_xy_margin: SeatXyMarginCfg = field(default_factory=SeatXyMarginCfg)
  load_balance: LoadBalanceCfg = field(default_factory=LoadBalanceCfg)
  foot_drift: FootDriftCfg = field(default_factory=FootDriftCfg)
  wrist_clearance: WristClearanceCfg = field(default_factory=WristClearanceCfg)
  leg_clearance: LegClearanceCfg = field(default_factory=LegClearanceCfg)
  joint_soft_margin: JointSoftMarginCfg = field(default_factory=JointSoftMarginCfg)
  obs_extras: bool = False
  """TRAINING-side switch: append the 2026-12-21 audit features to the
  actor/critic observations (signed torso pitch margin, 4 s pitch EMA trend,
  left/right foot load; critic additionally time_since_seated). Default
  False keeps the historical 90/93-dim layout for old checkpoints and
  evaluations; from-scratch runs turn it on via CLI/params."""
  pitch_ema_tau_s: float = 4.0
  """Time constant (s) of the slow torso-pitch EMA used by the
  ``pitch_ema_trend`` observation (only added when ``obs_extras``)."""
  foot_unload_only_after_sit_achieved: bool = True
  sit_hold_gate_s: float = 0.0
  """If > 0, the SIT->RISE transition additionally requires the independent
  long_sit counter to have accrued this many seconds of continuous sit_ok
  (acceptance mode: real 15 s seated hold before the rise is allowed)."""
  wait_go_enabled: bool = False
  """rise13 (2026-12-23): per-env release gate. While True each
  seated-spawn env gets go_frames ~ U(wait_go_min_s, wait_go_max_s)
  (or wait_go_fixed_s for eval); the SIT->RISE transition additionally
  requires st.go, and the go_signal observation is appended (last
  column, actor+critic). The ref clock starts at go; waiting-period
  counters keep their preset values."""
  wait_go_min_s: float = 1.0
  wait_go_max_s: float = 18.0
  wait_go_fixed_s: float = 0.0
  wait_go_pre_rise_frac: float = 0.0
  """E: fraction of envs given go_frames=0 at reset (immediate rise slots)."""
  sit_rewards_stop_on_go: bool = False
  """E: sit reward terms pay during the wait and stop at go (not sit_achieved)."""
  """> 0: every seated-spawn env releases at exactly this time (eval)."""
  early_leave_weight: float = -2.0
  """Per-step penalty while waiting (phase==SIT, pre-go) with the seat
  support lost (the policy tried to rise before the release)."""
  stand_final_bias_enabled: bool = True
  """记录 2026-12-23: canonical bias is TOXIC (true no-bias 1147
  control = 35/64 success vs 0 with bias). rise11+ trains with this
  OFF via --env.stand-final-bias-enabled=False."""
  stand_final_ref_bias: dict = field(default_factory=dict)
  """STAND_FINAL static reference bias: joint-name -> rad. Gravity-
  compensation offset baked into the reference table (deployment-legal
  residual-equivalent, no runtime hook). Empty dict = disabled."""
  stand_final_bias_blend_s: float = 0.25
  """Blend time (s) ramping the STAND_FINAL ref bias in from phase entry."""
  stand_snapshot_file: str = ""
  """STAND_FINAL entry snapshot pool npz for mixed-slot resets (empty=off)."""
  stand_snapshot_frac: float = 0.0
  """Fraction of env slots (global index < frac*num_envs) that reset
  directly into stand-entry snapshots; the rest run the full chain."""
  stand_q_noise: float = 0.02
  """Half-range (rad) uniform joint-position perturbation on stand resets."""
  stand_qd_noise: float = 0.05
  """Half-range (m/s) uniform base linear-velocity perturbation on stand
  resets (joint velocity noise uses the same scale)."""
  """If False, the dense ``foot_unload`` penalty is active for the whole
  PHASE_SIT (including the first second), not only after ``sit_achieved``."""

  # ---- training-only initial-state perturbation (evaluation stays nominal) --
  init_yaw_range: float = 0.0
  """Half-range (rad) of the initial robot yaw perturbation. Training-side
  only: a symmetric task otherwise lets PPO collapse into one of the two
  mirror-image solutions. Evaluation always uses the nominal (0) layout."""
  init_xy_range: float = 0.0
  """Half-range (m) of the initial robot xy perturbation (both axes)."""
  init_stool_dx_range: float = 0.0
  """Half-range (m) of the stool front-back offset, i.e. how deep the robot
  has to sit. Small values only (the forbidden-contact margin is thin)."""

  lean_back_term_enabled: bool = False
  """TRAINING-ONLY: terminate early when the torso is already falling back
  (pitch < lean_back_pitch_min while pitch rate < lean_back_rate_max).
  Default False so the acceptance evaluation is unchanged."""
  lean_back_pitch_min: float = 0.10
  lean_back_rate_max: float = -0.05
  penalty_gate_frames: int = 0
  """Control frames into PHASE_SIT before foot_slip / pelvis_yaw / foot_drift
  become active (0 = active from the first sit frame). 25 = 0.5 s, so the
  landing slide itself is not penalised."""
  arm_waist_action_scale: float = 0.0
  """Residual authority (rad per unit action) for shoulder / elbow / waist
  joints. 0 = keep the default 0.25. A smaller value (e.g. 0.1) keeps the
  policy from randomly swinging the arms into the forbidden contact surfaces;
  the reference pose already places them."""
  arm_action_scale: float = 0.0
  """Like ``arm_waist_action_scale`` but ONLY shoulder / elbow joints; the
  waist keeps the default 0.25 (from-scratch plan: arms 0.1-0.15 for tighter
  reference tracking / smaller soft-limit-crossing exploration, waist keeps
  its balance authority). 0 = off."""
  rise_locked: bool = False
  """Stage A (rise_a): once PHASE_RISE starts, never return to PHASE_SIT;
  sitting back down terminates the episode (rise_attempt_failed)."""
  upright_track_ref: bool = False
  """If True, the upright reward tracks the reference pitch instead of
  always preferring vertical (rise_a)."""
  ref_tracking_post_success_scale: float = 1.0
  """Multiplier on ref_tracking after success (rise_a: 0.25 -> weight 0.5)."""
  seated_snapshot_file: str = ""
  """Optional npz of real seated snapshots (model_399) used by the rise_a reset."""


VALID_STAGES = ("sit", "rise15", "rise_a", "full", "randomized")

CONTROL_DT = 0.02  # decimation 10 * physics dt 0.002


def _make_obs_terms(
  th: ThresholdsCfg, critic: bool = False, extras: bool = False
) -> dict[str, ObservationTermCfg]:
  terms: dict[str, ObservationTermCfg] = {
    "joint_pos": ObservationTermCfg(
      func=base_mdp.joint_pos_rel,
      params={"biased": True},
      noise=GaussianNoise(mean=0.0, std=0.005),
    ),
    "joint_vel": ObservationTermCfg(
      func=base_mdp.joint_vel_rel,
      noise=GaussianNoise(mean=0.0, std=0.5),
    ),
    "projected_gravity": ObservationTermCfg(
      func=base_mdp.projected_gravity,
      noise=GaussianNoise(mean=0.0, std=0.02),
    ),
    "base_ang_vel": ObservationTermCfg(
      func=smdp.base_ang_vel,
      noise=GaussianNoise(mean=0.0, std=0.05),
    ),
    "seat_rel_pos": ObservationTermCfg(func=smdp.seat_rel_pos),
    "left_foot_contact": ObservationTermCfg(func=smdp.left_foot_contact),
    "right_foot_contact": ObservationTermCfg(func=smdp.right_foot_contact),
    "seat_contact": ObservationTermCfg(func=smdp.seat_contact_obs),
    "seat_support": ObservationTermCfg(func=smdp.seat_support_frac),
    "ref_error": ObservationTermCfg(func=smdp.ref_error),
    "torso_tilt": ObservationTermCfg(func=smdp.torso_tilt),
    "base_height_rel": ObservationTermCfg(
      func=smdp.base_height_rel,
      params={"stand_height": th.stand_height},
    ),
    "phase_progress": ObservationTermCfg(
      func=smdp.phase_progress,
      params={
        "sit_hold_time": th.sit_hold_time,
        "stand_hold_time": th.stand_hold_time,
      },
    ),
    "actions": ObservationTermCfg(func=base_mdp.last_action),
  }
  if critic:
    terms["base_lin_vel"] = ObservationTermCfg(
      func=smdp.base_lin_vel,
      noise=GaussianNoise(mean=0.0, std=0.1),
    )
  if extras:
    # 2026-12-21 audit features (记录 review): the signed pitch is what the
    # lean-back cliff is about (unsigned torso_tilt is non-monotonic past 0);
    # the 4 s EMA trend exposes the slow drift to a memoryless MLP; the foot
    # load is the earliest unloading warning (seat_support was already
    # continuous). Centered/rescaled so 0.01-0.05 rad changes are O(1).
    terms["torso_pitch_margin"] = ObservationTermCfg(
      func=smdp.torso_pitch_margin,
      params={"center": 0.13, "scale": 0.10, "lo": -3.0, "hi": 6.0},
    )
    terms["pitch_ema_trend"] = ObservationTermCfg(
      func=smdp.pitch_ema_trend,
      params={"scale": 0.04, "clip": 5.0},
    )
    terms["left_foot_load"] = ObservationTermCfg(func=smdp.left_foot_load)
    terms["right_foot_load"] = ObservationTermCfg(func=smdp.right_foot_load)
    if critic:
      terms["time_since_seated"] = ObservationTermCfg(
        func=smdp.time_since_seated,
        params={"cap": 30.0, "scale": 15.0},
      )
  return terms


def make_sit_stand_env_cfg(
  stage: str = "randomized", play: bool = False, fist_assist: bool = False
) -> SitStandEnvCfg:
  """Build the Q1-SitStand-Stool-v0 environment configuration.

  ``fist_assist`` builds the separate switchable double-fist support trial
  (wrist-on-seat-top allowed during expected support phase; all other
  forbidden contacts kept; hip support counted separately).
  """
  if stage not in VALID_STAGES:
    raise ValueError(f"Unknown stage '{stage}', expected one of {VALID_STAGES}")

  stool = StoolCfg()
  mods = ModParamsCfg()
  th = ThresholdsCfg()
  ref = ReferenceCfg()
  if stage == "rise15":
    # Sit -> hold 15 s -> stand up.  The state machine reads sit_hold_time from
    # env.cfg.thresholds at runtime; set it here too because the training entry
    # constructs the env cfg directly with the CLI stage (apply_stage_defaults
    # is only called when the stage string is overridden later, e.g. in eval).
    th.sit_hold_time = 15.0
  elif stage == "rise_a":
    # Stage A curriculum: seated-init -> rise -> stand (10 s episodes).
    th.sit_hold_time = 0.5            # re-arm hold after a failed attempt
    th.max_tilt_rad = 0.80            # lean phase peaks at 0.56 rad
    th.stand_tilt_max = 0.20  # 2026-12-22 evening: paired trace check PASSED (62/64 -> 62/64, zero loss, median 0.064 / p95 0.117) — adopted per 记录 rule
    th.stand_height_tol = 0.031       # pz >= 0.389 m (standing ref pz 0.409, same 19mm slack as before)
    th.stand_foot_load_min = 0.30     # each foot >= 30% body weight
    ref.seated_local_x = 0.03
    ref.seated_pelvis_z = 0.2387
    ref.seated_hip_pitch = -1.6150
    ref.seated_knee = 1.7470
    ref.seated_ankle_pitch = -0.2520
    ref.arm_forward_rad = -0.30
    ref.ik_down_path = True
    ref.ik_rise_path = True
    ref.rise_time_s = 2.2
  elbow_cap = ElbowCapCfg()
  ankle_cap = AnkleCapCfg()
  target_cap = TargetCapCfg()
  balance_tracking = BalanceTrackingCfg()
  landing_gating = LandingGatingCfg()
  load_shaping = LoadShapingCfg()
  long_hold = LongHoldCfg()
  seated_drift = SeatedDriftCfg()
  landing_impact = LandingImpactCfg()
  seat_xy_margin = SeatXyMarginCfg()
  load_balance = LoadBalanceCfg()
  foot_drift = FootDriftCfg()
  wrist_clearance = WristClearanceCfg()
  leg_clearance = LegClearanceCfg()
  joint_soft_margin = JointSoftMarginCfg()
  w = weights_for_stage(stage)
  rand = randomization_for_stage(stage)
  if play:
    rand = RandomizationCfg()  # 回放/展示：固定布局，不随机化

  robot_cfg = get_q1_robot_cfg_mod(mods)
  stool_cfg = get_stool_entity_cfg(stool)

  # ------------------------------------------------------------------ sensors
  sitting_bodies = (
    "pelvis",
    ".*_hip_pitch_link",
    ".*_hip_roll_link",
    ".*_hip_yaw_link",
  )
  sensors: list[ContactSensorCfg] = [
    ContactSensorCfg(
      name="seat_contact",
      primary=ContactMatch(mode="body", pattern=sitting_bodies, entity="robot"),
      secondary=ContactMatch(mode="geom", pattern="seat_geom", entity="stool"),
      fields=("found", "dist"),
      reduce="none",
      num_slots=1,
    ),
    ContactSensorCfg(
      name="seat_support",
      primary=ContactMatch(mode="body", pattern=sitting_bodies, entity="robot"),
      secondary=ContactMatch(mode="geom", pattern="seat_geom", entity="stool"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    ),
    ContactSensorCfg(
      name="left_foot_contact",
      primary=ContactMatch(
        mode="geom", pattern=r"left_foot[1-5]_collision", entity="robot"
      ),
      secondary=ContactMatch(mode="geom", pattern="terrain"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
    ),
    ContactSensorCfg(
      name="right_foot_contact",
      primary=ContactMatch(
        mode="geom", pattern=r"right_foot[1-5]_collision", entity="robot"
      ),
      secondary=ContactMatch(mode="geom", pattern="terrain"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
    ),
    # Net (summed) upward normal force per foot. The ``*_foot_contact``
    # sensors above use reduce="none", num_slots=1, i.e. they report ONE
    # arbitrary contact point's force, which was measured at 0-3 N while the
    # real per-foot load was 84 N (standing). Use these for any force-based
    # logic; keep the ``*_foot_contact`` sensors for found / contact counts.
    ContactSensorCfg(
      name="left_foot_support",
      primary=ContactMatch(
        mode="geom", pattern=r"left_foot[1-5]_collision", entity="robot"
      ),
      secondary=ContactMatch(mode="geom", pattern="terrain"),
      fields=("force",),
      reduce="netforce",
      num_slots=1,
    ),
    ContactSensorCfg(
      name="right_foot_support",
      primary=ContactMatch(
        mode="geom", pattern=r"right_foot[1-5]_collision", entity="robot"
      ),
      secondary=ContactMatch(mode="geom", pattern="terrain"),
      fields=("force",),
      reduce="netforce",
      num_slots=1,
    ),
  ]
  # One sensor per (group x stool geom):
  #  - torso group = subtree of waist_roll_link (waist + torso + head + arms)
  #  - leg group   = subtree of left/right knee links (knee + ankle + foot)
  #  - any group   = subtree of pelvis (whole robot) -> initial collision filter
  # In the fist-assist trial, the torso group excludes the two wrist_yaw_link
  # bodies (handled by dedicated sensors below); everything else is unchanged.
  upper_without_wrist = (
    "waist_roll_link",
    "torso_link",
    "head_link",
    r".*shoulder_.*_link",
    r".*elbow_link",
  )
  for stool_geom in smdp.STOOL_GEOM_NAMES:
    for group, pattern in (
      ("forbidden_torso_contact", "waist_roll_link"),
      ("forbidden_leg_contact", r".*_knee_link"),
      ("robot_stool_contact", "pelvis"),
    ):
      if group == "forbidden_torso_contact" and fist_assist:
        primary = ContactMatch(
          mode="body", pattern=upper_without_wrist, entity="robot"
        )
      else:
        primary = ContactMatch(mode="subtree", pattern=pattern, entity="robot")
      sensors.append(
        ContactSensorCfg(
          name=f"{group}__{stool_geom}",
          primary=primary,
          secondary=ContactMatch(mode="geom", pattern=stool_geom, entity="stool"),
          fields=("found",),
          reduce="none",
          num_slots=1,
        )
      )
  if fist_assist:
    # Wrist (fist) support on the seat top surface, per side. The netforce z
    # component gives the upward support force on the robot (as seat_support).
    for side in ("left", "right"):
      sensors.append(
        ContactSensorCfg(
          name=f"{side}_fist_support",
          primary=ContactMatch(
            mode="body", pattern=f"{side}_wrist_yaw_link", entity="robot"
          ),
          secondary=ContactMatch(mode="geom", pattern="seat_geom", entity="stool"),
          fields=("found", "force"),
          reduce="netforce",
          num_slots=1,
        )
      )
    # Wrist contact with stool legs stays forbidden in the trial.
    for stool_geom in smdp.STOOL_GEOM_NAMES:
      if stool_geom == "seat_geom":
        continue
      sensors.append(
        ContactSensorCfg(
          name=f"forbidden_wrist_contact__{stool_geom}",
          primary=ContactMatch(
            mode="body", pattern=r".*wrist_yaw_link", entity="robot"
          ),
          secondary=ContactMatch(mode="geom", pattern=stool_geom, entity="stool"),
          fields=("found",),
          reduce="none",
          num_slots=1,
        )
      )
  sensors = tuple(sensors)

  # --------------------------------------------------------------- observations
  observations = {
    "actor": ObservationGroupCfg(
      terms=_make_obs_terms(th, critic=False),
      concatenate_terms=True,
      enable_corruption=not play,
    ),
    "critic": ObservationGroupCfg(
      terms=_make_obs_terms(th, critic=True),
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }
  if stage == "rise_a":
    for group in observations.values():
      group.terms["rise_u"] = ObservationTermCfg(func=smdp.rise_u, params={})
  if stage == "rise15":
    # Keep the actor's phase_progress feature at its trained 1.0 s saturation
    # (the resumed sit policy expects sit_frames/hold saturated after 1 s).
    for group in observations.values():
      if "phase_progress" in group.terms:
        group.terms["phase_progress"].params["sit_hold_time"] = 1.0

  # --------------------------------------------------------------- actions
  # q_target = reference_joint_pos(time, phase) + scale * action
  actions = {
    "joint_pos": ReferenceJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=Q1_ACTION_SCALE,
      elbow_cap_enabled=elbow_cap.enabled,
      elbow_soft_upper_margin=elbow_cap.soft_upper_margin,
      elbow_cap_k_below_u=elbow_cap.k_below_u,
      target_cap_enabled=target_cap.enabled,
      target_cap_margin=target_cap.soft_margin,
    ),
  }

  # --------------------------------------------------------------- events
  events = {
    "reset_sit_stand": EventTermCfg(
      mode="reset",
      func=smdp.reset_sit_stand,
      params={
        "stand_height": th.stand_height,
        "stool_x": stool.pos_x,
        "stool_y": stool.pos_y,
        "stool_yaw": stool.yaw,
        "seat_height": stool.seat_height,
        "stool_dx": rand.stool_dx,
        "stool_dy": rand.stool_dy,
        "stool_z": rand.stool_z,
        "robot_yaw": rand.robot_yaw,
        "robot_xy": rand.robot_xy,
        "filter_initial_contacts": True,
        "max_resample": 8,
        "init_seated": stage == "rise_a",
        "seated_q_noise": rand.seated_q_noise,
        "seated_qd_noise": rand.seated_qd_noise,
        "seated_snapshot_file": (
          "logs/stage1a/seated_snapshots_m399.npz" if stage == "rise_a" else ""
        ),
        "stand_snapshot_file": (
          "logs/stage1a/stand_snapshots_r6.npz" if stage == "rise_a" else ""
        ),
        "stand_snapshot_frac": 0.7 if stage == "rise_a" else 0.0,
        "stand_q_noise": 0.02,
        "stand_qd_noise": 0.05,
      },
    ),
    # Compatibility no-op: the phase machine is advanced lazily and exactly
    # once per control step via compute_metrics() (guarded by
    # common_step_counter), not as a post-reset step event.
    "update_phase_state": EventTermCfg(
      mode="step",
      func=smdp.update_phase_state,
      params={},
    ),
    "seat_friction": EventTermCfg(
      mode="reset",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("stool", geom_names="seat_geom"),
        "operation": "abs",
        "ranges": rand.seat_friction,
        "shared_random": False,
      },
    ),
  }

  hold_sit_frames = int(round(th.sit_hold_time / CONTROL_DT))
  hold_stand_frames = int(round(th.stand_hold_time / CONTROL_DT))
  stop_after_achieved = stage != "sit"
  require_sit_ok = stage == "sit"
  backward_until_sit = False

  # --------------------------------------------------------------- rewards
  rewards = {
    "ref_tracking": RewardTermCfg(
      func=smdp.ref_tracking,
      weight=w.ref_tracking,
      params={
        "balance_aware": balance_tracking.enabled,
        "g_clip_denom": balance_tracking.g_clip_denom,
        "speed_sigma": balance_tracking.speed_sigma,
        "tilt_sigma": balance_tracking.tilt_sigma,
        "w_speed": balance_tracking.w_speed,
        "w_feet": balance_tracking.w_feet,
        "w_tilt": balance_tracking.w_tilt,
        "max_suppress": balance_tracking.max_suppress,
        "landing_gating": landing_gating.enabled,
        "landing_down_start": landing_gating.down_start,
        "landing_place_threshold": landing_gating.place_threshold,
        "landing_place_width": landing_gating.place_width,
        "landing_load_threshold": landing_gating.load_threshold,
        "landing_max_suppress": landing_gating.max_suppress,
        "landing_penetration_max": th.max_seat_penetration,
        "landing_tilt_max": th.sit_tilt_max,
      },
    ),
    "upright_torso": RewardTermCfg(
      func=smdp.upright_torso,
      weight=w.upright,
      params={"std": th.upright_std, "track_ref": stage == "rise_a"},
    ),
    "both_feet": RewardTermCfg(
      func=smdp.both_feet_grounded, weight=w.feet_both, params={}
    ),
    "seat_support": RewardTermCfg(
      func=smdp.seat_support_reward,
      weight=w.seat_support,
      params={
        "stop_after_achieved": stop_after_achieved,
        "require_sit_ok": require_sit_ok,
      },
    ),
    "load_dense": RewardTermCfg(
      func=smdp.load_dense_reward,
      weight=w.load_dense,
      params={
        "load_scale": load_shaping.load_scale,
        "place_threshold": load_shaping.place_threshold,
        "place_width": load_shaping.place_width,
        "down_start": load_shaping.down_start,
        "max_penetration": th.max_seat_penetration,
        "sit_tilt_max": th.sit_tilt_max,
        "stop_after_achieved": stop_after_achieved,
      },
    ),
    "load_deficit": RewardTermCfg(
      func=smdp.load_deficit_penalty,
      weight=w.load_deficit,
      params={
        "target": load_shaping.deficit_target,
        "down_start": load_shaping.deficit_down_start,
        "stop_after_achieved": stop_after_achieved,
      },
    ),
    "sit_progress": RewardTermCfg(
      func=smdp.sit_progress_reward,
      weight=w.sit_progress,
      params={
        "hold_frames": hold_sit_frames,
        "stop_after_achieved": stop_after_achieved,
      },
    ),
    "long_sit_progress": RewardTermCfg(
      func=smdp.long_sit_progress_reward,
      weight=w.long_sit_progress,
      params={
        "target_frames": int(round(long_hold.target_s / CONTROL_DT)),
        "stop_after_achieved": stop_after_achieved,
      },
    ),
    "rise_prep": RewardTermCfg(
      func=smdp.rise_prep_reward, weight=w.rise_prep, params={}
    ),
    "rise_progress": RewardTermCfg(
      func=smdp.rise_progress_reward, weight=w.rise_progress, params={}
    ),
    "final_stand": RewardTermCfg(
      func=smdp.final_stand_reward,
      weight=w.final_stand,
      params={"hold_frames": hold_stand_frames},
    ),
    "success": RewardTermCfg(func=smdp.success_once, weight=w.success, params={}),
    "stand_hold": RewardTermCfg(func=smdp.stand_hold_reward, weight=w.stand_hold, params={}),
    # 记录 2026-12-23: post-stand pelvis drift penalty (deadzone 3 cm,
    # -1.0/step @5 cm, -4.5/step @12 cm, cap -5.0) + failure termination
    # penalty -250 (kills the die-and-re-earn-208 loop). Fixed weights,
    # intentionally NOT routed through RewardWeightsCfg.
    "stand_drift": RewardTermCfg(
      func=smdp.stand_drift_penalty,
      weight=1.0,
      params={"deadzone": 0.03, "scale": 50.0, "max_penalty": 5.0},
    ),
    "termination_penalty": RewardTermCfg(
      func=smdp.termination_penalty_flag, weight=-250.0, params={}
    ),
    # rise13: waiting-period discipline. Zero unless wait_go_enabled
    # (runtime guard inside the function). Grace 0.5 s covers the spawn
    # contact flicker.
    "early_seat_leave": RewardTermCfg(
      func=smdp.early_seat_leave_penalty,
      weight=-2.0,
      params={"grace_s": 0.5, "support_min": 0.05},
    ),
    "backward_pitch_angvel": RewardTermCfg(
      func=smdp.backward_pitch_angvel_penalty,
      weight=w.backward_pitch_angvel,
      params={
        "active_until_sit_achieved": backward_until_sit,
        "active_after_sit_achieved": False,
        "active_only_after_sit_achieved": False,
      },
    ),
    "foot_unload": RewardTermCfg(
      func=smdp.foot_unload_penalty,
      weight=w.foot_unload,
      params={
        "min_load_frac": load_shaping.foot_unload_min_frac,
        "active_only_after_sit_achieved": True,
      },
    ),
    "seated_drift": RewardTermCfg(
      func=smdp.seated_drift_penalty,
      weight=w.seated_drift,
      params={
        "pelvis_speed_scale": seated_drift.pelvis_speed_scale,
        "pitch_rate_scale": seated_drift.pitch_rate_scale,
        "active_only_in_sit": seated_drift.active_only_in_sit,
        "active_only_after_sit_achieved": seated_drift.active_only_after_sit_achieved,
        "max_penalty": seated_drift.max_penalty,
      },
    ),
    "landing_impact": RewardTermCfg(
      func=smdp.landing_impact_penalty,
      weight=w.landing_impact,
      params={
        "max_support": landing_impact.max_support,
        "max_down_speed": landing_impact.max_down_speed,
        "active_only_before_sit": landing_impact.active_only_before_sit,
        "max_penalty": landing_impact.max_penalty,
      },
    ),
    "seat_xy_margin": RewardTermCfg(
      func=smdp.seat_xy_margin_penalty,
      weight=w.seat_xy_margin,
      params={
        "margin": seat_xy_margin.margin,
        "scale": seat_xy_margin.scale,
        "active_only_in_sit": seat_xy_margin.active_only_in_sit,
        "max_penalty": seat_xy_margin.max_penalty,
      },
    ),
    "seat_load_band": RewardTermCfg(
      func=smdp.seat_load_band_penalty,
      weight=w.seat_load_band,
      params={
        "low": load_balance.low,
        "high": load_balance.high,
        "scale": load_balance.band_scale,
        "active_only_in_sit": load_balance.active_only_in_sit,
        "max_penalty": load_balance.max_penalty,
      },
    ),
    "foot_lr_imbalance": RewardTermCfg(
      func=smdp.foot_lr_imbalance_penalty,
      weight=w.foot_lr_imbalance,
      params={
        "deadzone": load_balance.lr_deadzone,
        "scale": load_balance.lr_scale,
        "active_only_in_sit": load_balance.active_only_in_sit,
        "max_penalty": load_balance.max_penalty,
      },
    ),
    "foot_drift": RewardTermCfg(
      func=smdp.foot_drift_penalty,
      weight=w.foot_drift,
      params={
        "deadzone": foot_drift.deadzone,
        "scale": foot_drift.scale,
        "active_only_in_sit": foot_drift.active_only_in_sit,
        "max_penalty": foot_drift.max_penalty,
      },
    ),
    "torso_pitch_floor": RewardTermCfg(
      func=smdp.torso_pitch_floor_penalty,
      weight=w.torso_pitch_floor,
      params={
        "floor": foot_drift.pitch_floor,
        "scale": foot_drift.pitch_floor_scale,
        "active_only_in_sit": foot_drift.pitch_floor_active_only_in_sit,
        "max_penalty": foot_drift.max_penalty,
      },
    ),
    "wrist_seat_clearance": RewardTermCfg(
      func=smdp.wrist_seat_clearance_penalty,
      weight=w.wrist_seat_clearance,
      params={
        "d0": wrist_clearance.d0,
        "min_sit_frames": wrist_clearance.min_sit_frames,
        "active_only_in_sit": wrist_clearance.active_only_in_sit,
        "max_penalty": wrist_clearance.max_penalty,
      },
    ),
    "leg_seat_clearance": RewardTermCfg(
      func=smdp.leg_seat_clearance_penalty,
      weight=w.leg_seat_clearance,
      params={
        "d0": leg_clearance.d0,
        "max_penalty": leg_clearance.max_penalty,
        "shin_radius": leg_clearance.shin_radius,
      },
    ),
    "foot_slip": RewardTermCfg(
      func=smdp.foot_slip_penalty,
      weight=w.foot_slip,
      params={
        "speed_scale": foot_drift.slip_speed_scale,
        "max_penalty": foot_drift.max_penalty,
      },
    ),
    "pelvis_yaw": RewardTermCfg(
      func=smdp.pelvis_yaw_penalty,
      weight=w.pelvis_yaw,
      params={
        "deadzone": foot_drift.yaw_deadzone,
        "scale": foot_drift.yaw_scale,
        "active_only_in_sit": foot_drift.yaw_active_only_in_sit,
        "max_penalty": foot_drift.max_penalty,
      },
    ),
    "joint_vel_l2": RewardTermCfg(
      func=base_mdp.joint_vel_l2,
      weight=w.joint_vel_l2,
      params={"asset_cfg": SceneEntityCfg("robot")},
    ),
    "action_rate_l2": RewardTermCfg(
      func=base_mdp.action_rate_l2, weight=w.action_rate_l2, params={}
    ),
    "joint_limit": RewardTermCfg(
      func=base_mdp.joint_pos_limits,
      weight=w.joint_limit,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "joint_soft_margin": RewardTermCfg(
      func=smdp.joint_soft_margin_penalty,
      weight=w.joint_soft_margin,
      params={
        "margin": joint_soft_margin.margin,
        "max_penalty": joint_soft_margin.max_penalty,
      },
    ),
    "forbidden_contact": RewardTermCfg(
      func=smdp.forbidden_contact_penalty, weight=w.forbidden_contact, params={}
    ),
    "foot_lift": RewardTermCfg(
      func=smdp.foot_lift_penalty, weight=w.foot_lift, params={}
    ),
    "seat_penetration": RewardTermCfg(
      func=smdp.seat_penetration_penalty,
      weight=w.seat_penetration,
      params={"tolerance": th.seat_penetration_tol},
    ),
    "excessive_joint_vel": RewardTermCfg(
      func=smdp.excessive_joint_velocity,
      weight=w.excessive_joint_vel,
      params={"max_velocity": th.max_joint_velocity},
    ),
  }

  # --------------------------------------------------------------- terminations
  terminations = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    "tilt_exceeded": TerminationTermCfg(
      func=smdp.tilt_exceeded, params={"max_tilt_rad": th.max_tilt_rad}
    ),
    "base_height_too_low": TerminationTermCfg(
      func=smdp.base_height_too_low, params={"min_height": th.min_pelvis_height}
    ),
    "forbidden_torso_contact": TerminationTermCfg(
      func=smdp.forbidden_contact,
      params={"sensor_name": "forbidden_torso_contact"},
    ),
    "forbidden_leg_contact": TerminationTermCfg(
      func=smdp.forbidden_contact,
      params={"sensor_name": "forbidden_leg_contact"},
    ),
    "joint_soft_limit": TerminationTermCfg(
      func=smdp.joint_soft_limit_exceeded, params={}
    ),
    "nonfinite": TerminationTermCfg(func=smdp.nonfinite_state, params={}),
    "seat_penetration": TerminationTermCfg(
      func=smdp.seat_penetration_exceeded,
      params={"max_penetration": th.max_seat_penetration},
    ),
    "lean_back_warning": TerminationTermCfg(
      func=smdp.lean_back_warning,
      params={"pitch_min": 0.10, "rate_max": -0.05, "enabled": False},
    ),
    "rise_attempt_failed": TerminationTermCfg(func=smdp.rise_attempt_failed, params={}),
  }

  episode_length_s = 10.0 if stage == "rise_a" else (30.0 if play else 15.0)

  return SitStandEnvCfg(
    decimation=10,  # 0.02 s control period at 0.002 s physics step (50 Hz)
    stage=stage,
    support_reward_require_sit_ok=require_sit_ok,
    backward_penalty_until_sit_achieved=backward_until_sit,
    fist_assist_enabled=fist_assist,
    elbow_cap=elbow_cap,
    ankle_cap=ankle_cap,
    target_cap=target_cap,
    balance_tracking=balance_tracking,
    landing_gating=landing_gating,
    load_shaping=load_shaping,
    long_hold=long_hold,
    seated_drift=seated_drift,
    landing_impact=landing_impact,
    seat_xy_margin=seat_xy_margin,
    load_balance=load_balance,
    foot_drift=foot_drift,
    wrist_clearance=wrist_clearance,
    leg_clearance=leg_clearance,
    rise_locked=(stage == "rise_a"),
    upright_track_ref=(stage == "rise_a"),
    ref_tracking_post_success_scale=1.0,  # 2026-12-22 记录: full ref_tracking weight in STAND_FINAL
    obs_extras=(stage == "rise_a"),
    stool=stool,
    mods=mods,
    rand=rand,
    thresholds=th,
    reference=ref,
    reward_weights=w,
    scale_rewards_by_dt=False,
    scene=SceneCfg(
      num_envs=1,
      env_spacing=2.0,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot_cfg, "stool": stool_cfg},
      sensors=sensors,
    ),
    observations=observations,
    actions=actions,
    commands={},
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link",
      distance=2.6,
      fovy=45.0,
      elevation=-12.0,
      azimuth=145.0,
    ),
    sim=SimulationCfg(
      nconmax=200,
      njmax=400,
      contact_sensor_maxmatch=200,
      mujoco=MujocoCfg(
        timestep=0.002,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=200,
      ),
    ),
    episode_length_s=episode_length_s,
  )


def make_sit_stand_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO runner config for Q1-SitStand-Stool-v0 (independent experiment name)."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.3,  # residual around reference pose: 0.25-0.4 suggested
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="q1_sit_stand_stool",
    save_interval=100,
    num_steps_per_env=48,
    max_iterations=2000,
    logger="tensorboard",
    upload_model=False,
  )


_WEIGHT_FIELD_BY_TERM = {
  "ref_tracking": "ref_tracking",
  "upright_torso": "upright",
  "both_feet": "feet_both",
  "seat_support": "seat_support",
  "load_dense": "load_dense",
  "load_deficit": "load_deficit",
  "sit_progress": "sit_progress",
  "long_sit_progress": "long_sit_progress",
  "seated_drift": "seated_drift",
  "landing_impact": "landing_impact",
  "seat_xy_margin": "seat_xy_margin",
  "rise_prep": "rise_prep",
  "rise_progress": "rise_progress",
  "final_stand": "final_stand",
  "success": "success",
  "stand_hold": "stand_hold",
  "backward_pitch_angvel": "backward_pitch_angvel",
  "foot_unload": "foot_unload",
  "seat_load_band": "seat_load_band",
  "foot_lr_imbalance": "foot_lr_imbalance",
  "foot_drift": "foot_drift",
  "foot_slip": "foot_slip",
  "pelvis_yaw": "pelvis_yaw",
  "torso_pitch_floor": "torso_pitch_floor",
  "wrist_seat_clearance": "wrist_seat_clearance",
  "leg_seat_clearance": "leg_seat_clearance",
  "joint_soft_margin": "joint_soft_margin",
  "joint_vel_l2": "joint_vel_l2",
  "action_rate_l2": "action_rate_l2",
  "joint_limit": "joint_limit",
  "forbidden_contact": "forbidden_contact",
  "foot_lift": "foot_lift",
  "seat_penetration": "seat_penetration",
  "excessive_joint_vel": "excessive_joint_vel",
}


def sync_reward_weights(cfg: SitStandEnvCfg) -> SitStandEnvCfg:
  """Push ``cfg.reward_weights`` into every reward term's weight (+ stage flags).

  Call after CLI overrides of ``--env.reward_weights.*`` so overrides (e.g.
  the trial-B ``backward_pitch_angvel`` penalty) actually reach the terms.
  """
  w = cfg.reward_weights
  for term, field_name in _WEIGHT_FIELD_BY_TERM.items():
    if term in cfg.rewards:
      cfg.rewards[term].weight = getattr(w, field_name)
  stop_after = cfg.stage != "sit"
  stop_on_go = bool(getattr(cfg, "sit_rewards_stop_on_go", False))
  for term in ("seat_support", "load_dense", "load_deficit", "sit_progress", "long_sit_progress"):
    if term in cfg.rewards:
      cfg.rewards[term].params["stop_after_achieved"] = stop_after and (not stop_on_go)
      if stop_on_go:
        cfg.rewards[term].params["stop_after_go"] = True
  if "seat_support" in cfg.rewards:
    cfg.rewards["seat_support"].params["require_sit_ok"] = bool(
      cfg.support_reward_require_sit_ok
    )
  if "upright_torso" in cfg.rewards:
    cfg.rewards["upright_torso"].params["track_ref"] = bool(
      getattr(cfg, "upright_track_ref", False)
    )
  if "backward_pitch_angvel" in cfg.rewards:
    cfg.rewards["backward_pitch_angvel"].params["active_until_sit_achieved"] = bool(
      cfg.backward_penalty_until_sit_achieved
    )
    cfg.rewards["backward_pitch_angvel"].params["active_after_sit_achieved"] = bool(
      cfg.backward_penalty_after_sit_achieved
    )
    cfg.rewards["backward_pitch_angvel"].params["active_only_after_sit_achieved"] = bool(
      cfg.backward_penalty_only_after_sit_achieved
    )
  if "foot_unload" in cfg.rewards:
    cfg.rewards["foot_unload"].params["min_load_frac"] = float(
      cfg.load_shaping.foot_unload_min_frac
    )
    cfg.rewards["foot_unload"].params["active_only_after_sit_achieved"] = bool(
      cfg.foot_unload_only_after_sit_achieved
    )
  if "seated_drift" in cfg.rewards:
    sd = cfg.seated_drift
    cfg.rewards["seated_drift"].params.update(
      pelvis_speed_scale=float(sd.pelvis_speed_scale),
      pitch_rate_scale=float(sd.pitch_rate_scale),
      active_only_in_sit=bool(sd.active_only_in_sit),
      active_only_after_sit_achieved=bool(sd.active_only_after_sit_achieved),
      max_penalty=float(sd.max_penalty),
    )
  if "landing_impact" in cfg.rewards:
    li = cfg.landing_impact
    cfg.rewards["landing_impact"].params.update(
      max_support=float(li.max_support),
      max_down_speed=float(li.max_down_speed),
      active_only_before_sit=bool(li.active_only_before_sit),
      max_penalty=float(li.max_penalty),
    )
  if "seat_xy_margin" in cfg.rewards:
    sm = cfg.seat_xy_margin
    cfg.rewards["seat_xy_margin"].params.update(
      margin=float(sm.margin),
      scale=float(sm.scale),
      active_only_in_sit=bool(sm.active_only_in_sit),
      max_penalty=float(sm.max_penalty),
    )
  if "long_sit_progress" in cfg.rewards:
    cfg.rewards["long_sit_progress"].params["target_frames"] = int(
      round(float(cfg.long_hold.target_s) / CONTROL_DT)
    )
  # Balance-quality tracking params + elbow cap settings (synced after CLI).
  bt = cfg.balance_tracking
  lg = cfg.landing_gating
  if "ref_tracking" in cfg.rewards:
    cfg.rewards["ref_tracking"].params.update(
      balance_aware=bool(bt.enabled),
      g_clip_denom=float(bt.g_clip_denom),
      speed_sigma=float(bt.speed_sigma),
      tilt_sigma=float(bt.tilt_sigma),
      w_speed=float(bt.w_speed),
      w_feet=float(bt.w_feet),
      w_tilt=float(bt.w_tilt),
      max_suppress=float(bt.max_suppress),
      landing_gating=bool(lg.enabled),
      landing_down_start=float(lg.down_start),
      landing_place_threshold=float(lg.place_threshold),
      landing_place_width=float(lg.place_width),
      landing_load_threshold=float(lg.load_threshold),
      landing_max_suppress=float(lg.max_suppress),
      landing_penetration_max=float(cfg.thresholds.max_seat_penetration),
      landing_tilt_max=float(cfg.thresholds.sit_tilt_max),
    )
  ls = cfg.load_shaping
  if "load_dense" in cfg.rewards:
    cfg.rewards["load_dense"].params.update(
      load_scale=float(ls.load_scale),
      place_threshold=float(ls.place_threshold),
      place_width=float(ls.place_width),
      down_start=float(ls.down_start),
      max_penetration=float(cfg.thresholds.max_seat_penetration),
      sit_tilt_max=float(cfg.thresholds.sit_tilt_max),
    )
  if "load_deficit" in cfg.rewards:
    cfg.rewards["load_deficit"].params.update(
      target=float(ls.deficit_target),
      down_start=float(ls.deficit_down_start),
    )
  if "seat_load_band" in cfg.rewards:
    lb = cfg.load_balance
    cfg.rewards["seat_load_band"].params.update(
      low=float(lb.low),
      high=float(lb.high),
      scale=float(lb.band_scale),
      active_only_in_sit=bool(lb.active_only_in_sit),
      max_penalty=float(lb.max_penalty),
    )
  if "foot_lr_imbalance" in cfg.rewards:
    lb = cfg.load_balance
    cfg.rewards["foot_lr_imbalance"].params.update(
      deadzone=float(lb.lr_deadzone),
      scale=float(lb.lr_scale),
      active_only_in_sit=bool(lb.active_only_in_sit),
      max_penalty=float(lb.max_penalty),
    )
  if "lean_back_warning" in cfg.terminations:
    cfg.terminations["lean_back_warning"].params.update(
      pitch_min=float(cfg.lean_back_pitch_min),
      rate_max=float(cfg.lean_back_rate_max),
      enabled=bool(cfg.lean_back_term_enabled),
    )
  gate = int(cfg.penalty_gate_frames)
  for term in ("foot_slip", "pelvis_yaw", "foot_drift"):
    if term in cfg.rewards:
      cfg.rewards[term].params["min_phase_frames"] = gate
  if "foot_drift" in cfg.rewards:
    fd = cfg.foot_drift
    cfg.rewards["foot_drift"].params.update(
      deadzone=float(fd.deadzone),
      scale=float(fd.scale),
      active_only_in_sit=bool(fd.active_only_in_sit),
      max_penalty=float(fd.max_penalty),
    )
  if "foot_slip" in cfg.rewards:
    fd = cfg.foot_drift
    cfg.rewards["foot_slip"].params.update(
      speed_scale=float(fd.slip_speed_scale),
      max_penalty=float(fd.max_penalty),
    )
  if "torso_pitch_floor" in cfg.rewards:
    fd = cfg.foot_drift
    cfg.rewards["torso_pitch_floor"].params.update(
      floor=float(fd.pitch_floor),
      scale=float(fd.pitch_floor_scale),
      active_only_in_sit=bool(fd.pitch_floor_active_only_in_sit),
      max_penalty=float(fd.max_penalty),
    )
  if "wrist_seat_clearance" in cfg.rewards:
    wc = cfg.wrist_clearance
    cfg.rewards["wrist_seat_clearance"].params.update(
      d0=float(wc.d0),
      min_sit_frames=int(wc.min_sit_frames),
      active_only_in_sit=bool(wc.active_only_in_sit),
      max_penalty=float(wc.max_penalty),
    )
  if "leg_seat_clearance" in cfg.rewards:
    lc = cfg.leg_clearance
    cfg.rewards["leg_seat_clearance"].params.update(
      d0=float(lc.d0),
      max_penalty=float(lc.max_penalty),
      shin_radius=float(lc.shin_radius),
    )
  if "joint_soft_margin" in cfg.rewards:
    jsm = cfg.joint_soft_margin
    cfg.rewards["joint_soft_margin"].params.update(
      margin=float(jsm.margin),
      max_penalty=float(jsm.max_penalty),
    )
  if "pelvis_yaw" in cfg.rewards:
    fd = cfg.foot_drift
    cfg.rewards["pelvis_yaw"].params.update(
      deadzone=float(fd.yaw_deadzone),
      scale=float(fd.yaw_scale),
      active_only_in_sit=bool(fd.yaw_active_only_in_sit),
      max_penalty=float(fd.max_penalty),
    )
  ec = cfg.elbow_cap
  ac = cfg.ankle_cap
  if "joint_pos" in cfg.actions:
    act = cfg.actions["joint_pos"]
    if hasattr(act, "elbow_cap_enabled"):
      act.elbow_cap_enabled = bool(ec.enabled)
      act.elbow_soft_upper_margin = float(ec.soft_upper_margin)
      act.elbow_cap_k_below_u = float(ec.k_below_u)
    if hasattr(act, "ankle_cap_enabled"):
      act.ankle_cap_enabled = bool(ac.enabled)
      act.ankle_soft_margin = float(ac.soft_margin)
      act.ankle_cap_k = float(ac.k_inside)
    tc = cfg.target_cap
    if hasattr(act, "target_cap_enabled"):
      act.target_cap_enabled = bool(tc.enabled)
      act.target_cap_margin = float(tc.soft_margin)
  if getattr(cfg, "stage", "") == "rise_a" and getattr(
    cfg, "stand_final_bias_enabled", True
  ):
    # 2026-12-22 实验结论: static gravity-compensation bias baked into
    # the STAND_FINAL reference table (residual-equivalent, deployment-legal).
    # Canonical values = per-joint median of clamped static settle comps over
    # the 128-entry stand pool, magnitude-capped (hip 0.5 / knee 0.35 /
    # ankle 0.12 so the ankle static margin stays >= 0.19 rad).
    cfg.stand_final_ref_bias = {
      "left_hip_pitch_joint": 0.5,
      "right_hip_pitch_joint": 0.5,
      "left_knee_joint": -0.35,
      "right_knee_joint": -0.35,
      "left_ankle_pitch_joint": 0.12,
      "right_ankle_pitch_joint": 0.12,
    }
    cfg.stand_final_bias_blend_s = 0.25
  return cfg


def sync_action_scale(cfg: SitStandEnvCfg) -> SitStandEnvCfg:
  """Apply ``arm_waist_action_scale`` / ``arm_action_scale`` to residual scales.

  ``arm_waist_action_scale`` (legacy) sets shoulder + elbow + waist;
  ``arm_action_scale`` only shoulder + elbow and leaves the waist at the
  default 0.25. Both default 0.0 = no change.
  """
  s_arm_waist = float(cfg.arm_waist_action_scale)
  s_arm = float(cfg.arm_action_scale)
  if s_arm_waist <= 0.0 and s_arm <= 0.0:
    return cfg
  act = cfg.actions.get("joint_pos")
  if act is None:
    return cfg
  scale = dict(act.scale)
  for key in list(scale.keys()):
    if "shoulder" in key or "elbow" in key:
      if s_arm > 0.0:
        scale[key] = s_arm
      elif s_arm_waist > 0.0:
        scale[key] = s_arm_waist
    elif key.startswith("waist") and s_arm_waist > 0.0:
      scale[key] = s_arm_waist
  act.scale = scale
  return cfg


def sync_obs_extras(cfg: SitStandEnvCfg) -> SitStandEnvCfg:
  """Rebuild actor/critic observation term dicts with the extras enabled.

  Must run AFTER CLI parsing / env.yaml restore (the terms are built before
  overrides are known) and BEFORE the env is constructed. When
  ``cfg.obs_extras`` is False the default 90/93-dim layout is left untouched
  so old checkpoints remain evaluable.
  """
  if not bool(getattr(cfg, "obs_extras", False)):
    return cfg
  for name, critic in (("actor", False), ("critic", True)):
    group = cfg.observations.get(name)
    if group is None:
      continue
    group.terms = _make_obs_terms(cfg.thresholds, critic=critic, extras=True)
    if getattr(cfg, "stage", "") == "rise_a":
      group.terms["rise_u"] = ObservationTermCfg(func=smdp.rise_u, params={})
    if bool(getattr(cfg, "wait_go_enabled", False)):
      # rise13: release signal; appended AFTER rise_u so it is the LAST
      # obs column (hot-start expansion zero-pads the last columns).
      group.terms["go_signal"] = ObservationTermCfg(func=smdp.go_signal, params={})
    if getattr(cfg, "stage", "") == "rise15" and "phase_progress" in group.terms:
      # Keep the trained 1.0 s saturation of the phase_progress feature even
      # though the state machine waits 15 s before allowing the rise.
      group.terms["phase_progress"].params["sit_hold_time"] = 1.0
  return cfg


def sync_randomization(cfg: SitStandEnvCfg) -> SitStandEnvCfg:
  """Rebuild ``cfg.rand`` from the stage defaults plus the training-only
  initial-perturbation overrides, and push it into the reset event params.

  ``apply_stage_defaults`` resets ``cfg.rand`` to the stage defaults, so a CLI
  override on ``cfg.rand.*`` would never reach the events. The ``init_*_range``
  fields are the supported way to add initial perturbation: they survive the
  stage rebuild and are applied here. Evaluation never sets them, so the
  acceptance environment stays nominal.
  """
  base = randomization_for_stage(cfg.stage)

  def _rng(half: float, default: tuple[float, float]) -> tuple[float, float]:
    h = float(half)
    return (-h, h) if h > 0.0 else default

  cfg.rand = RandomizationCfg(
    stool_dx=_rng(cfg.init_stool_dx_range, base.stool_dx),
    stool_dy=base.stool_dy,
    stool_z=base.stool_z,
    robot_yaw=_rng(cfg.init_yaw_range, base.robot_yaw),
    robot_xy=_rng(cfg.init_xy_range, base.robot_xy),
    seat_friction=base.seat_friction,
    seated_q_noise=base.seated_q_noise,
    seated_qd_noise=base.seated_qd_noise,
  )
  reset = cfg.events.get("reset_sit_stand")
  if reset is not None:
    reset.params.update(
      stool_dx=cfg.rand.stool_dx,
      stool_dy=cfg.rand.stool_dy,
      stool_z=cfg.rand.stool_z,
      robot_yaw=cfg.rand.robot_yaw,
      robot_xy=cfg.rand.robot_xy,
      init_seated=(cfg.stage == "rise_a"),
      seated_q_noise=cfg.rand.seated_q_noise,
      seated_qd_noise=cfg.rand.seated_qd_noise,
      seated_snapshot_file=(
        getattr(cfg, "seated_snapshot_file", "")
        or ("logs/stage1a/seated_snapshots_m399.npz" if cfg.stage == "rise_a" else "")
      ),
    )
  friction = cfg.events.get("seat_friction")
  if friction is not None:
    friction.params["ranges"] = cfg.rand.seat_friction
  return cfg


def apply_stage_defaults(cfg: SitStandEnvCfg, stage: str) -> SitStandEnvCfg:
  """Re-apply stage-dependent reward weights, randomization and event ranges.

  The task is registered once with ``make_sit_stand_env_cfg("randomized")``.
  Overriding ``--env.stage`` on the command line only flips the ``stage``
  string: the reward term weights, ``cfg.rand`` and the reset/friction event
  params were baked in at construction time and would otherwise stay at the
  randomized-stage defaults for every run. Call this after CLI parsing (or
  whenever ``cfg.stage`` is changed) so the named stage really takes effect.
  NOTE: this rebuilds ``cfg.reward_weights`` from the stage defaults, so any
  reward-weight CLI override must be applied afterwards and pushed with
  :func:`sync_reward_weights` (the training entrypoint builds the stage cfg
  before tyro parsing so overrides layer on top correctly).
  """
  if stage not in VALID_STAGES:
    raise ValueError(f"Unknown stage '{stage}', expected one of {VALID_STAGES}")
  cfg.stage = stage
  cfg.rand = randomization_for_stage(stage)
  cfg.reward_weights = weights_for_stage(stage)
  cfg.support_reward_require_sit_ok = stage == "sit"
  cfg.rise_locked = stage == "rise_a"
  cfg.upright_track_ref = stage == "rise_a"
  cfg.ref_tracking_post_success_scale = 1.0  # 2026-12-22 记录: full ref_tracking weight
  cfg.obs_extras = bool(getattr(cfg, "obs_extras", False)) or stage == "rise_a"
  if stage == "rise15":
    # Sit -> hold 15 s -> stand up -> hold stand.  The state machine / reference
    # read thresholds from env.cfg at runtime; the sit_progress reward and the
    # phase_progress observation baked the default 1 s at construction time,
    # so refresh them here.
    cfg.thresholds.sit_hold_time = 15.0
    if "sit_progress" in cfg.rewards:
      cfg.rewards["sit_progress"].params["hold_frames"] = int(round(15.0 / CONTROL_DT))
    # NOTE: the ``phase_progress`` observation keeps its trained 1.0 s scale on
    # purpose. Rescaling it to 15 s changes an actor input feature for the
    # resumed sit policy (sat at 1.0 after 1 s), which made it fall at ~1.3 s
    # in the first Z round. The 15 s requirement lives in the state machine.
  cfg.backward_penalty_until_sit_achieved = False
  cfg.backward_penalty_after_sit_achieved = False
  cfg.backward_penalty_only_after_sit_achieved = False
  cfg.foot_unload_only_after_sit_achieved = True
  sync_reward_weights(cfg)
  sync_action_scale(cfg)
  reset = cfg.events.get("reset_sit_stand")
  if reset is not None:
    reset.params.update(
      stool_dx=cfg.rand.stool_dx,
      stool_dy=cfg.rand.stool_dy,
      stool_z=cfg.rand.stool_z,
      robot_yaw=cfg.rand.robot_yaw,
      robot_xy=cfg.rand.robot_xy,
      init_seated=(cfg.stage == "rise_a"),
      seated_q_noise=cfg.rand.seated_q_noise,
      seated_qd_noise=cfg.rand.seated_qd_noise,
      seated_snapshot_file=(
        getattr(cfg, "seated_snapshot_file", "")
        or ("logs/stage1a/seated_snapshots_m399.npz" if cfg.stage == "rise_a" else "")
      ),
    )
  friction = cfg.events.get("seat_friction")
  if friction is not None:
    friction.params["ranges"] = cfg.rand.seat_friction
  return cfg
