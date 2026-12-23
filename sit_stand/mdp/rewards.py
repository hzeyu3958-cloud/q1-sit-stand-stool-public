"""Reward terms for Q1-SitStand-Stool-v0 (weights live in config.RewardWeightsCfg).

Reward manager is configured with ``scale_rewards_by_dt=False`` so the weights
below are per-control-step coefficients (0.02 s control step).

Per the retrain checklist (Q1_坐站任务_重训前复核与修正清单.md §三):
  * reference tracking: Phi = exp(-((ex/0.12)^2 + (ey/0.08)^2 + (ez/0.08)^2))
    in the stool frame, time-driven reference so standing still loses score;
  * effective weight bearing +2 per step (``seat_support``);
  * continuous sit progress 0..+2 (``sit_progress``);
  * rise prep +1 / rise progress +2 / final stand +2 / one-time success +3;
  * bare contact, forbidden contact, penetration, joint limit, foot lift and
    excessive velocity penalties are kept separately.
"""

from __future__ import annotations

import torch

from sit_stand.mdp.state import (
  PHASE_RISE,
  PHASE_SIT,
  PHASE_STAND_FINAL,
  compute_metrics,
  get_state,
  robot_weight,
)


def ref_tracking(
  env,
  balance_aware: bool = False,
  g_clip_denom: float = 0.5,
  speed_sigma: float = 1.0,
  tilt_sigma: float = 0.35,
  w_speed: float = 0.4,
  w_feet: float = 0.4,
  w_tilt: float = 0.2,
  max_suppress: float = 0.7,
  landing_gating: bool = False,
  landing_down_start: float = 0.75,
  landing_place_threshold: float = 0.14,
  landing_place_width: float = 0.05,
  landing_load_threshold: float = 0.20,
  landing_max_suppress: float = 0.40,
  landing_penetration_max: float = 0.06,
  landing_tilt_max: float = 0.45,
) -> torch.Tensor:
  """Phi: Gaussian error of pelvis vs time-driven reference in stool frame.

  With ``balance_aware=True`` the 0..1 Phi is modulated near the seat by a
  balance quality score (300-iteration run):

    g = clip(down_progress / g_clip_denom, 0, 1)
    w_back = max(-torso_world_omega_y, 0)
    speed_ok = exp(-(w_back / speed_sigma)^2)
    feet_ok  = (left_foot + right_foot) / 2
    tilt_ok  = exp(-(torso_tilt / tilt_sigma)^2)
    quality  = w_speed*speed_ok + w_feet*feet_ok + w_tilt*tilt_ok
    tracking = Phi * (1 - max_suppress * g * (1 - quality))

  Standing phase (g≈0) keeps the original path guidance; near/after the seat a
  fast backward rotation, lifted foot or poor torso tilt lowers the same-pose
  score. The reward weight (2) is applied once by the reward manager.

  With ``landing_gating=True`` (trial B, default OFF) the score above is
  multiplied by a landing-position / load factor:

    gate  = clip((down_progress - down_start) / (1 - down_start), 0, 1)
    place = clip((place_threshold - dxy) / place_width, 0, 1)
    load  = clip(support_frac / load_threshold, 0, 1)
    valid = seat_contact & both_feet & ~forbidden_torso & ~forbidden_leg
            & (seat_penetration <= landing_penetration_max)
            & (torso_tilt < landing_tilt_max)
    quality = where(valid, place * load, 0)
    tracking_B = tracking * (1 - landing_max_suppress * gate * (1 - quality))

  Early descent (gate=0) is unchanged. Once seated, a good landing position
  and real load bearing recover up to the original score; impact beyond the
  load threshold gives no extra gain (load is clipped at 1); lifted feet or a
  forbidden contact force quality=0, so they never gain an advantage.
  """
  m = compute_metrics(env)
  e = m["ref_err"]
  phi = torch.exp(
    -((e[:, 0] / 0.12) ** 2 + (e[:, 1] / 0.08) ** 2 + (e[:, 2] / 0.08) ** 2)
  )
  tracking = phi
  if balance_aware:
    st = get_state(env)
    g = torch.clamp(st.down_progress / max(float(g_clip_denom), 1e-6), 0.0, 1.0)
    robot = env.scene["robot"]
    torso_idx = getattr(env, "_ss_rt_torso_idx", None)
    if torso_idx is None:
      torso_idx = list(robot.body_names).index("torso_link")
      env._ss_rt_torso_idx = torso_idx
    w_y = robot.data.body_link_ang_vel_w[:, torso_idx, 1]
    w_back = torch.clamp(-w_y, min=0.0)
    speed_ok = torch.exp(-((w_back / float(speed_sigma)) ** 2))
    feet_ok = 0.5 * (m["left_foot"].float() + m["right_foot"].float())
    tilt_ok = torch.exp(-((m["torso_tilt"] / float(tilt_sigma)) ** 2))
    quality = (
      float(w_speed) * speed_ok + float(w_feet) * feet_ok + float(w_tilt) * tilt_ok
    )
    tracking = phi * (1.0 - float(max_suppress) * g * (1.0 - quality))

  if landing_gating:
    st = get_state(env)
    denom = max(1.0 - float(landing_down_start), 1e-6)
    gate = torch.clamp(
      (st.down_progress - float(landing_down_start)) / denom, 0.0, 1.0
    )
    place = torch.clamp(
      (float(landing_place_threshold) - m["dxy"]) / max(float(landing_place_width), 1e-6),
      0.0, 1.0,
    )
    load = torch.clamp(
      m["support_frac"] / max(float(landing_load_threshold), 1e-6), 0.0, 1.0
    )
    valid = (
      m["seat_contact"]
      & m["both_feet"]
      & ~m["forbidden_torso_contact"]
      & ~m["forbidden_leg_contact"]
      & (m["seat_penetration"] <= float(landing_penetration_max))
      & (m["torso_tilt"] < float(landing_tilt_max))
    )
    landing_quality = torch.where(valid, place * load, torch.zeros_like(place))
    tracking = tracking * (
      1.0 - float(landing_max_suppress) * gate * (1.0 - landing_quality)
    )
  cfg = getattr(env, "cfg", None)
  if cfg is not None and bool(getattr(cfg, "rise_locked", False)):
    st = get_state(env)
    # Stuck on the seat after the reference has started to rise: no tracking reward.
    stuck = (st.phase == PHASE_SIT) & st.sit_achieved & (st.rise_progress > 0.5)
    tracking = torch.where(stuck, torch.zeros_like(tracking), tracking)
    post = float(getattr(cfg, "ref_tracking_post_success_scale", 1.0))
    if post != 1.0:
      tracking = torch.where(st.success, tracking * post, tracking)
  return tracking


def upright_torso(env, std: float = 0.25, track_ref: bool = False) -> torch.Tensor:
  """Reward torso being upright (or following the reference pitch if track_ref)."""
  m = compute_metrics(env)
  if track_ref:
    st = get_state(env)
    val = torch.exp(-(((m["torso_pitch_signed"] - st.ref_pitch) / std) ** 2))
    cfg = getattr(env, "cfg", None)
    if cfg is not None and bool(getattr(cfg, "rise_locked", False)):
      stuck = (st.phase == PHASE_SIT) & st.sit_achieved & (st.rise_progress > 0.5)
      val = torch.where(stuck, torch.zeros_like(val), val)
    return val
  return torch.exp(-((m["torso_tilt"] / std) ** 2))


def both_feet_grounded(env) -> torch.Tensor:
  m = compute_metrics(env)
  val = m["both_feet"].float()
  cfg = getattr(env, "cfg", None)
  if cfg is not None and bool(getattr(cfg, "rise_locked", False)):
    st = get_state(env)
    stuck = (st.phase == PHASE_SIT) & st.sit_achieved & (st.rise_progress > 0.5)
    val = torch.where(stuck, torch.zeros_like(val), val)
  return val


def seat_support_reward(
  env,
  stop_after_achieved: bool = False,
  require_sit_ok: bool = False,
  stop_after_go: bool = False,
) -> torch.Tensor:
  """Effective weight bearing on the seat (upward force >= threshold).

  ``require_sit_ok=False`` (legacy / trial control): pay +2 for any frame with
  physical effective support (``support_ok``: hip contact + support force +
  no forbidden contact + penetration within limit).

  ``require_sit_ok=True`` (trial treatment / new default for stage ``sit``):
  pay only when the step is in ``PHASE_SIT`` and the full stable-sit criterion
  holds (``sit_ok`` additionally requires both feet grounded, torso tilt and
  landing position within limits). This stops the support reward from paying
  for an unstable hip touch while the robot is already toppling.
  """
  m = compute_metrics(env)
  st = get_state(env)
  if require_sit_ok:
    active = m["sit_ok"] & (st.phase == PHASE_SIT)
  else:
    active = m["support_ok"]
  if stop_after_achieved:
    active = active & ~st.sit_achieved
  if stop_after_go:
    active = active & (~st.go)
  return active.float()


def load_dense_reward(
  env,
  load_scale: float = 0.40,
  place_threshold: float = 0.14,
  place_width: float = 0.05,
  down_start: float = 0.75,
  max_penetration: float = 0.06,
  sit_tilt_max: float = 0.45,
  stop_after_achieved: bool = False,
  stop_after_go: bool = False,
) -> torch.Tensor:
  """Dense 0..1 landing-position x load reward during landing (new term).

  gate  = clip((down_progress - down_start) / (1 - down_start), 0, 1)
  load  = clip(support_frac / load_scale, 0, 1)
  place = clip((place_threshold - dxy) / place_width, 0, 1)
  valid = seat_contact & both_feet & ~forbidden_torso & ~forbidden_leg
          & seat_penetration <= max_penetration & torso_tilt < sit_tilt_max
  reward = valid * gate * place * load

  Unlike the binary +2 seat_support reward (only when full sit_ok holds),
  this gives continuous credit for pressing real weight onto the seat at a
  valid landing position, so hovering on the stool edge (support 0.07-0.18)
  scores lower than actually sitting down. Does not change any acceptance
  criterion (support_ok / sit_ok / 50-frame timer stay untouched); weight is
  ``RewardWeightsCfg.load_dense`` (default 0.0 = off).
  """
  m = compute_metrics(env)
  st = get_state(env)
  denom = max(1.0 - float(down_start), 1e-6)
  gate = torch.clamp((st.down_progress - float(down_start)) / denom, 0.0, 1.0)
  load = torch.clamp(
    m["support_frac"] / max(float(load_scale), 1e-6), 0.0, 1.0
  )
  place = torch.clamp(
    (float(place_threshold) - m["dxy"]) / max(float(place_width), 1e-6),
    0.0, 1.0,
  )
  valid = (
    m["seat_contact"]
    & m["both_feet"]
    & ~m["forbidden_torso_contact"]
    & ~m["forbidden_leg_contact"]
    & (m["seat_penetration"] <= float(max_penetration))
    & (m["torso_tilt"] < float(sit_tilt_max))
  )
  out = torch.where(valid, gate * place * load, torch.zeros_like(place))
  if stop_after_achieved:
    out = out * (~st.sit_achieved).float()
  if stop_after_go:
    out = out * (~st.go).float()
  return out


def load_deficit_penalty(
  env,
  target: float = 0.35,
  down_start: float = 0.75,
  stop_after_achieved: bool = False,
  stop_after_go: bool = False,
) -> torch.Tensor:
  """Positive deficit 0..1 to be weighted negatively: hover/low-load penalty.

  After down_progress exceeds ``down_start`` (and before sit_achieved if
  ``stop_after_achieved``), returns clip((target - support_frac)/target, 0, 1)
  when no forbidden contact fires. Sitting with support_frac >= target yields
  0; hovering 2-3 cm above the seat (support 0.1-0.2) yields 0.4-0.7. Use a
  NEGATIVE weight (e.g. -1.0) to penalise.
  """
  m = compute_metrics(env)
  st = get_state(env)
  denom = max(1.0 - float(down_start), 1e-6)
  gate = torch.clamp((st.down_progress - float(down_start)) / denom, 0.0, 1.0)
  target = max(float(target), 1e-6)
  deficit = torch.clamp((target - m["support_frac"]) / target, 0.0, 1.0)
  active = gate * (~m["forbidden_torso_contact"]) * (~m["forbidden_leg_contact"])
  active = active.float()
  if stop_after_achieved:
    active = active * (~st.sit_achieved).float()
  if stop_after_go:
    active = active * (~st.go).float()
  return active * deficit


def sit_progress_reward(
  env, hold_frames: int, stop_after_achieved: bool = False, stop_after_go: bool = False
) -> torch.Tensor:
  """Continuous sit-hold progress 0..1 while sit_ok holds in SIT phase."""
  m = compute_metrics(env)
  st = get_state(env)
  ok = (st.phase == PHASE_SIT) & m["sit_ok"]
  if stop_after_achieved:
    ok = ok & ~st.sit_achieved
  if stop_after_go:
    ok = ok & (~st.go)
  progress = torch.clamp(st.sit_frames.float() / max(hold_frames, 1), 0.0, 1.0)
  return ok.float() * progress


def long_sit_progress_reward(
  env,
  target_frames: int = 750,
  stop_after_achieved: bool = False,
  stop_after_go: bool = False,
) -> torch.Tensor:
  """Long-hold progress 0..1 over ``target_frames`` continuous sit-ok frames.

  ``sit_progress_reward`` saturates at the 1 s milestone (50 frames), so after
  one second of stable sitting there is no longer any reward difference
  between "keep holding" and "fall over now". This term keeps growing over the
  whole target window (default 750 frames = 15 s), so holding longer is
  strictly better than toppling after 1-2 s.

  Uses the independent ``long_sit_frames`` counter (PHASE_SIT + sit_ok, once
  per control step, reset to zero on any failing frame). Training-side shaping
  only: ``sit_ok`` / ``support_ok`` / the 1 s milestone and every acceptance
  criterion stay untouched; weight is ``RewardWeightsCfg.long_sit_progress``
  (default 0.0 = off).
  """
  m = compute_metrics(env)
  st = get_state(env)
  ok = (st.phase == PHASE_SIT) & m["sit_ok"]
  if stop_after_achieved:
    ok = ok & ~st.sit_achieved
  if stop_after_go:
    ok = ok & (~st.go)
  progress = torch.clamp(
    st.long_sit_frames.float() / max(int(target_frames), 1), 0.0, 1.0
  )
  return ok.float() * progress


def rise_prep_reward(env) -> torch.Tensor:
  """After sit_achieved: reward actual forward lean (not elapsed time)."""
  m = compute_metrics(env)
  st = get_state(env)
  active = (
    st.sit_achieved
    & (st.phase == PHASE_SIT)
    & m["both_feet"]
    & ~m["forbidden_torso_contact"]
    & ~m["forbidden_leg_contact"]
    & (st.rise_progress <= 0.5)
  )
  prep = torch.clamp(m["torso_pitch_signed"] / 0.35, 0.0, 1.0)
  return active.float() * prep


def rise_progress_reward(env) -> torch.Tensor:
  """After leaving the seat in RISE: reward only NEW height highs (0..1)."""
  m = compute_metrics(env)
  st = get_state(env)
  cfg = getattr(env, "cfg", None)
  ref = getattr(cfg, "reference", None)
  th = getattr(cfg, "thresholds", None)
  low = float(getattr(ref, "seated_pelvis_z", 0.2387))
  high = float(getattr(th, "stand_height", 0.42))
  phi = torch.clamp((m["pelvis_z"] - low) / max(high - low, 1e-3), 0.0, 1.0)
  active = (st.phase == PHASE_RISE) & ~m["seat_contact"] & m["both_feet"] & st.sit_achieved
  prev = st.rise_phi_max
  made = active & (phi > prev + 1e-4)
  reward = made.float() * phi
  st.rise_phi_max = torch.where(made, phi, prev)
  return reward


def final_stand_reward(env, hold_frames: int) -> torch.Tensor:
  """STAND_FINAL continuous stand progress 0..1."""
  m = compute_metrics(env)
  st = get_state(env)
  active = (st.phase == PHASE_STAND_FINAL) & m["stand_ok"]
  progress = torch.clamp(st.stand_frames.float() / max(hold_frames, 1), 0.0, 1.0)
  return active.float() * progress


def stand_hold_reward(env, pos_sigma: float = 0.05) -> torch.Tensor:
  """Dense hold reward while in a stable stand (STAND_FINAL + stand_ok).

  2026-12-22 实验结论: multiplied by a Gaussian position-hold term
  exp(-(dx^2+dy^2)/sigma^2), where (dx,dy) is the pelvis offset from its
  STAND_FINAL entry position. Backward drift toward the stool decays the
  reward before the knee ever touches it, attacking forbidden_leg_contact
  and the left_ankle_pitch soft-limit deaths at the source.
  """
  m = compute_metrics(env)
  st = get_state(env)
  active = m["stand_ok"] & (st.phase == PHASE_STAND_FINAL)
  _pxy = env.scene["robot"].data.root_link_pos_w[:, :2]
  d2 = ((_pxy - st.stand_anchor_xy) ** 2).sum(dim=-1)
  pos_term = torch.exp(-d2 / (pos_sigma ** 2))
  return active.float() * pos_term


def success_once(env) -> torch.Tensor:
  """One-time bonus: 1.0 only on the control step success first fires."""
  st = get_state(env)
  return st.just_succeeded.float()


def backward_pitch_angvel_penalty(
  env,
  active_until_sit_achieved: bool = False,
  active_after_sit_achieved: bool = False,
  active_only_after_sit_achieved: bool = False,
) -> torch.Tensor:
  """Backward torso pitch angular rate (rad/s) before/through sitting.

  Default window: active from episode start until ``ever_support_ok`` becomes
  True, i.e. the descent phase only (the first-support frame itself already
  stops scoring because the phase machine sets ``ever_support_ok`` before the
  reward manager runs).

  ``active_until_sit_achieved=True``: keep penalizing until continuous stable
  sit (``sit_achieved``) is reached, covering the after-contact balance phase
  as well. ``active_after_sit_achieved=True`` keeps the penalty active for the
  whole episode, including the long seated hold after ``sit_achieved`` (used
  to fight slow backward tipping after holding 1 s). Uses world-frame torso
  angular velocity about +y: forward pitch = +y rotation (facing +x), so
  backward rate = clamp(-w_y, 0).
  """
  compute_metrics(env)
  st = get_state(env)
  robot = env.scene["robot"]
  torso_idx = list(robot.body_names).index("torso_link")
  w_y = robot.data.body_link_ang_vel_w[:, torso_idx, 1]
  backward_rate = torch.clamp(-w_y, min=0.0)
  if active_only_after_sit_achieved:
    active = st.sit_achieved
  elif active_after_sit_achieved:
    active = torch.ones_like(backward_rate, dtype=torch.bool)
  elif active_until_sit_achieved:
    active = ~st.sit_achieved
  else:
    active = (~st.ever_support_ok) & (~st.sit_achieved)
  return active.float() * backward_rate


def foot_unload_penalty(
  env,
  min_load_frac: float = 0.15,
  active_only_after_sit_achieved: bool = True,
) -> torch.Tensor:
  """Smooth penalty for a foot unloading after the sit hold is established.

  ``min_load_frac`` is the target upward normal force per foot as a fraction
  of total robot weight (e.g. 0.15 -> 15% of body weight on each foot).
  Per-foot deficit is ``clip((target - F_up) / target, 0, 1)``; the larger of
  the two deficits is returned (0..1) so a single unloading foot is penalised
  smoothly before contact is fully lost. Active only in PHASE_SIT (after
  ``sit_achieved`` by default) and gated off on forbidden contact; the
  acceptance criteria are unchanged.
  """
  m = compute_metrics(env)
  st = get_state(env)
  w = robot_weight(env).clamp(min=1e-6)
  target = float(min_load_frac) * w
  d_l = torch.clamp((target - m["left_foot_force"]) / target, 0.0, 1.0)
  d_r = torch.clamp((target - m["right_foot_force"]) / target, 0.0, 1.0)
  deficit = torch.maximum(d_l, d_r)
  active = (st.phase == PHASE_SIT) & ~m["forbidden_torso_contact"] & ~m["forbidden_leg_contact"]
  if active_only_after_sit_achieved:
    active = active & st.sit_achieved
  return active.float() * deficit


def seated_drift_penalty(
  env,
  pelvis_speed_scale: float = 0.10,
  pitch_rate_scale: float = 0.5,
  active_only_in_sit: bool = True,
  max_penalty: float = 5.0,
  active_only_after_sit_achieved: bool = False,
) -> torch.Tensor:
  """Dense penalty for drifting while seated (pelvis speed + torso pitch rate).

  Frame audit of the best stage-1c/1d policies: during the "hold" the joint
  targets are essentially constant, yet the body still creeps -- the pelvis
  slides backward and sinks, the seat load creeps up 0.23 -> 0.43 and the torso
  pitch drifts backward -- until the feet unload and the robot topples. The
  existing terms only react to the backward rate after ``sit_achieved`` and to
  the final tilt, so the creep itself is free. This term pays a smooth penalty
  on every frame the pelvis moves or the torso rotates while in PHASE_SIT:

    penalty = clip(|v_pelvis| / pelvis_speed_scale
                   + |w_y_torso| / pitch_rate_scale, 0, max_penalty)

  Training-side shaping only; weight ``RewardWeightsCfg.seated_drift``
  (default 0.0 = off). No acceptance criterion is touched.

  ``active_only_after_sit_achieved=True`` keeps the term off until the robot
  has actually settled (``sit_achieved``). PHASE_SIT starts at the first seat
  contact, where pelvis speeds are ~20x the hold creep (0.05 vs 0.003 m/s),
  so a weight strong enough to fight the creep also penalises the landing.
  """
  compute_metrics(env)
  st = get_state(env)
  robot = env.scene["robot"]
  torso_idx = getattr(env, "_ss_rt_torso_idx", None)
  if torso_idx is None:
    torso_idx = list(robot.body_names).index("torso_link")
    env._ss_rt_torso_idx = torso_idx
  speed = torch.linalg.norm(robot.data.root_link_lin_vel_w, dim=-1)
  w_y = robot.data.body_link_ang_vel_w[:, torso_idx, 1]
  pen = speed / max(float(pelvis_speed_scale), 1e-6) + torch.abs(w_y) / max(
    float(pitch_rate_scale), 1e-6
  )
  pen = torch.clamp(pen, max=float(max_penalty))
  if active_only_in_sit:
    active = st.phase == PHASE_SIT
  else:
    active = torch.ones_like(pen, dtype=torch.bool)
  if active_only_after_sit_achieved:
    active = active & st.sit_achieved
  return active.float() * pen


def landing_impact_penalty(
  env,
  max_support: float = 0.85,
  max_down_speed: float = 0.06,
  active_only_before_sit: bool = True,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  """Penalty for slamming onto the seat during the landing.

  10-episode audit of the first passing policy (stage 1g): the episodes that
  fail do so at 2.4-2.8 s -- the left foot is already off the ground at ~1.9 s,
  the body then drops onto the seat (pelvis vz -0.12 .. -0.28 m/s, seat load
  spikes to 0.9-1.8 of body weight), both feet leave and the torso pitches back
  at -2.5 rad/s into a tilt / forbidden-contact termination. The episodes that
  pass keep both feet down, transfer the load smoothly (vz ~ -0.01 m/s, seat
  load 0.5 -> 0.4) and then hold.

  penalty = clip(max(support_frac - max_support, 0)
                 + max(-v_z - max_down_speed, 0) / max_down_speed, 0, max_penalty)

  Active while the seat is loaded and before ``sit_achieved`` (landing only),
  so the long hold is untouched. Training-side shaping only; weight
  ``RewardWeightsCfg.landing_impact`` (default 0.0 = off).
  """
  m = compute_metrics(env)
  st = get_state(env)
  robot = env.scene["robot"]
  vz = robot.data.root_link_lin_vel_w[:, 2]
  over_sup = torch.clamp(m["support_frac"] - float(max_support), min=0.0)
  over_vz = torch.clamp(-vz - float(max_down_speed), min=0.0) / max(
    float(max_down_speed), 1e-6
  )
  pen = torch.clamp(over_sup + over_vz, max=float(max_penalty))
  loaded = m["seat_contact"] | (m["support_frac"] > 0.05)
  if active_only_before_sit:
    active = loaded & ~st.sit_achieved
  else:
    active = loaded
  return active.float() * pen


def seat_xy_margin_penalty(
  env,
  margin: float = 0.06,
  scale: float = 0.04,
  active_only_in_sit: bool = True,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  """Penalty for the pelvis drifting toward the ``sit_xy_max`` limit while seated.

  10-episode audit of the best stage-1h policy: the hold itself is rock solid
  (seat load 0.30, tilt 0.33, both feet down, no visible drift) but the pelvis
  creeps backward from dxy 0.093 to 0.100 over ~5 s and crosses
  ``sit_xy_max = 0.10``; that breaks ``sit_ok``, and the right foot then unloads
  until the robot topples backwards at ~15-18 s.

  The slide is only ~1.4 mm/s, far below the ``seated_drift`` speed scale, so
  drift damping cannot see it. This term works on the position margin instead:

    penalty = clip(max(dxy - margin, 0) / scale, 0, max_penalty)

  ``margin`` defaults to the seated reference offset (6 cm), so sitting at the
  reference position costs nothing. Training-side shaping only; weight
  ``RewardWeightsCfg.seat_xy_margin`` (default 0.0 = off). No acceptance
  criterion is touched.
  """
  m = compute_metrics(env)
  st = get_state(env)
  over = torch.clamp(m["dxy"] - float(margin), min=0.0) / max(float(scale), 1e-6)
  pen = torch.clamp(over, max=float(max_penalty))
  if active_only_in_sit:
    active = st.phase == PHASE_SIT
  else:
    active = torch.ones_like(pen, dtype=torch.bool)
  return active.float() * pen


def seat_load_band_penalty(
  env,
  low: float = 0.30,
  high: float = 0.70,
  scale: float = 0.10,
  active_only_in_sit: bool = True,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  """Two-sided hinge penalty on the seat load fraction while seated.

  ``support_frac`` (netforce, reliable) is kept inside ``[low, high]``:
  below ``low`` the policy sits too close to the 0.20 acceptance threshold
  (any disturbance resets the continuous-sit counter); above ``high`` the
  weight is fully committed to the seat, which is the precursor of the feet
  leaving the ground and the backward topple.

    penalty = clip((low - f)/scale + (f - high)/scale, 0, max_penalty)

  Training-side shaping only; weight ``RewardWeightsCfg.seat_load_band``
  (default 0.0 = off). No acceptance criterion is touched.
  """
  m = compute_metrics(env)
  st = get_state(env)
  f = m["support_frac"]
  below = torch.clamp(float(low) - f, min=0.0)
  above = torch.clamp(f - float(high), min=0.0)
  pen = torch.clamp((below + above) / max(float(scale), 1e-6), max=float(max_penalty))
  if active_only_in_sit:
    active = st.phase == PHASE_SIT
  else:
    active = torch.ones_like(pen, dtype=torch.bool)
  return active.float() * pen


def foot_lr_imbalance_penalty(
  env,
  deadzone: float = 0.15,
  scale: float = 0.15,
  active_only_in_sit: bool = True,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  """Penalty on the left/right foot load difference while seated.

  Uses the netforce foot sensors (the old single-contact-point readings made
  any left/right comparison meaningless). The difference is taken in units of
  total robot weight -- NOT as a ratio, which diverges during the squat when
  the total foot load is small.

    penalty = clip((|F_L - F_R| / W - deadzone) / scale, 0, max_penalty)

  Training-side shaping only; weight ``RewardWeightsCfg.foot_lr_imbalance``
  (default 0.0 = off). No acceptance criterion is touched.
  """
  m = compute_metrics(env)
  st = get_state(env)
  w = robot_weight(env).clamp(min=1e-6)
  diff = torch.abs(m["left_foot_force"] - m["right_foot_force"]) / w
  over = torch.clamp(diff - float(deadzone), min=0.0) / max(float(scale), 1e-6)
  pen = torch.clamp(over, max=float(max_penalty))
  if active_only_in_sit:
    active = st.phase == PHASE_SIT
  else:
    active = torch.ones_like(pen, dtype=torch.bool)
  return active.float() * pen


def foot_drift_penalty(
  env,
  deadzone: float = 0.02,
  scale: float = 0.03,
  active_only_in_sit: bool = True,
  max_penalty: float = 5.0,
  min_phase_frames: int = 0,
) -> torch.Tensor:
  """Penalty for the feet walking away from where they were planted at reset.

  2026-12-20 audit of the best policy (M2, 5 episodes, all failing at
  dxy ~0.10): during the hold the LEFT foot stays put (+5 mm in 10 s) while
  the RIGHT foot creeps 42 mm inward and the pelvis yaws +5.1 deg about the
  left foot, i.e. the robot pivots on one foot instead of holding still.
  Nothing in the reward saw that, because foot position was never measured.

    penalty = clip((max(drift_L, drift_R) - deadzone) / scale, 0, max_penalty)

  where ``drift`` is the xy distance (m) from the reset foot position. The
  deadzone leaves room for the small foot adjustment of the descent.
  Training-side shaping only; weight ``RewardWeightsCfg.foot_drift``
  (default 0.0 = off). No acceptance criterion is touched.
  """
  m = compute_metrics(env)
  st = get_state(env)
  drift = torch.maximum(m["left_foot_drift"], m["right_foot_drift"])
  over = torch.clamp(drift - float(deadzone), min=0.0) / max(float(scale), 1e-6)
  pen = torch.clamp(over, max=float(max_penalty))
  if active_only_in_sit:
    active = st.phase == PHASE_SIT
  else:
    active = torch.ones_like(pen, dtype=torch.bool)
  if int(min_phase_frames) > 0:
    active = active & (st.phase_frames >= int(min_phase_frames))
  return active.float() * pen


def foot_slip_penalty(
  env,
  speed_scale: float = 0.05,
  max_penalty: float = 5.0,
  min_phase_frames: int = 0,
) -> torch.Tensor:
  """Penalty on foot sliding speed while the foot is in contact.

  ``foot_drift`` only reacts after the foot has already moved past its
  deadzone; this term sees the motion itself, so it is active from the
  descent (the audit showed the feet spreading outward by +3/+5 cm during
  the squat and the right foot then creeping 42 mm inward during the hold).

    penalty = clip(max(speed_L, speed_R) / speed_scale, 0, max_penalty)
              (only for feet that are in contact)

  Training-side shaping only; weight ``RewardWeightsCfg.foot_slip``
  (default 0.0 = off). No acceptance criterion is touched.
  """
  m = compute_metrics(env)
  speed = torch.maximum(m["left_foot_speed"], m["right_foot_speed"])
  pen = torch.clamp(speed / max(float(speed_scale), 1e-6), max=float(max_penalty))
  active = m["left_foot"] | m["right_foot"]
  if int(min_phase_frames) > 0:
    st = get_state(env)
    active = active & (st.phase == PHASE_SIT) & (st.phase_frames >= int(min_phase_frames))
  return active.float() * pen


def pelvis_yaw_penalty(
  env,
  deadzone: float = 0.026,
  scale: float = 0.035,
  active_only_in_sit: bool = True,
  max_penalty: float = 5.0,
  min_phase_frames: int = 0,
) -> torch.Tensor:
  """Penalty on the pelvis yawing away from its reset facing while seated.

  The 2026-12-20 audit: during a 10 s hold the pelvis yawed +5.1 deg about the
  left foot (left foot +5 mm, right foot -42 mm) and that rotation is what
  pushed dxy into the 0.10 limit. Measured relative to the reset yaw, so it
  stays valid with initial yaw perturbation.

    penalty = clip((|yaw - yaw_reset| - deadzone) / scale, 0, max_penalty)

  Defaults: deadzone 1.5 deg, scale 2 deg. Training-side shaping only; weight
  ``RewardWeightsCfg.pelvis_yaw`` (default 0.0 = off).
  """
  m = compute_metrics(env)
  st = get_state(env)
  over = torch.clamp(m["pelvis_yaw_drift"] - float(deadzone), min=0.0)
  pen = torch.clamp(over / max(float(scale), 1e-6), max=float(max_penalty))
  if active_only_in_sit:
    active = st.phase == PHASE_SIT
  else:
    active = torch.ones_like(pen, dtype=torch.bool)
  if int(min_phase_frames) > 0:
    active = active & (st.phase_frames >= int(min_phase_frames))
  return active.float() * pen


def torso_pitch_floor_penalty(
  env,
  floor: float = 0.18,
  scale: float = 0.10,
  active_only_in_sit: bool = True,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  """One-sided guard against the torso leaning back while seated.

  2026-12-20 audit (signed pitch, forward lean positive):
    passing episode : +0.262 -> +0.175 at 20 s (stays above 0.17)
    dangerous       : +0.263 -> +0.045 at 20 s, angular velocity -0.12
    failing         : +0.263 -> +0.140 at 18 s, then -0.906 at 20 s (topple)
  Once the torso centre of mass passes behind the seat contact line the
  robot becomes an inverted pendulum about that line, which is why the
  failure looks like "slowly decreasing, then suddenly exploding".

    penalty = clip((floor - pitch_signed) / scale, 0, max_penalty)

  Only the backward side is penalised. Training-side shaping only; weight
  ``RewardWeightsCfg.torso_pitch_floor`` (default 0.0 = off).
  """
  m = compute_metrics(env)
  st = get_state(env)
  over = torch.clamp(float(floor) - m["torso_pitch_signed"], min=0.0)
  pen = torch.clamp(over / max(float(scale), 1e-6), max=float(max_penalty))
  if active_only_in_sit:
    active = st.phase == PHASE_SIT
  else:
    active = torch.ones_like(pen, dtype=torch.bool)
  return active.float() * pen


def wrist_seat_clearance_penalty(
  env,
  d0: float = 0.10,
  min_sit_frames: int = 0,
  active_only_in_sit: bool = True,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  """Dense 0..1 penalty when the paw/wrist gets close to the seat slab.

    penalty = clip((d0 - clearance) / d0, 0, max_penalty)
    clearance = min over both wrist_yaw_link origins to the seat box (m)

  The metric is computed once per step in ``state._raw_metrics``. Gated by
  ``min_sit_frames`` (control frames into PHASE_SIT) so landing swings are not
  penalised. Training-side shaping only; weight
  ``RewardWeightsCfg.wrist_seat_clearance`` (default 0.0 = off).
  """
  m = compute_metrics(env)
  st = get_state(env)
  clear = m["wrist_seat_clearance"]
  d0f = max(float(d0), 1e-6)
  pen = torch.clamp((d0f - clear) / d0f, min=0.0, max=float(max_penalty))
  if active_only_in_sit:
    active = st.phase == PHASE_SIT
  else:
    active = torch.ones_like(pen, dtype=torch.bool)
  gate = int(min_sit_frames)
  if gate > 0:
    active = active & (st.phase_frames >= gate)
  return active.float() * pen


def leg_seat_clearance_penalty(
  env,
  d0: float = 0.06,
  max_penalty: float = 5.0,
  shin_radius: float = 0.038,
) -> torch.Tensor:
  """Dense 0..1 penalty when the shin/knee gets close to any stool box.

    penalty = clip((d0 - clearance) / d0, 0, max_penalty)
    clearance = min over both legs (knee_link, ankle_roll_link origins minus
                shin_radius) to the seat slab and the 4 stool legs (m)

  Active from t=0 (no phase gate) so it also shapes the descent. Training-side
  shaping only; weight ``RewardWeightsCfg.leg_seat_clearance`` (default 0.0).
  """
  m = compute_metrics(env)
  clear = m["leg_seat_clearance"]
  d0f = max(float(d0), 1e-6)
  pen = torch.clamp((d0f - clear) / d0f, min=0.0, max=float(max_penalty))
  return pen


def joint_soft_margin_penalty(
  env,
  margin: float = 0.08,
  max_penalty: float = 5.0,
  asset_name: str = "robot",
) -> torch.Tensor:
  """Dense hinge penalty as any joint approaches its SOFT position limit.

    d_j   = min(q_j - soft_lo_j, soft_hi_j - q_j)
    pen_j = clip((margin - d_j) / margin, 0, max_penalty)
    total = sum_j pen_j   (0 when every joint is >= margin inside its band)

  ``joint_soft_limit`` termination fires only at d_j <= 0, so the running
  ``joint_limit`` reward gives no gradient before the cliff; this term is the
  smooth band before it.  Training-side shaping only; weight
  ``RewardWeightsCfg.joint_soft_margin`` (default 0.0 = off).
  """
  robot = env.scene[asset_name]
  lim = robot.data.soft_joint_pos_limits
  q = robot.data.joint_pos
  d = torch.minimum(q - lim[..., 0], lim[..., 1] - q)
  m = max(float(margin), 1e-6)
  pen = torch.clamp((m - d) / m, min=0.0, max=float(max_penalty))
  return pen.sum(dim=-1)


def stand_drift_penalty(
  env, deadzone: float = 0.03, scale: float = 50.0, max_penalty: float = 5.0
) -> torch.Tensor:
  """记录 2026-12-23: pelvis xy drift from the STAND_FINAL entry anchor.

  Deadzone + strong continuous penalty (NOT hard termination):
    r = clip(-scale * max(0, d_xy - deadzone), -max_penalty, 0)
  0-3 cm deadzone (Gate 0 entry offset); -1.0/step at 5 cm, -4.5/step at
  12 cm, capped -5.0 so the critic never blows up. Active only in
  STAND_FINAL (anchor is meaningless elsewhere). Register with weight 1.0.
  """
  st = get_state(env)
  robot = env.scene["robot"]
  d_xy = torch.norm(robot.data.root_link_pos_w[:, :2] - st.stand_anchor_xy, dim=-1)
  pen = torch.clamp(
    -float(scale) * torch.clamp(d_xy - float(deadzone), min=0.0),
    min=-float(max_penalty),
    max=0.0,
  )
  in_final = (st.phase == PHASE_STAND_FINAL).float()
  return pen * in_final


def termination_penalty_flag(env) -> torch.Tensor:
  """记录 2026-12-23: 1.0 on the control step any NON-timeout termination
  fires (fall / forbidden contact / soft limit / tilt / nonfinite / seat).
  Pair with weight -250.0 so "bank success 8 + final_stand 200, then die and
  reset to re-earn 208" is a guaranteed net loss (-42). A clean timeout
  (survived the episode) is NOT penalized. Termination manager is computed
  BEFORE the reward manager inside ManagerBasedRlEnv.step, so same-step
  flags are visible here."""
  tm = getattr(env, "termination_manager", None)
  fired = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  if tm is None:
    return fired.float()
  for name in list(getattr(tm, "active_terms", None) or []):
    if name == "time_out":
      continue
    try:
      fired = fired | tm.get_term(name).bool()
    except Exception:
      continue
  return fired.float()


def forbidden_contact_penalty(env) -> torch.Tensor:
  """Count of forbidden-contact groups reporting contact."""
  m = compute_metrics(env)
  return (
    m["forbidden_torso_contact"].float() + m["forbidden_leg_contact"].float()
  )


def foot_lift_penalty(env) -> torch.Tensor:
  """Penalty when either foot is off the ground."""
  m = compute_metrics(env)
  return (~m["both_feet"]).float()


def seat_penetration_penalty(env, tolerance: float = 0.005) -> torch.Tensor:
  """Penalty for penetration depth into the seat beyond *tolerance* (m)."""
  m = compute_metrics(env)
  return torch.clamp(m["seat_penetration"] - tolerance, min=0.0)


def excessive_joint_velocity(env, max_velocity: float = 12.0) -> torch.Tensor:
  """Sum of joint speed excess above *max_velocity* (rad/s)."""
  robot = env.scene["robot"]
  v = torch.abs(robot.data.joint_vel)
  return torch.clamp(v - max_velocity, min=0.0).sum(dim=-1)


def early_seat_leave_penalty(
  env, grace_s: float = 0.5, support_min: float = 0.05
) -> torch.Tensor:
  """rise13: per-step penalty while waiting (phase==SIT, pre-go) when the
  seat support is lost — the policy tried to rise before its release.

  Returns 0 unless cfg.wait_go_enabled. Grace window covers the spawn
  contact flicker (raw contact settles ~0.2 s after reset).
  """
  st = get_state(env)
  cfg = getattr(env, "cfg", None)
  if not bool(getattr(cfg, "wait_go_enabled", False)):
    return torch.zeros(env.num_envs, device=env.device)
  m = compute_metrics(env)
  waiting = (st.phase == PHASE_SIT) & (~st.go)
  grace = st.time_frames > int(round(float(grace_s) / float(env.step_dt)))
  bad = waiting & grace & (m["support_frac"] < float(support_min))
  return bad.float()
