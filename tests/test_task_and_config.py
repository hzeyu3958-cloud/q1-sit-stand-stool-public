"""Static configuration tests and phase-machine regression tests.

No GPU needed: the phase-machine tests use a fake env and patch
``_raw_metrics`` with synthetic per-step metrics.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg  # noqa: E402
from sit_stand.config import (  # noqa: E402
  ReferenceCfg,
  SitStandEnvCfg,
  ThresholdsCfg,
  apply_stage_defaults,
  randomization_for_stage,
  sync_randomization,
  sync_reward_weights,
  weights_for_stage,
)
from sit_stand.registration import FIST_TASK_ID, TASK_ID  # noqa: E402
from sit_stand.actions import (  # noqa: E402
  apply_elbow_cap,
  cap_ankle_targets,
  cap_elbow_targets,
  find_ankle_action_indices,
  find_elbow_action_indices,
)
from sit_stand.mdp import state as state_mod  # noqa: E402
from sit_stand.mdp import rewards as rewards_mod  # noqa: E402
from sit_stand.mdp import terminations as term_mod  # noqa: E402
from sit_stand.mdp.state import (  # noqa: E402
  PHASE_RISE,
  PHASE_SIT,
  PHASE_SQUAT,
  PHASE_STAND_FINAL,
  PHASE_STAND_INIT,
  STOOL_GEOM_NAMES,
  SitStandState,
  episode_passed,
  episode_passed_long,
  episode_passed_sit,
  get_state,
)


# ---------------------------------------------------------------------------
# Static config tests
# ---------------------------------------------------------------------------


def test_registration():
  assert "Q1-SitStand-Stool-v0" in list_tasks()
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  assert isinstance(cfg, SitStandEnvCfg)
  rl = load_rl_cfg("Q1-SitStand-Stool-v0")
  assert rl.experiment_name == "q1_sit_stand_stool"
  assert cfg.commands == {}, "sit-stand task must not use motion tracking commands"
  assert cfg.scale_rewards_by_dt is False


def test_obs_layout():
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  actor = list(cfg.observations["actor"].terms.keys())
  critic = list(cfg.observations["critic"].terms.keys())
  assert actor == [
    "joint_pos",
    "joint_vel",
    "projected_gravity",
    "base_ang_vel",
    "seat_rel_pos",
    "left_foot_contact",
    "right_foot_contact",
    "seat_contact",
    "seat_support",
    "ref_error",
    "torso_tilt",
    "base_height_rel",
    "phase_progress",
    "actions",
  ]
  assert critic == actor + ["base_lin_vel"]
  dims = {
    "joint_pos": 22,
    "joint_vel": 22,
    "projected_gravity": 3,
    "base_ang_vel": 3,
    "seat_rel_pos": 3,
    "left_foot_contact": 1,
    "right_foot_contact": 1,
    "seat_contact": 2,
    "seat_support": 1,
    "ref_error": 3,
    "torso_tilt": 1,
    "base_height_rel": 1,
    "phase_progress": 5,
    "actions": 22,
  }
  assert sum(dims[k] for k in actor) == 90
  assert sum(dims[k] for k in actor) + 3 == 93


def test_stool_and_randomization():
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  # Placeholder dims following D:\Q1Sim\sit_demo\sit_demo.py geometry:
  # 0.21 m seat behind the robot (lowered from 0.24 m: it was 1 cm above
  # Q1 standing knee-joint height 0.231 m).
  assert abs(cfg.stool.seat_height - 0.21) < 1e-9
  assert abs(cfg.stool.seat_width - 0.42) < 1e-9
  assert abs(cfg.stool.seat_depth - 0.30) < 1e-9
  assert abs(cfg.stool.pos_x - (-0.22)) < 1e-9
  assert cfg.stool.friction > 0.0
  # The seated pelvis reference must be clearly below standing height and
  # below the squat trigger (stand_height - stand_descend_tol).
  th = cfg.thresholds
  sit_z = cfg.stool.seat_height + 0.03  # pelvis bottom offset + margin
  assert sit_z < th.stand_height - th.stand_descend_tol, (sit_z, th.stand_height)
  # Reference seated point in the stool frame matches -0.16 world x.
  assert abs((cfg.stool.pos_x + cfg.reference.seated_local_x) - (-0.16)) < 1e-9
  # Narrow ranges from the checklist appendix.
  r = randomization_for_stage("randomized")
  assert r.stool_dx == (-0.005, 0.005)
  assert r.stool_dy == (-0.005, 0.005)
  assert r.stool_z == (-0.005, 0.005)
  assert r.robot_xy == (-0.005, 0.005)
  assert r.robot_yaw == (-0.02, 0.02)
  assert r.seat_friction == (0.5, 0.7)
  for st in ("sit", "full"):
    rr = randomization_for_stage(st)
    assert rr.stool_z == (0.0, 0.0)
    assert rr.stool_dx == (0.0, 0.0)
    assert rr.robot_yaw == (0.0, 0.0)


def test_rewards_weights_live_in_config():
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  w = cfg.reward_weights
  assert w.ref_tracking == 2.0
  assert w.upright == 0.1 and w.feet_both == 0.1
  assert w.seat_support == 2.0 and w.sit_progress == 2.0
  assert w.rise_prep == 1.0 and w.rise_progress == 2.0
  assert w.final_stand == 2.0 and w.success == 3.0
  assert w.action_rate_l2 == -0.005
  assert w.joint_limit < 0 and w.seat_penetration < 0 and w.forbidden_contact < 0
  w_sit = weights_for_stage("sit")
  assert w_sit.rise_prep == 0.0 and w_sit.rise_progress == 0.0
  assert w_sit.final_stand == 0.0 and w_sit.success == 0.0
  assert w_sit.seat_support == 2.0 and w_sit.sit_progress == 2.0
  assert set(cfg.rewards.keys()) >= {
    "ref_tracking",
    "upright_torso",
    "both_feet",
    "seat_support",
    "sit_progress",
    "rise_prep",
    "rise_progress",
    "final_stand",
    "success",
    "joint_vel_l2",
    "action_rate_l2",
    "joint_limit",
    "forbidden_contact",
    "foot_lift",
    "seat_penetration",
    "excessive_joint_vel",
  }
  # One-time success bonus must be just_succeeded (not sticky success).
  assert cfg.rewards["success"].func.__name__ == "success_once"
  assert cfg.rewards["sit_progress"].params["hold_frames"] == 50
  assert cfg.rewards["final_stand"].params["hold_frames"] == 40


def test_apply_stage_defaults():
  """--env.stage must actually change weights / randomization / events."""
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  assert isinstance(cfg, SitStandEnvCfg)

  apply_stage_defaults(cfg, "sit")
  assert cfg.stage == "sit"
  assert cfg.reward_weights.rise_prep == 0.0
  assert cfg.rewards["rise_prep"].weight == 0.0
  assert cfg.rewards["rise_progress"].weight == 0.0
  assert cfg.rewards["final_stand"].weight == 0.0
  assert cfg.rewards["success"].weight == 0.0
  assert cfg.rewards["seat_support"].weight == 2.0
  assert cfg.rewards["seat_support"].params["require_sit_ok"] is True
  assert cfg.rewards["seat_support"].params["stop_after_achieved"] is False
  assert cfg.rewards["backward_pitch_angvel"].params[
    "active_until_sit_achieved"
  ] is False
  assert cfg.rewards["sit_progress"].params["stop_after_achieved"] is False
  assert cfg.support_reward_require_sit_ok is True
  assert cfg.rand.stool_dx == (0.0, 0.0) and cfg.rand.stool_z == (0.0, 0.0)
  assert cfg.events["reset_sit_stand"].params["stool_dx"] == (0.0, 0.0)
  assert cfg.events["seat_friction"].params["ranges"] == (0.6, 0.6)
  assert cfg.events["seat_friction"].mode == "reset"

  apply_stage_defaults(cfg, "full")
  assert cfg.stage == "full"
  assert cfg.rewards["rise_prep"].weight == 1.0
  assert cfg.rewards["rise_progress"].weight == 2.0
  assert cfg.rewards["final_stand"].weight == 2.0
  assert cfg.rewards["success"].weight == 3.0
  assert cfg.rewards["seat_support"].params["stop_after_achieved"] is True
  assert cfg.rewards["seat_support"].params["require_sit_ok"] is False
  assert cfg.support_reward_require_sit_ok is False
  assert cfg.rewards["sit_progress"].params["stop_after_achieved"] is True
  assert cfg.rand.stool_dx == (0.0, 0.0)

  apply_stage_defaults(cfg, "randomized")
  assert cfg.stage == "randomized"
  assert cfg.rand.stool_dx == (-0.005, 0.005)
  assert cfg.events["reset_sit_stand"].params["stool_dx"] == (-0.005, 0.005)
  assert cfg.events["seat_friction"].params["ranges"] == (0.5, 0.7)

  try:
    apply_stage_defaults(cfg, "nope")
  except ValueError:
    pass
  else:  # pragma: no cover
    raise AssertionError("unknown stage must raise ValueError")


def test_cli_reward_weight_sync():
  """CLI overrides of --env.reward_weights.* must reach reward term weights."""
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  apply_stage_defaults(cfg, "sit")
  assert cfg.reward_weights.backward_pitch_angvel == 0.0
  assert cfg.rewards["backward_pitch_angvel"].weight == 0.0
  cfg.reward_weights.backward_pitch_angvel = -0.5
  cfg.support_reward_require_sit_ok = False
  cfg.backward_penalty_until_sit_achieved = True
  cfg.backward_penalty_after_sit_achieved = True
  sync_reward_weights(cfg)
  assert cfg.rewards["backward_pitch_angvel"].weight == -0.5
  assert cfg.rewards["seat_support"].params["require_sit_ok"] is False
  assert cfg.rewards["backward_pitch_angvel"].params[
    "active_until_sit_achieved"
  ] is True
  assert cfg.rewards["backward_pitch_angvel"].params[
    "active_after_sit_achieved"
  ] is True
  assert cfg.rewards["ref_tracking"].weight == 2.0
  assert cfg.rewards["seat_support"].params["stop_after_achieved"] is False


def test_terminations_and_sensors():
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  for name in (
    "time_out",
    "tilt_exceeded",
    "base_height_too_low",
    "forbidden_torso_contact",
    "forbidden_leg_contact",
    "joint_soft_limit",
    "nonfinite",
    "seat_penetration",
  ):
    assert name in cfg.terminations
  sensor_names = {s.name for s in cfg.scene.sensors}
  assert "seat_contact" in sensor_names
  assert "seat_support" in sensor_names
  assert "left_foot_contact" in sensor_names and "right_foot_contact" in sensor_names
  for g in STOOL_GEOM_NAMES:
    assert f"forbidden_torso_contact__{g}" in sensor_names
    assert f"forbidden_leg_contact__{g}" in sensor_names
    assert f"robot_stool_contact__{g}" in sensor_names
  assert set(cfg.scene.entities.keys()) == {"robot", "stool"}


def test_modification_params_are_placeholders():
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  assert cfg.mods.calibrated is False
  names = [n for n, _ in cfg.mods.items()]
  assert names == [
    "head_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
  ]


# ---------------------------------------------------------------------------
# Phase-machine regression tests (fake env + synthetic metrics)
# ---------------------------------------------------------------------------


def _make_fake_env(stage: str = "full", phase: int = PHASE_STAND_INIT):
  b = 1
  z = lambda: torch.zeros(b, dtype=torch.float32)  # noqa: E731
  l = lambda: torch.zeros(b, dtype=torch.long)  # noqa: E731
  zb = lambda: torch.zeros(b, dtype=torch.bool)  # noqa: E731
  home = torch.zeros(b, 22)
  st = SitStandState(
    phase=torch.tensor([phase], dtype=torch.long),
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
    stool_pos=torch.tensor([[0.0, 0.0, 0.0]]),
    seat_top_z=torch.tensor([0.24]),
    stand_local=torch.tensor([[0.22, 0.0, 0.42]]),
    seat_local=torch.tensor([[0.06, 0.0, 0.33]]),
    home_joint_pos=home.clone(),
    seated_joint_pos=home.clone(),
    ref_joint_pos=home.clone(),
    ref_pelvis_local=torch.tensor([[0.22, 0.0, 0.42]]),
    down_progress=z(),
    rise_progress=z(),
    last_update_step=torch.tensor([-1], dtype=torch.long),
    long_sit_frames=l(),
    long_sit_max_frames=l(),
    long_sit_1s_time=torch.tensor([-1.0]),
    long_sit_15s_time=torch.tensor([-1.0]),
    long_sit_60s_time=torch.tensor([-1.0]),
    pitch_ema=z(),
    ref_pitch=z(),
    rise_phi_max=z(),
    rise_seat_frames=l(),
    unload_frames=l(),
    stand_anchor_xy=torch.zeros(b, 2),
  )
  env = SimpleNamespace(
    num_envs=b,
    device="cpu",
    step_dt=0.02,
    common_step_counter=0,
    sit_stand_state=st,
    cfg=SimpleNamespace(
      stage=stage, thresholds=ThresholdsCfg(), reference=ReferenceCfg(),
      rise_locked=False, upright_track_ref=False, ref_tracking_post_success_scale=1.0,
    ),
    scene={'robot': SimpleNamespace(
      data=SimpleNamespace(root_link_pos_w=torch.zeros(b, 3)),
    )},
  )
  return env


def _metrics(
  seat: bool = False,
  sit_ok: bool = False,
  stand_ok: bool = False,
  feet: bool = True,
  tilt: float = 0.0,
  z: float = 0.42,
  forbidden: bool = False,
):
  t = lambda v: torch.tensor([v], dtype=torch.bool)  # noqa: E731
  f = lambda v: torch.tensor([v], dtype=torch.float32)  # noqa: E731
  return {
    "seat_contact": t(seat),
    "both_feet": t(feet),
    "torso_tilt": f(tilt),
    "pelvis_z": f(z),
    "sit_ok": t(sit_ok),
    "support_ok": t(sit_ok),
    "stand_ok": t(stand_ok),
    "forbidden_torso_contact": t(forbidden),
    "forbidden_leg_contact": t(forbidden),
  }


def _run(env, metrics_list):
  """Advance the machine with a list of per-step synthetic metrics."""
  it = iter(metrics_list)
  with mock.patch.object(state_mod, "_raw_metrics", lambda _env: next(it)):
    for _ in metrics_list:
      env.common_step_counter += 1
      state_mod.ensure_phase_updated(env)
  return get_state(env)


def test_continuous_sit_timer():
  """0.6s stable, 0.3s unstable (still in contact), 0.6s stable -> max 0.6s, no RISE."""
  env = _make_fake_env(stage="full", phase=PHASE_SQUAT)
  seq = (
    [_metrics(seat=False, feet=True, z=0.42)]  # idle in SQUAT
    + [_metrics(seat=True, sit_ok=True, z=0.33)] * 30  # 0.6 s
    + [_metrics(seat=True, sit_ok=False, z=0.33, tilt=0.5)] * 15  # 0.3 s unstable
    + [_metrics(seat=True, sit_ok=True, z=0.33)] * 30  # 0.6 s again
    + [_metrics(seat=False, sit_ok=False, feet=True, z=0.30)]  # contact lost
  )
  st = _run(env, seq)
  assert int(st.max_sit_frames.item()) == 30, int(st.max_sit_frames.item())
  assert not bool(st.sit_achieved.item())
  assert int(st.phase.item()) == PHASE_SQUAT, int(st.phase.item())
  assert not bool(st.left_seat.item())


def test_long_hold_counters_and_acceptance():
  """Independent counters: 50/750/3000-frame milestones, resets, boundaries."""
  env = _make_fake_env(stage="sit", phase=PHASE_SIT)
  # 749 qualifying frames: 1 s milestone reached, 15 s not yet.
  _run(env, [_metrics(seat=True, sit_ok=True, z=0.33)] * 749)
  st = get_state(env)
  assert int(st.long_sit_frames.item()) == 749
  assert int(st.long_sit_max_frames.item()) == 749
  assert abs(float(st.long_sit_1s_time.item()) - 1.0) < 1e-3
  assert float(st.long_sit_15s_time.item()) < 0.0
  # Original 1 s milestone semantics untouched.
  assert int(st.sit_frames.item()) == 749
  assert bool(st.sit_achieved.item())
  # 750th frame hits 15 s; one more (751) must not overwrite the first time.
  _run(env, [_metrics(seat=True, sit_ok=True, z=0.33)])
  st = get_state(env)
  assert abs(float(st.long_sit_15s_time.item()) - 15.0) < 1e-3
  assert float(st.long_sit_60s_time.item()) < 0.0
  _run(env, [_metrics(seat=True, sit_ok=True, z=0.33)])
  assert abs(float(get_state(env).long_sit_15s_time.item()) - 15.0) < 1e-3
  # A single failing frame resets current run; max run keeps 751.
  _run(env, [_metrics(seat=True, sit_ok=False, z=0.33, tilt=0.5)])
  st = get_state(env)
  assert int(st.long_sit_frames.item()) == 0
  assert int(st.long_sit_max_frames.item()) == 751
  # Re-accumulate to 3000 frames (from reset -> 60 s continuous).
  _run(env, [_metrics(seat=True, sit_ok=True, z=0.33)] * 3000)
  st = get_state(env)
  assert int(st.long_sit_frames.item()) == 3000
  assert int(st.long_sit_max_frames.item()) == 3000
  # First-reach timestamps are episode times: 751 + 1 fail + 3000 = 3752 frames.
  assert abs(float(st.long_sit_60s_time.item()) - 3752 * 0.02) < 1e-3
  # 2999-frame run fails 60 s boundary; 3000 passes; 749 fails 15 s.
  assert episode_passed_long(15.0, 750, 750, [], True, 0.02) is True
  assert episode_passed_long(15.0, 750, 749, [], True, 0.02) is False
  assert episode_passed_long(15.0, 749, 749, [], True, 0.02) is False
  assert episode_passed_long(15.0, 750, 750, ["tilt_exceeded"], True, 0.02) is False
  assert episode_passed_long(15.0, 750, 750, [], False, 0.02) is False
  assert episode_passed_long(60.0, 3000, 3000, [], True, 0.02) is True
  assert episode_passed_long(60.0, 3000, 2999, [], True, 0.02) is False
  assert episode_passed_long(60.0, 2999, 2999, [], True, 0.02) is False
  # Target frames use ceil(target_s / dt): 0.02*50 = 1 s exactly.
  assert episode_passed_long(1.0, 50, 50, [], True, 0.02) is True
  assert episode_passed_long(1.0, 49, 49, [], True, 0.02) is False


def test_continuous_stand_timer():
  """0.42s stand, foot lifts, 0.42s stand -> not 0.8s continuous -> no success."""
  env = _make_fake_env(stage="full", phase=PHASE_STAND_FINAL)
  seq = (
    [_metrics(stand_ok=True, seat=False, feet=True, z=0.42)] * 21  # 0.42 s
    + [_metrics(stand_ok=False, seat=False, feet=False, z=0.42)] * 1  # interrupt
    + [_metrics(stand_ok=True, seat=False, feet=True, z=0.42)] * 21  # 0.42 s
  )
  st = _run(env, seq)
  assert int(st.max_stand_frames.item()) == 21, int(st.max_stand_frames.item())
  assert not bool(st.success.item())
  assert int(st.phase.item()) == PHASE_STAND_FINAL


def test_full_sequence_success():
  """Continuous 1 s sit -> unload/leave -> continuous 0.8 s stand -> success once."""
  env = _make_fake_env(stage="full", phase=PHASE_STAND_INIT)
  # 1) start descending -> SQUAT
  _run(env, [_metrics(seat=False, feet=True, z=0.38)])
  st = get_state(env)
  assert int(st.phase.item()) == PHASE_SQUAT
  # 2) seat contact + continuous stable sit 50 frames -> SIT achieved
  _run(env, [_metrics(seat=True, sit_ok=True, z=0.33)] * 50)
  st = get_state(env)
  assert int(st.phase.item()) == PHASE_SIT
  assert bool(st.sit_achieved.item())
  assert not bool(st.success.item())
  # 3) normal unload -> RISE (left seat allowed after achieved hold)
  _run(env, [_metrics(seat=False, feet=True, z=0.30)])
  st = get_state(env)
  assert int(st.phase.item()) == PHASE_RISE
  assert bool(st.left_seat.item())
  # 4) stand tall -> STAND_FINAL
  _run(env, [_metrics(seat=False, feet=True, z=0.42, stand_ok=True)])
  st = get_state(env)
  assert int(st.phase.item()) == PHASE_STAND_FINAL
  # 5) continue standing until success fires
  just_count = 0
  for _ in range(45):
    _run(env, [_metrics(seat=False, feet=True, z=0.42, stand_ok=True)])
    just_count += int(bool(get_state(env).just_succeeded.item()))
    if bool(get_state(env).success.item()) and just_count > 0:
      # one more step to confirm just_succeeded is not sticky
      _run(env, [_metrics(seat=False, feet=True, z=0.42, stand_ok=True)])
      assert not bool(get_state(env).just_succeeded.item())
      break
  st = get_state(env)
  assert bool(st.success.item())
  assert just_count == 1, just_count
  assert int(st.max_stand_frames.item()) >= 40


def test_failure_priority_after_success():
  """Success reached then fall / forbidden / limit -> episode fails."""
  assert episode_passed(True, [], True) is True
  assert episode_passed(True, ["tilt_exceeded"], True) is False
  assert episode_passed(True, ["forbidden_torso_contact"], True) is False
  assert episode_passed(True, [], False) is False
  assert episode_passed(False, [], True) is False
  assert episode_passed(False, ["joint_soft_limit"], False) is False


def test_sit_only_scoring_keeps_seated_until_end():
  """Sit task: hold seated until the end passes; falling after the hold fails."""
  # Held 1 s and stayed stably seated until the end -> pass
  assert episode_passed_sit(True, [], True) is True
  # Held 1 s but fell / forbidden contact / lost support before the end -> fail
  assert episode_passed_sit(True, ["forbidden_torso_contact"], True) is False
  assert episode_passed_sit(True, ["tilt_exceeded"], False) is False
  assert episode_passed_sit(True, [], False) is False
  # Never held continuous 1 s -> fail even if seated at the end
  assert episode_passed_sit(False, [], True) is False
  assert episode_passed_sit(False, [], False) is False


def test_fist_assist_trial_is_switchable():
  """Fist trial is a separate registered task; main task keeps strict rules."""
  assert FIST_TASK_ID in list_tasks()
  base = load_env_cfg(TASK_ID)
  trial = load_env_cfg(FIST_TASK_ID)
  assert base.fist_assist_enabled is False
  assert trial.fist_assist_enabled is True
  base_sensors = {s.name: s for s in base.scene.sensors}
  trial_sensors = {s.name: s for s in trial.scene.sensors}
  assert "left_fist_support" not in base_sensors
  assert "right_fist_support" not in base_sensors
  for side in ("left", "right"):
    assert f"{side}_fist_support" in trial_sensors
  for g in STOOL_GEOM_NAMES:
    if g == "seat_geom":
      continue
    assert f"forbidden_wrist_contact__{g}" in trial_sensors
  # Main task: torso group = subtree of waist_roll_link (includes wrists).
  b_primary = base_sensors["forbidden_torso_contact__seat_geom"].primary
  assert b_primary.mode == "subtree" and b_primary.pattern == "waist_roll_link"
  # Trial: torso group excludes wrist links; wrist has dedicated seat sensor.
  t_primary = trial_sensors["forbidden_torso_contact__seat_geom"].primary
  assert t_primary.mode == "body"
  assert "wrist" not in str(t_primary.pattern)
  assert trial.thresholds.fist_support_min_n > 0.0
  # Stage defaults must not switch the trial sensor set off.
  apply_stage_defaults(trial, "sit")
  assert trial.fist_assist_enabled is True
  assert trial.scene.sensors is not None
  assert "left_fist_support" in {s.name for s in trial.scene.sensors}


def test_support_reward_requires_sit_ok():
  """Trial arm: +2 support reward only when PHASE_SIT and full sit_ok hold.

  Physical support_ok is kept as a separate statistic. A single failing
  condition (foot off, tilt over limit, landing xy out of bounds, phase not
  SIT) yields 0 under the new rule, while the legacy rule still pays.
  """
  env = _make_fake_env(stage="sit", phase=PHASE_SIT)
  st = get_state(env)
  weight = load_env_cfg("Q1-SitStand-Stool-v0").rewards["seat_support"].weight
  assert weight == 2.0

  def metrics(support_ok=True, sit_ok=True):
    t = lambda v: torch.tensor([v], dtype=torch.bool)  # noqa: E731
    return {"support_ok": t(support_ok), "sit_ok": t(sit_ok)}

  with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics()):
    # Stable contact frame: full sit_ok in PHASE_SIT -> +2 (1.0 * 2.0).
    r = rewards_mod.seat_support_reward(env, require_sit_ok=True)
    assert abs(float(r.item()) * weight - 2.0) < 1e-6, float(r.item())
    # Legacy rule also pays when sit_ok is False below.
    assert abs(float(rewards_mod.seat_support_reward(env, require_sit_ok=False).item()) - 1.0) < 1e-9

  # Each single-foot / tilt / xy failure is represented by sit_ok=False while
  # physical support_ok remains True: no reward under the new rule.
  with mock.patch.object(
    rewards_mod, "compute_metrics", lambda _e: metrics(support_ok=True, sit_ok=False)
  ):
    assert float(
      rewards_mod.seat_support_reward(env, require_sit_ok=True).item()
    ) == 0.0
    assert float(
      rewards_mod.seat_support_reward(env, require_sit_ok=False).item()
    ) == 1.0

  # Even with sit_ok True, only frames in PHASE_SIT are paid.
  st.phase[:] = PHASE_SQUAT
  with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics()):
    assert float(
      rewards_mod.seat_support_reward(env, require_sit_ok=True).item()
    ) == 0.0

  # 49 stable frames are not yet achieved; the 50th frame is.
  env = _make_fake_env(stage="sit", phase=PHASE_SQUAT)
  seq = [_metrics(seat=True, sit_ok=True, z=0.33)] * 50
  it = iter(seq)
  with mock.patch.object(state_mod, "_raw_metrics", lambda _e: next(it)):
    for k in range(49):
      env.common_step_counter += 1
      state_mod.ensure_phase_updated(env)
      assert not bool(get_state(env).sit_achieved.item()), k
    env.common_step_counter += 1
    state_mod.ensure_phase_updated(env)
    st2 = get_state(env)
    assert int(st2.phase.item()) == PHASE_SIT
    assert int(st2.sit_frames.item()) == 50
    assert bool(st2.sit_achieved.item())


def test_backward_penalty_window_switch():
  """Extended window keeps penalizing after first support until sit_achieved."""
  env = _make_fake_env(stage="sit", phase=PHASE_SIT)
  st = get_state(env)
  robot = SimpleNamespace(
    body_names=["pelvis", "torso_link"],
    data=SimpleNamespace(
      body_link_ang_vel_w=torch.tensor([[[0.0, -0.5, 0.0], [0.0, -0.5, 0.0]]])
    ),
  )
  env.scene = {"robot": robot}
  with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: {}):
    # Before first support: both modes penalize (-w_y = 0.5).
    st.ever_support_ok[:] = False
    st.sit_achieved[:] = False
    assert abs(float(rewards_mod.backward_pitch_angvel_penalty(env).item()) - 0.5) < 1e-6
    assert abs(
      float(
        rewards_mod.backward_pitch_angvel_penalty(
          env, active_until_sit_achieved=True
        ).item()
      ) - 0.5
    ) < 1e-6
    # After first support, before continuous sit: old stops, extended continues.
    st.ever_support_ok[:] = True
    assert float(rewards_mod.backward_pitch_angvel_penalty(env).item()) == 0.0
    assert abs(
      float(
        rewards_mod.backward_pitch_angvel_penalty(
          env, active_until_sit_achieved=True
        ).item()
      ) - 0.5
    ) < 1e-6
    # Once continuous sit achieved: both stop.
    st.sit_achieved[:] = True
    assert float(
      rewards_mod.backward_pitch_angvel_penalty(
        env, active_until_sit_achieved=True
      ).item()
    ) == 0.0
    # Always-on mode keeps penalizing after sit_achieved (long hold).
    assert abs(
      float(
        rewards_mod.backward_pitch_angvel_penalty(
          env, active_after_sit_achieved=True
        ).item()
      ) - 0.5
    ) < 1e-6


def test_elbow_target_cap():
  """Elbow name mapping, smooth cap, continuity and other joints untouched."""
  names = [
    "left_hip_pitch_joint",
    "waist_roll_joint",
    "right_hip_pitch_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_knee_joint",
    "right_ankle_pitch_joint",
  ]
  left_i, right_i = find_elbow_action_indices(names)
  assert (left_i, right_i) == (5, 6)
  try:
    find_elbow_action_indices(["left_elbow_joint", "left_knee_joint"])
  except ValueError:
    pass
  else:
    raise AssertionError("missing right elbow must raise")
  soft_upper = torch.tensor([[1.531562, 1.531562]])  # actual model value
  margin, k = 0.03, 0.05
  threshold = 1.531562 - margin - k  # K = 1.451562
  target = torch.tensor(
    [[0.1, -0.5, 0.2, 0.3, 0.4, threshold - 0.02, 5.0, 1.2, -0.3]]
  )
  out, limited, raw = apply_elbow_cap(
    target, [left_i, right_i], soft_upper, soft_upper_margin=margin, k_below_u=k
  )
  # Non-elbow joints (shoulders, legs, waist) unchanged.
  keep = [i for i in range(len(names)) if i not in (left_i, right_i)]
  assert torch.equal(out[:, keep], target[:, keep])
  # Left elbow below K unchanged; right elbow capped below U and limited.
  assert torch.equal(raw, target[:, [left_i, right_i]])
  assert abs(float(out[0, left_i].item()) - float(target[0, left_i].item())) < 1e-7
  assert not bool(limited[0, 0].item())
  u = 1.531562 - margin
  assert bool(limited[0, 1].item())
  assert threshold < float(out[0, right_i].item()) < u
  # Continuity around K.
  raw_near = torch.tensor([[threshold - 1e-5, threshold + 1e-5]])
  safe_near, _ = cap_elbow_targets(raw_near, soft_upper, margin, k)
  assert abs(float(safe_near[0, 1] - safe_near[0, 0])) < 1e-4
  # Monotone compression saturating below U.
  raw_scan = torch.tensor([[1.40, 1.46], [1.50, 2.0], [3.0, 10.0]])
  safe_scan, _ = cap_elbow_targets(raw_scan, soft_upper.expand(3, 2), margin, k)
  assert torch.all(safe_scan <= u + 1e-6)
  assert torch.all(safe_scan[:, 0] <= raw_scan[:, 0] + 1e-7)
  # Config defaults are enabled with these parameters.
  cfg = load_env_cfg(TASK_ID)
  assert cfg.elbow_cap.enabled is True
  assert abs(cfg.elbow_cap.soft_upper_margin - margin) < 1e-12
  assert abs(cfg.elbow_cap.k_below_u - k) < 1e-12
  assert cfg.actions["joint_pos"].elbow_cap_enabled is True


def test_actual_elbow_exceed_still_terminates():
  """Target cap must not disable the actual joint soft-limit termination."""
  robot = SimpleNamespace(
    data=SimpleNamespace(
      soft_joint_pos_limits=torch.tensor([[[-1.0, 1.0], [-2.0, 2.0]]]),
      joint_pos=torch.tensor([[0.5, 1.999]]),
    )
  )
  env = SimpleNamespace(scene={"robot": robot})
  assert not bool(term_mod.joint_soft_limit_exceeded(env)[0].item())
  robot.data.joint_pos = torch.tensor([[0.5, 2.001]])
  assert bool(term_mod.joint_soft_limit_exceeded(env)[0].item())
  robot.data.joint_pos = torch.tensor([[0.5, 1.5]])
  robot.data.soft_joint_pos_limits = torch.tensor([[[-1.0, 1.0], [-2.0, 1.4]]])
  assert bool(term_mod.joint_soft_limit_exceeded(env)[0].item())


def test_balance_tracking_reward():
  """Same pose: faster backward rotation / lifted feet lower the score."""
  w = [0.0]

  def _env():
    robot = SimpleNamespace(
      body_names=["torso_link"],
      data=SimpleNamespace(
        body_link_ang_vel_w=torch.tensor([[[0.0, w[0], 0.0]]])
      ),
    )
    env = SimpleNamespace(scene={"robot": robot})
    return env

  def metrics(left=True, right=True, tilt=0.0, ref=(0.0, 0.0, 0.0)):
    t = lambda v: torch.tensor([v], dtype=torch.bool)  # noqa: E731
    f = lambda v: torch.tensor([v], dtype=torch.float32)  # noqa: E731
    return {
      "ref_err": torch.tensor([list(ref)], dtype=torch.float32),
      "left_foot": t(left),
      "right_foot": t(right),
      "torso_tilt": f(tilt),
    }

  st = SimpleNamespace(down_progress=torch.tensor([1.0]))
  env = _env()
  with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
    with mock.patch.object(
      rewards_mod, "compute_metrics", lambda _e: metrics()
    ):
      stable = float(rewards_mod.ref_tracking(env, balance_aware=True).item())
      assert abs(stable - 1.0) < 1e-6
    with mock.patch.object(
      rewards_mod, "compute_metrics", lambda _e: metrics(left=False)
    ):
      one_foot = float(rewards_mod.ref_tracking(env, balance_aware=True).item())
      assert one_foot < stable
    with mock.patch.object(
      rewards_mod, "compute_metrics", lambda _e: metrics(left=False, right=False)
    ):
      no_feet = float(rewards_mod.ref_tracking(env, balance_aware=True).item())
      assert no_feet < one_foot
    with mock.patch.object(
      rewards_mod, "compute_metrics", lambda _e: metrics(tilt=0.4)
    ):
      tilted = float(rewards_mod.ref_tracking(env, balance_aware=True).item())
      assert tilted < stable
    # Faster backward rotation -> lower score (w_y negative = backward).
    prev = stable
    for wy in (-0.5, -1.0, -2.0, -3.0):
      w[0] = wy
      env.scene["robot"].data.body_link_ang_vel_w[0, 0, 1] = wy
      with mock.patch.object(
        rewards_mod, "compute_metrics", lambda _e: metrics()
      ):
        val = float(rewards_mod.ref_tracking(env, balance_aware=True).item())
      assert val < prev, (wy, val, prev)
      prev = val
    # balance_aware=False returns the original Phi unchanged even when falling.
    w[0] = -3.0
    env.scene["robot"].data.body_link_ang_vel_w[0, 0, 1] = -3.0
    with mock.patch.object(
      rewards_mod, "compute_metrics", lambda _e: metrics(left=False, right=False, tilt=0.5)
    ):
      legacy = float(rewards_mod.ref_tracking(env, balance_aware=False).item())
      assert abs(legacy - 1.0) < 1e-6
  # Standing phase (down_progress=0) keeps original Phi.
  st.down_progress = torch.tensor([0.0])
  w[0] = -3.0
  env.scene["robot"].data.body_link_ang_vel_w[0, 0, 1] = -3.0
  with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
    with mock.patch.object(
      rewards_mod, "compute_metrics", lambda _e: metrics(left=False, tilt=0.5)
    ):
      assert abs(float(rewards_mod.ref_tracking(env, balance_aware=True).item()) - 1.0) < 1e-6
  # Config default enables balance-aware tracking with the documented params.
  cfg = load_env_cfg(TASK_ID)
  assert cfg.balance_tracking.enabled is True
  assert cfg.balance_tracking.g_clip_denom == 0.5
  assert cfg.balance_tracking.max_suppress == 0.7
  assert cfg.rewards["ref_tracking"].params["balance_aware"] is True
  assert cfg.rewards["ref_tracking"].weight == 2.0


def test_ankle_target_cap():
  """Ankle-pitch name mapping + smooth two-sided cap; default OFF."""
  names = [
    "left_hip_pitch_joint",
    "right_ankle_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "waist_roll_joint",
  ]
  li, ri = find_ankle_action_indices(names)
  assert (li, ri) == (3, 1)
  try:
    find_ankle_action_indices(["left_ankle_pitch_joint", "left_knee_joint"])
  except ValueError:
    pass
  else:
    raise AssertionError("missing right ankle must raise")
  lo = torch.tensor([[-0.7243, -0.7243]])
  hi = torch.tensor([[0.3752, 0.3752]])
  margin, k = 0.03, 0.05
  L, U = -0.7243 + margin, 0.3752 - margin
  kl, kh = L + k, U - k
  raw = torch.tensor([[kl - 0.02, (kl + kh) * 0.5], [kh + 0.02, 10.0]])
  safe, lim = cap_ankle_targets(raw, lo.expand(2, 2), hi.expand(2, 2), margin, k)
  # unchanged inside [kl, kh]
  assert abs(float(safe[0, 1]) - float(raw[0, 1])) < 1e-7
  assert not bool(lim[0, 1])
  # compressed near both bounds, limited flags
  assert bool(lim[0, 0]) and L < float(safe[0, 0]) < kl
  assert bool(lim[1, 0]) and kh < float(safe[1, 0]) < U
  # extreme target saturates inside the soft range
  assert L - 1e-6 <= float(safe[1, 1]) <= U + 1e-6
  # monotonically increasing and continuous across both boundaries
  scan = torch.linspace(-2.0, 2.0, 401).reshape(1, -1)
  s_scan, _ = cap_ankle_targets(
    scan, lo[:, :1].expand(1, scan.shape[1]), hi[:, :1].expand(1, scan.shape[1]), margin, k
  )
  diffs = s_scan[0, 1:] - s_scan[0, :-1]
  assert torch.all(diffs >= -1e-7)
  assert float(diffs.max()) < 0.02
  # Default OFF at config + action cfg; sync pushes fields.
  cfg = load_env_cfg(TASK_ID)
  assert cfg.ankle_cap.enabled is False
  assert cfg.actions["joint_pos"].ankle_cap_enabled is False
  cfg.ankle_cap.enabled = True
  cfg.ankle_cap.soft_margin = 0.04
  sync_reward_weights(cfg)
  assert cfg.actions["joint_pos"].ankle_cap_enabled is True
  assert abs(cfg.actions["joint_pos"].ankle_soft_margin - 0.04) < 1e-9


def test_load_dense_reward():
  """Dense landing/load reward: 0 early/outside, monotone in load & place."""
  env = SimpleNamespace(scene={})
  st = SimpleNamespace(down_progress=torch.tensor([1.0]), sit_achieved=torch.tensor([False]))

  def t(v):
    return torch.tensor([v])

  def metrics(dxy=0.06, frac=0.3, seat=True, feet=True, ft=False, fl=False, pen=0.0, tilt=0.2):
    return {
      "support_frac": torch.tensor([frac], dtype=torch.float32),
      "dxy": torch.tensor([dxy], dtype=torch.float32),
      "seat_contact": t(seat),
      "both_feet": t(feet),
      "forbidden_torso_contact": t(ft),
      "forbidden_leg_contact": t(fl),
      "seat_penetration": torch.tensor([pen], dtype=torch.float32),
      "torso_tilt": torch.tensor([tilt], dtype=torch.float32),
    }

  def val(dp=1.0, **kw):
    st.down_progress = torch.tensor([dp])
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics(**kw)):
        return float(rewards_mod.load_dense_reward(env).item())

  # early descent gate = 0
  assert val(dp=0.70, frac=0.5, dxy=0.05) == 0.0
  # valid deep seated pose: gate*place*load = 1
  assert abs(val(frac=0.45, dxy=0.05) - 1.0) < 1e-6
  # linear in load below scale 0.40; saturates above
  assert abs(val(frac=0.20, dxy=0.05) - 0.5) < 1e-6
  assert abs(val(frac=0.80, dxy=0.05) - 1.0) < 1e-6
  v0, v1, v2 = val(frac=0.0), val(frac=0.1), val(frac=0.2)
  assert 0.0 == v0 < v1 < v2
  # place falls linearly 0.09..0.14
  vp = [val(frac=0.5, dxy=x) for x in (0.05, 0.09, 0.115, 0.14, 0.16)]
  assert abs(vp[0] - 1.0) < 1e-6 and abs(vp[1] - 1.0) < 1e-6
  assert abs(vp[2] - 0.5) < 1e-6 and vp[3] == 0.0 and vp[4] == 0.0
  # invalid conditions -> 0
  for kw in (dict(seat=False), dict(feet=False), dict(ft=True), dict(fl=True), dict(pen=0.08), dict(tilt=0.5)):
    assert val(frac=0.5, dxy=0.05, **kw) == 0.0
  # default weight 0.0 (off) and config term present/synced
  cfg = load_env_cfg(TASK_ID)
  assert cfg.reward_weights.load_dense == 0.0
  assert cfg.rewards["load_dense"].weight == 0.0
  cfg.reward_weights.load_dense = 3.0
  cfg.load_shaping.load_scale = 0.4
  sync_reward_weights(cfg)
  assert cfg.rewards["load_dense"].weight == 3.0
  assert abs(cfg.rewards["load_dense"].params["load_scale"] - 0.4) < 1e-9


def test_load_deficit_penalty():
  """Deficit penalty: 0 when load >= target, positive below; gates+stop."""
  env = SimpleNamespace(scene={})
  st = SimpleNamespace(down_progress=torch.tensor([1.0]), sit_achieved=torch.tensor([False]))
  def t(v): return torch.tensor([v])
  def met(frac=0.4, ft=False, fl=False):
    return {
      "support_frac": torch.tensor([frac], dtype=torch.float32),
      "forbidden_torso_contact": t(ft),
      "forbidden_leg_contact": t(fl),
    }
  def val(dp=1.0, stop=False, **kw):
    st.down_progress = torch.tensor([dp])
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: met(**kw)):
        return float(rewards_mod.load_deficit_penalty(env, stop_after_achieved=stop).item())
  assert val(dp=0.70, frac=0.0) == 0.0
  assert val(frac=0.35) == 0.0
  assert val(frac=0.50) == 0.0
  v0 = val(frac=0.0); v17 = val(frac=0.175); v26 = val(frac=0.2625)
  assert abs(v0 - 1.0) < 1e-6 and abs(v17 - 0.5) < 1e-6 and abs(v26 - 0.25) < 1e-6
  assert val(frac=0.1, ft=True) == 0.0
  assert val(frac=0.1, fl=True) == 0.0
  st.sit_achieved = t(True)
  assert val(frac=0.1, stop=True) == 0.0
  # config default weight 0 and sync
  st.sit_achieved = t(False)
  cfg = load_env_cfg(TASK_ID)
  assert cfg.reward_weights.load_deficit == 0.0
  assert cfg.rewards["load_deficit"].weight == 0.0
  cfg.reward_weights.load_deficit = -1.0
  cfg.load_shaping.deficit_target = 0.35
  sync_reward_weights(cfg)
  assert cfg.rewards["load_deficit"].weight == -1.0
  assert abs(cfg.rewards["load_deficit"].params["target"] - 0.35) < 1e-9


def test_landing_gating_reward():
  """Trial B gating: unchanged early descent, landed place/load improves score."""
  robot = SimpleNamespace(
    body_names=["torso_link"],
    data=SimpleNamespace(body_link_ang_vel_w=torch.zeros(1, 1, 3)),
  )
  env = SimpleNamespace(scene={"robot": robot})

  def t(v):
    return torch.tensor([v], dtype=torch.bool)

  def f(v):
    return torch.tensor([v], dtype=torch.float32)

  def metrics(
    dxy=0.09,
    support_frac=0.30,
    seat=True,
    both_feet=True,
    forb_torso=False,
    forb_leg=False,
    pen=0.0,
    tilt=0.20,
    ref=(0.0, 0.0, 0.0),
  ):
    return {
      "ref_err": torch.tensor([list(ref)], dtype=torch.float32),
      "dxy": f(dxy),
      "support_frac": f(support_frac),
      "seat_contact": t(seat),
      "both_feet": t(both_feet),
      "left_foot": t(both_feet),
      "right_foot": t(both_feet),
      "forbidden_torso_contact": t(forb_torso),
      "forbidden_leg_contact": t(forb_leg),
      "seat_penetration": f(pen),
      "torso_tilt": f(tilt),
    }

  def call(m, down_progress=1.0, gating=True, balance_aware=False):
    st = SimpleNamespace(
      down_progress=torch.tensor([down_progress]),
      phase=torch.tensor([2], dtype=torch.long),
      sit_frames=torch.tensor([0], dtype=torch.long),
      sit_achieved=t(False),
    )
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: m):
        return float(
          rewards_mod.ref_tracking(
            env, balance_aware=balance_aware, landing_gating=gating
          ).item()
        )

  # 1) Early descent (gate = 0): identical to A even with bad landing state.
  bad = metrics(dxy=0.30, support_frac=0.0, seat=False, both_feet=False)
  assert abs(call(bad, down_progress=0.70, gating=True) - call(bad, down_progress=0.70, gating=False)) < 1e-7
  assert abs(call(bad, down_progress=0.75, gating=True) - call(bad, down_progress=0.75, gating=False)) < 1e-7
  # Just past the gate start the factor is partial.
  v_76 = call(bad, down_progress=0.76, gating=True)
  v_100 = call(bad, down_progress=1.0, gating=True)
  assert 0.6 < v_76 < 1.0 and abs(v_100 - 0.6) < 1e-6

  # 2) Fully valid landing (place=1, load=1): B equals A (no loss).
  good = metrics(dxy=0.08, support_frac=0.25)
  assert abs(call(good, gating=True) - call(good, gating=False)) < 1e-7
  # 3) Improving landing position raises the score.
  v_14 = call(metrics(dxy=0.14), gating=True)
  v_125 = call(metrics(dxy=0.125), gating=True)
  v_10 = call(metrics(dxy=0.10), gating=True)
  v_09 = call(metrics(dxy=0.09), gating=True)
  assert abs(v_14 - 0.6) < 1e-6
  assert abs(v_125 - 0.72) < 1e-6
  assert abs(v_10 - 0.92) < 1e-6
  assert abs(v_09 - 1.0) < 1e-6
  assert v_14 < v_125 < v_10 < v_09
  # 4) Load gating: below threshold lower score; above threshold no extra gain.
  assert abs(call(metrics(support_frac=0.10), gating=True) - 0.8) < 1e-6
  assert abs(call(metrics(support_frac=0.05), gating=True) - 0.7) < 1e-6
  assert abs(call(metrics(support_frac=0.0), gating=True) - 0.6) < 1e-6
  high = call(metrics(support_frac=0.90), gating=True)
  thr = call(metrics(support_frac=0.20), gating=True)
  assert abs(high - 1.0) < 1e-6 and abs(thr - 1.0) < 1e-6
  # 5) Lifted feet, forbidden contact, penetration or tilt -> quality 0.
  for kw in (
    dict(both_feet=False),
    dict(forb_torso=True),
    dict(forb_leg=True),
    dict(pen=0.08),
    dict(tilt=0.50),
  ):
    m = metrics(dxy=0.05, support_frac=0.5, **kw)
    assert abs(call(m, gating=True) - 0.6) < 1e-6, kw
  # 6) Balance-aware base is kept and multiplied (default OFF stays legacy).
  cfg = load_env_cfg(TASK_ID)
  assert cfg.landing_gating.enabled is False
  assert cfg.rewards["ref_tracking"].params["landing_gating"] is False
  cfg.landing_gating.enabled = True
  cfg.landing_gating.down_start = 0.8
  sync_reward_weights(cfg)
  p = cfg.rewards["ref_tracking"].params
  assert p["landing_gating"] is True
  assert abs(p["landing_down_start"] - 0.8) < 1e-9
  assert p["landing_place_threshold"] == 0.14
  assert p["landing_place_width"] == 0.05
  assert p["landing_load_threshold"] == 0.20
  assert p["landing_max_suppress"] == 0.40
  assert p["landing_penetration_max"] == cfg.thresholds.max_seat_penetration
  assert p["landing_tilt_max"] == cfg.thresholds.sit_tilt_max
  # With balance_aware=True and landing gate ON, bad landing <= A <= valid.
  a_bad = call(bad, gating=False, balance_aware=True)
  b_bad = call(bad, gating=True, balance_aware=True)
  assert b_bad <= a_bad + 1e-9


def test_long_sit_progress_reward():
  """Long-hold term grows with the continuous sit run (does not saturate at 1 s)."""
  env = SimpleNamespace(scene={})

  def t(v):
    return torch.tensor([v], dtype=torch.bool)

  def val(frames, phase=PHASE_SIT, sit_ok=True, achieved=False, target=750, stop=False):
    st = SimpleNamespace(
      phase=torch.tensor([phase], dtype=torch.long),
      long_sit_frames=torch.tensor([frames], dtype=torch.long),
      sit_achieved=t(achieved),
    )
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(
        rewards_mod, "compute_metrics", lambda _e: {"sit_ok": t(sit_ok)}
      ):
        return float(
          rewards_mod.long_sit_progress_reward(
            env, target_frames=target, stop_after_achieved=stop
          ).item()
        )

  # 0 at the start, linear in the run length, 1.0 at the target.
  assert val(0) == 0.0
  assert abs(val(375) - 0.5) < 1e-6
  assert abs(val(750) - 1.0) < 1e-6
  # Saturates above the target (no extra reward beyond the window).
  assert abs(val(900) - 1.0) < 1e-6
  # The 1 s milestone (50 frames) is far from saturation -> holding pays more.
  assert 0.0 < val(50) < 0.1
  assert val(200) > val(50) and val(400) > val(200)
  # Any failing frame (sit_ok False) or non-SIT phase pays nothing.
  assert val(400, sit_ok=False) == 0.0
  assert val(400, phase=PHASE_SQUAT) == 0.0
  # stop_after_achieved mirrors the other progress terms.
  assert val(400, achieved=True, stop=True) == 0.0
  # Custom target (curriculum): shorter window saturates earlier.
  assert abs(val(150, target=150) - 1.0) < 1e-6
  assert abs(val(75, target=150) - 0.5) < 1e-6

  # Config: default OFF, term present, weight + target synced from cfg.
  cfg = load_env_cfg(TASK_ID)
  assert cfg.reward_weights.long_sit_progress == 0.0
  assert cfg.rewards["long_sit_progress"].weight == 0.0
  assert cfg.rewards["long_sit_progress"].params["target_frames"] == 750
  cfg.reward_weights.long_sit_progress = 6.0
  cfg.long_hold.target_s = 5.0
  sync_reward_weights(cfg)
  assert cfg.rewards["long_sit_progress"].weight == 6.0
  assert cfg.rewards["long_sit_progress"].params["target_frames"] == 250
  # Acceptance-related config is untouched by this term.
  assert cfg.thresholds.sit_hold_time == 1.0
  assert cfg.rewards["sit_progress"].params["hold_frames"] == 50


def test_seated_drift_penalty():
  """Seated-creep damping: pelvis speed + torso pitch rate in PHASE_SIT."""
  robot = SimpleNamespace(
    body_names=["pelvis", "torso_link"],
    data=SimpleNamespace(
      root_link_lin_vel_w=torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
      body_link_ang_vel_w=torch.zeros(2, 2, 3),
    ),
  )
  robot.data.body_link_ang_vel_w[1, 1, 1] = -0.5
  env = SimpleNamespace(scene={"robot": robot})

  def val(
    phase=PHASE_SIT, active_only_in_sit=True, v_scale=0.10, w_scale=0.5,
    after_sit=False, sit_achieved=False,
  ):
    st = SimpleNamespace(
      phase=torch.tensor([phase, phase], dtype=torch.long),
      sit_achieved=torch.tensor([sit_achieved, sit_achieved]),
    )
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: {}):
        return rewards_mod.seated_drift_penalty(
          env,
          pelvis_speed_scale=v_scale,
          pitch_rate_scale=w_scale,
          active_only_in_sit=active_only_in_sit,
          active_only_after_sit_achieved=after_sit,
        )

  out = val()
  # env 0 is perfectly still -> 0; env 1 moves 0.1 m/s and pitches 0.5 rad/s -> 2.0
  assert float(out[0]) == 0.0
  assert abs(float(out[1]) - 2.0) < 1e-5
  # Not in PHASE_SIT -> no penalty (descent keeps the original shaping).
  assert float(val(phase=PHASE_SQUAT)[1]) == 0.0
  # always-on variant penalises every phase.
  assert abs(float(val(phase=PHASE_SQUAT, active_only_in_sit=False)[1]) - 2.0) < 1e-5
  # hold-only variant: off until sit_achieved (the landing is untouched), on after.
  assert float(val(after_sit=True, sit_achieved=False)[1]) == 0.0
  assert abs(float(val(after_sit=True, sit_achieved=True)[1]) - 2.0) < 1e-5
  assert float(
    val(after_sit=True, sit_achieved=True, phase=PHASE_SQUAT, active_only_in_sit=False)[0]
  ) == 0.0
  # Scales are honoured and the penalty is clipped.
  assert abs(float(val(v_scale=0.2, w_scale=1.0)[1]) - 1.0) < 1e-5
  assert float(val(v_scale=0.001, w_scale=0.001)[1]) == 5.0

  # Config: default OFF, term present, params synced from cfg.
  cfg = load_env_cfg(TASK_ID)
  assert cfg.reward_weights.seated_drift == 0.0
  assert cfg.rewards["seated_drift"].weight == 0.0
  cfg.reward_weights.seated_drift = -2.0
  cfg.seated_drift.pelvis_speed_scale = 0.05
  cfg.seated_drift.active_only_in_sit = False
  cfg.seated_drift.active_only_after_sit_achieved = True
  cfg.foot_unload_only_after_sit_achieved = False
  sync_reward_weights(cfg)
  assert cfg.rewards["seated_drift"].weight == -2.0
  assert cfg.rewards["seated_drift"].params["pelvis_speed_scale"] == 0.05
  assert cfg.rewards["seated_drift"].params["active_only_in_sit"] is False
  assert cfg.rewards["seated_drift"].params["active_only_after_sit_achieved"] is True
  assert load_env_cfg(TASK_ID).seated_drift.active_only_after_sit_achieved is False
  assert cfg.rewards["foot_unload"].params["active_only_after_sit_achieved"] is False


def test_landing_impact_penalty():
  """Landing damping: seat overload + pelvis downward speed, landing only."""
  robot = SimpleNamespace(
    body_names=["pelvis", "torso_link"],
    data=SimpleNamespace(
      root_link_lin_vel_w=torch.tensor(
        [[0.0, 0.0, -0.01], [0.0, 0.0, -0.18]], dtype=torch.float32
      ),
      body_link_ang_vel_w=torch.zeros(2, 2, 3),
    ),
  )
  env = SimpleNamespace(scene={"robot": robot})

  def val(support, seat=True, achieved=False, max_support=0.85, max_down=0.06,
          before_sit_only=True):
    st = SimpleNamespace(sit_achieved=torch.tensor([achieved, achieved]))
    metrics = {
      "support_frac": torch.tensor([support, support], dtype=torch.float32),
      "seat_contact": torch.tensor([seat, seat]),
    }
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
        return rewards_mod.landing_impact_penalty(
          env,
          max_support=max_support,
          max_down_speed=max_down,
          active_only_before_sit=before_sit_only,
        )

  # Gentle landing: load 0.4, vz -0.01 -> no penalty.
  assert float(val(0.40)[0]) == 0.0
  # Same gentle load but a fast drop -> 0.12 m/s over 0.06 -> 2.0.
  assert abs(float(val(0.40)[1]) - 2.0) < 1e-5
  # Seat overload: 1.4 - 0.85 = 0.55.
  assert abs(float(val(1.40)[0]) - 0.55) < 1e-5
  # Not loaded yet (no seat contact, no support) -> free descent.
  assert float(val(0.0, seat=False)[1]) == 0.0
  # After sit_achieved the hold is untouched.
  assert float(val(1.40, achieved=True)[0]) == 0.0
  assert float(val(1.40, achieved=True, before_sit_only=False)[0]) > 0.0

  cfg = load_env_cfg(TASK_ID)
  assert cfg.reward_weights.landing_impact == 0.0
  assert cfg.rewards["landing_impact"].weight == 0.0
  cfg.reward_weights.landing_impact = -2.0
  cfg.landing_impact.max_support = 0.7
  cfg.landing_impact.max_down_speed = 0.05
  sync_reward_weights(cfg)
  assert cfg.rewards["landing_impact"].weight == -2.0
  assert cfg.rewards["landing_impact"].params["max_support"] == 0.7
  assert cfg.rewards["landing_impact"].params["max_down_speed"] == 0.05


def test_seat_xy_margin_penalty():
  """Position margin: free below the margin, linear above it, SIT phase only."""
  env = SimpleNamespace(scene={})

  def val(dxy, phase=PHASE_SIT, margin=0.06, scale=0.04, in_sit_only=True):
    st = SimpleNamespace(phase=torch.tensor([phase], dtype=torch.long))
    metrics = {"dxy": torch.tensor([dxy], dtype=torch.float32)}
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
        return float(
          rewards_mod.seat_xy_margin_penalty(
            env,
            margin=margin,
            scale=scale,
            active_only_in_sit=in_sit_only,
          ).item()
        )

  # At or below the margin (seated reference offset) -> free.
  assert val(0.06) == 0.0
  assert val(0.03) == 0.0
  # The observed slide: 0.093 -> (0.093-0.06)/0.04 = 0.825
  assert abs(val(0.093) - 0.825) < 1e-5
  # The limit itself: 0.10 -> 1.0
  assert abs(val(0.10) - 1.0) < 1e-5
  # Clipped far above the limit.
  assert val(0.40) == 5.0
  # Only in PHASE_SIT by default.
  assert val(0.10, phase=PHASE_SQUAT) == 0.0
  assert abs(val(0.10, phase=PHASE_SQUAT, in_sit_only=False) - 1.0) < 1e-5

  cfg = load_env_cfg(TASK_ID)
  assert cfg.reward_weights.seat_xy_margin == 0.0
  assert cfg.rewards["seat_xy_margin"].weight == 0.0
  cfg.reward_weights.seat_xy_margin = -1.5
  cfg.seat_xy_margin.margin = 0.05
  cfg.seat_xy_margin.scale = 0.03
  sync_reward_weights(cfg)
  assert cfg.rewards["seat_xy_margin"].weight == -1.5
  assert cfg.rewards["seat_xy_margin"].params["margin"] == 0.05
  assert cfg.rewards["seat_xy_margin"].params["scale"] == 0.03
  # The acceptance limit itself is untouched.
  assert cfg.thresholds.sit_xy_max == 0.10


def test_foot_force_sensors_are_netforce():
  """Foot force must come from netforce sensors, not one arbitrary contact."""
  from sit_stand.config import make_sit_stand_env_cfg

  cfg = make_sit_stand_env_cfg(stage="sit")
  by_name = {s.name: s for s in cfg.scene.sensors}
  for side in ("left", "right"):
    assert f"{side}_foot_support" in by_name, "netforce foot sensor missing"
    assert by_name[f"{side}_foot_support"].reduce == "netforce"
    # the found/count sensors stay as they were
    assert by_name[f"{side}_foot_contact"].reduce == "none"
  assert "seat_load_band" in cfg.rewards
  assert "foot_lr_imbalance" in cfg.rewards


def test_seat_load_band_penalty():
  """Two-sided hinge on the seat load fraction, PHASE_SIT only."""
  env = SimpleNamespace()
  PHASE_SIT = rewards_mod.PHASE_SIT

  def val(frac, phase=PHASE_SIT, low=0.30, high=0.70, scale=0.10, only_sit=True):
    st = SimpleNamespace(phase=torch.tensor([phase, phase]))
    metrics = {"support_frac": torch.tensor([frac, frac], dtype=torch.float32)}
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
        return rewards_mod.seat_load_band_penalty(
          env, low=low, high=high, scale=scale, active_only_in_sit=only_sit
        )

  # inside the band -> free
  assert float(val(0.50)[0]) == 0.0
  assert float(val(0.30)[0]) == 0.0
  assert float(val(0.70)[0]) == 0.0
  # below the band (close to the 0.20 acceptance line)
  assert abs(float(val(0.20)[0]) - 1.0) < 1e-5
  # above the band (weight fully committed -> topple precursor)
  assert abs(float(val(0.90)[0]) - 2.0) < 1e-5
  # not in PHASE_SIT -> off
  assert float(val(0.10, phase=0)[0]) == 0.0
  assert float(val(0.10, phase=0, only_sit=False)[0]) > 0.0


def test_foot_lr_imbalance_penalty():
  """Deadzone on |F_L - F_R| / weight, in absolute units (not a ratio)."""
  env = SimpleNamespace()

  def val(fl, fr, weight=170.0, deadzone=0.15, scale=0.15, phase=rewards_mod.PHASE_SIT):
    st = SimpleNamespace(phase=torch.tensor([phase, phase]))
    metrics = {
      "left_foot_force": torch.tensor([fl, fl], dtype=torch.float32),
      "right_foot_force": torch.tensor([fr, fr], dtype=torch.float32),
    }
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
        with mock.patch.object(
          rewards_mod, "robot_weight", lambda _e: torch.tensor([weight, weight])
        ):
          return rewards_mod.foot_lr_imbalance_penalty(
            env, deadzone=deadzone, scale=scale
          )

  # symmetric feet -> free
  assert float(val(60.0, 60.0)[0]) == 0.0
  # 10% of weight apart -> inside the deadzone
  assert float(val(60.0, 43.0)[0]) == 0.0
  # 30% apart -> (0.30 - 0.15) / 0.15 = 1.0
  assert abs(float(val(60.0, 9.0)[0]) - 1.0) < 1e-5
  # one foot completely unloaded -> large but clipped at max_penalty
  assert float(val(0.0, 85.0)[0]) <= 5.0


def test_sync_randomization_overrides():
  """Training-only initial perturbation reaches the reset event params."""
  from sit_stand.config import make_sit_stand_env_cfg

  cfg = make_sit_stand_env_cfg(stage="sit")
  apply_stage_defaults(cfg, "sit")
  # nominal: stage "sit" has no randomization at all
  assert cfg.rand.robot_yaw == (0.0, 0.0)
  assert cfg.rand.robot_xy == (0.0, 0.0)

  cfg.init_yaw_range = 0.017
  cfg.init_xy_range = 0.005
  cfg.init_stool_dx_range = 0.01
  sync_randomization(cfg)
  assert cfg.rand.robot_yaw == (-0.017, 0.017)
  assert cfg.rand.robot_xy == (-0.005, 0.005)
  assert cfg.rand.stool_dx == (-0.01, 0.01)
  params = cfg.events["reset_sit_stand"].params
  assert params["robot_yaw"] == (-0.017, 0.017)
  assert params["robot_xy"] == (-0.005, 0.005)
  assert params["stool_dx"] == (-0.01, 0.01)

  # a later stage rebuild must not silently drop the override
  apply_stage_defaults(cfg, "sit")
  assert cfg.rand.robot_yaw == (0.0, 0.0)  # rebuild resets rand ...
  sync_randomization(cfg)
  assert cfg.rand.robot_yaw == (-0.017, 0.017)  # ... sync re-applies it


def test_foot_drift_penalty():
  """Feet must stay where they were planted (pivot-on-one-foot audit)."""
  env = SimpleNamespace()

  def val(dl, dr, deadzone=0.02, scale=0.03, phase=rewards_mod.PHASE_SIT):
    st = SimpleNamespace(phase=torch.tensor([phase, phase]))
    metrics = {
      "left_foot_drift": torch.tensor([dl, dl], dtype=torch.float32),
      "right_foot_drift": torch.tensor([dr, dr], dtype=torch.float32),
    }
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
        return rewards_mod.foot_drift_penalty(
          env, deadzone=deadzone, scale=scale
        )

  # feet planted -> free
  assert float(val(0.0, 0.0)[0]) == 0.0
  # inside the deadzone -> free
  assert float(val(0.015, 0.018)[0]) == 0.0
  # the larger foot decides: 0.05 -> (0.05-0.02)/0.03 = 1.0
  assert abs(float(val(0.005, 0.05)[0]) - 1.0) < 1e-5
  # not in PHASE_SIT -> off
  assert float(val(0.09, 0.09, phase=0)[0]) == 0.0
  # clipped at max_penalty
  assert float(val(0.5, 0.5)[0]) <= 5.0


def test_foot_slip_and_yaw_penalties():
  """Foot sliding speed (contact only) and pelvis yaw drift (sit only)."""
  env = SimpleNamespace()

  def slip(speed, contact=True, scale=0.05):
    metrics = {
      "left_foot_speed": torch.tensor([speed, speed], dtype=torch.float32),
      "right_foot_speed": torch.tensor([0.0, 0.0], dtype=torch.float32),
      "left_foot": torch.tensor([contact, contact]),
      "right_foot": torch.tensor([contact, contact]),
    }
    with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
      return rewards_mod.foot_slip_penalty(env, speed_scale=scale)

  assert float(slip(0.0)[0]) == 0.0
  assert abs(float(slip(0.05)[0]) - 1.0) < 1e-5
  # a foot in the air is not penalised
  assert float(slip(0.05, contact=False)[0]) == 0.0

  def yaw(drift, phase=rewards_mod.PHASE_SIT, deadzone=0.026, scale=0.035):
    st = SimpleNamespace(phase=torch.tensor([phase, phase]))
    metrics = {"pelvis_yaw_drift": torch.tensor([drift, drift], dtype=torch.float32)}
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
        return rewards_mod.pelvis_yaw_penalty(env, deadzone=deadzone, scale=scale)

  assert float(yaw(0.0)[0]) == 0.0
  assert float(yaw(0.020)[0]) == 0.0  # inside the 1.5 deg deadzone
  # 5.1 deg = 0.089 rad -> (0.089-0.026)/0.035 = 1.8
  assert abs(float(yaw(0.089)[0]) - 1.8) < 1e-3
  assert float(yaw(0.089, phase=0)[0]) == 0.0


def test_seated_lateral_reference_and_arm_scale():
  """Lateral joints can be given seated targets; arm/waist residual can be shrunk."""
  from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale
  from sit_stand.reference import seated_joint_targets

  names = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_roll_joint", "right_hip_yaw_joint", "right_ankle_roll_joint",
  ]
  robot = SimpleNamespace(
    joint_names=names,
    data=SimpleNamespace(default_joint_pos=torch.zeros(1, len(names))),
  )
  ref = ReferenceCfg()
  # default: lateral joints keep the standing (home) value
  q = seated_joint_targets(robot, ref)
  assert float(q[0, names.index("left_hip_roll_joint")]) == 0.0
  assert float(q[0, names.index("right_hip_yaw_joint")]) == 0.0

  ref.seated_hip_roll_left = -0.1022
  ref.seated_hip_yaw_right = 0.0635
  ref.seated_ankle_roll_left = -0.0509
  q = seated_joint_targets(robot, ref)
  assert abs(float(q[0, names.index("left_hip_roll_joint")]) + 0.1022) < 1e-6
  assert abs(float(q[0, names.index("right_hip_yaw_joint")]) - 0.0635) < 1e-6
  assert abs(float(q[0, names.index("left_ankle_roll_joint")]) + 0.0509) < 1e-6
  # untouched sides stay at home
  assert float(q[0, names.index("right_hip_roll_joint")]) == 0.0

  # arm / waist residual authority
  cfg = make_sit_stand_env_cfg(stage="sit")
  apply_stage_defaults(cfg, "sit")
  before = dict(cfg.actions["joint_pos"].scale)
  assert before[".*_elbow_joint"] == 0.25
  cfg.arm_waist_action_scale = 0.1
  sync_action_scale(cfg)
  after = cfg.actions["joint_pos"].scale
  for key in (".*_elbow_joint", ".*_shoulder_pitch_joint", "waist_yaw_joint"):
    assert after[key] == 0.1
  # legs are untouched
  assert after[".*_knee_joint"] == 0.25
  assert after[".*_hip_roll_joint"] == 0.25


def test_torso_pitch_floor_penalty():
  """One-sided guard: only leaning BACK (signed pitch below the floor)."""
  env = SimpleNamespace()

  def val(pitch, phase=rewards_mod.PHASE_SIT, floor=0.18, scale=0.10):
    st = SimpleNamespace(phase=torch.tensor([phase, phase]))
    metrics = {"torso_pitch_signed": torch.tensor([pitch, pitch], dtype=torch.float32)}
    with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
      with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
        return rewards_mod.torso_pitch_floor_penalty(env, floor=floor, scale=scale)

  # comfortable forward lean -> free
  assert float(val(0.30)[0]) == 0.0
  assert float(val(0.18)[0]) == 0.0
  # leaning back past the floor: (0.18-0.08)/0.10 = 1.0
  assert abs(float(val(0.08)[0]) - 1.0) < 1e-5
  # fully upright/back -> clipped
  assert float(val(-0.5)[0]) <= 5.0
  # not in PHASE_SIT -> off
  assert float(val(0.0, phase=0)[0]) == 0.0


def test_penalty_gating_and_lean_back_termination():
  """Penalties can be gated to 0.5 s into PHASE_SIT; training-only early exit."""
  env = SimpleNamespace()
  st = SimpleNamespace(
    phase=torch.tensor([rewards_mod.PHASE_SIT, rewards_mod.PHASE_SIT]),
    phase_frames=torch.tensor([10, 30]),
  )
  metrics = {
    "left_foot_speed": torch.tensor([0.05, 0.05]),
    "right_foot_speed": torch.tensor([0.0, 0.0]),
    "left_foot": torch.tensor([True, True]),
    "right_foot": torch.tensor([True, True]),
  }
  with mock.patch.object(rewards_mod, "get_state", lambda _e: st):
    with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: metrics):
      gated = rewards_mod.foot_slip_penalty(env, speed_scale=0.05, min_phase_frames=25)
      free = rewards_mod.foot_slip_penalty(env, speed_scale=0.05, min_phase_frames=0)
  assert float(gated[0]) == 0.0  # 10 frames into SIT -> still gated
  assert float(gated[1]) == 1.0  # 30 frames -> active
  assert float(free[0]) == 1.0

  # lean_back_warning: disabled by default, active only when enabled
  term = SimpleNamespace()
  m2 = {
    "torso_pitch_signed": torch.tensor([0.05, 0.30]),
    "torso_angvel_w_y": torch.tensor([-0.2, 0.0]),
  }
  with mock.patch.object(term_mod, "compute_metrics", lambda _e: m2):
    off = term_mod.lean_back_warning(term, enabled=False)
    on = term_mod.lean_back_warning(term, enabled=True)
  assert not bool(off.any())
  assert bool(on[0]) and not bool(on[1])


def test_obs_extras_and_wrist_clearance_config():
  """From-scratch extras: opt-in obs terms + wrist clearance reward wiring."""
  from sit_stand.config import _make_obs_terms, sync_obs_extras

  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  assert cfg.obs_extras is False
  a0 = _make_obs_terms(cfg.thresholds, critic=False)
  c0 = _make_obs_terms(cfg.thresholds, critic=True)
  for k in ("torso_pitch_margin", "pitch_ema_trend", "left_foot_load", "right_foot_load"):
    assert k not in a0 and k not in c0
  assert "time_since_seated" not in c0

  a1 = _make_obs_terms(cfg.thresholds, critic=False, extras=True)
  c1 = _make_obs_terms(cfg.thresholds, critic=True, extras=True)
  for k in ("torso_pitch_margin", "pitch_ema_trend", "left_foot_load", "right_foot_load"):
    assert k in a1 and k in c1
  assert "time_since_seated" in c1 and "time_since_seated" not in a1

  # off flag leaves the default terms untouched
  sync_obs_extras(cfg)
  assert "torso_pitch_margin" not in cfg.observations["actor"].terms

  cfg.obs_extras = True
  sync_obs_extras(cfg)
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    assert "torso_pitch_margin" in terms
    assert "pitch_ema_trend" in terms
    assert "left_foot_load" in terms and "right_foot_load" in terms
  assert "time_since_seated" in cfg.observations["critic"].terms
  assert "time_since_seated" not in cfg.observations["actor"].terms

  # wrist clearance reward: present, default off, params synced from cfg
  assert "wrist_seat_clearance" in cfg.rewards
  assert cfg.rewards["wrist_seat_clearance"].weight == 0.0
  cfg.reward_weights.wrist_seat_clearance = -1.0
  cfg.wrist_clearance.d0 = 0.08
  cfg.wrist_clearance.min_sit_frames = 25
  sync_reward_weights(cfg)
  term = cfg.rewards["wrist_seat_clearance"]
  assert term.weight == -1.0
  assert abs(term.params["d0"] - 0.08) < 1e-9
  assert term.params["min_sit_frames"] == 25


def test_pitch_ema_and_extra_obs_terms():
  """EMA trends toward the drift pitch; obs terms rescale/clip as designed."""
  from sit_stand.mdp import observations as obs_mod

  env = _make_fake_env(stage="sit", phase=PHASE_SIT)
  m = _metrics(seat=True, sit_ok=True, z=0.33)
  m["torso_pitch_signed"] = torch.tensor([0.30])
  _run(env, [m] * 250)  # 5 s at 50 Hz
  st = get_state(env)
  expected = 0.30 * (1.0 - state_mod.math.exp(-5.0 / 4.0))
  assert abs(float(st.pitch_ema.item()) - expected) < 0.01

  mm = {"torso_pitch_signed": torch.tensor([0.30])}
  with mock.patch.object(obs_mod, "compute_metrics", lambda _e: mm):
    trend = obs_mod.pitch_ema_trend(env)
    margin = obs_mod.torso_pitch_margin(env)
  assert abs(float(trend.item()) - (0.30 - float(st.pitch_ema.item())) / 0.04) < 1e-3
  assert abs(float(margin.item()) - (0.30 - 0.13) / 0.10) < 1e-4
  # clip/limits on the centered margin
  with mock.patch.object(obs_mod, "compute_metrics", lambda _e: mm):
    assert float(obs_mod.torso_pitch_margin(env, center=0.13, scale=0.10, lo=-3.0, hi=6.0).item()) <= 6.0

  # wrist clearance penalty: 0 far away, 1 at contact, gated by sit frames
  m2 = {"wrist_seat_clearance": torch.tensor([0.30, 0.05])}
  st2 = SimpleNamespace(
    phase=torch.tensor([rewards_mod.PHASE_SIT, rewards_mod.PHASE_SIT]),
    phase_frames=torch.tensor([10, 30]),
  )
  with mock.patch.object(rewards_mod, "get_state", lambda _e: st2):
    with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: m2):
      pen_gated = rewards_mod.wrist_seat_clearance_penalty(env, d0=0.10, min_sit_frames=25)
      pen_free = rewards_mod.wrist_seat_clearance_penalty(env, d0=0.10, min_sit_frames=0)
  assert float(pen_gated[0]) == 0.0 and abs(float(pen_gated[1]) - 0.5) < 1e-6
  assert abs(float(pen_free[0]) - 0.0) < 1e-6
  assert abs(float(pen_free[1]) - 0.5) < 1e-6


def test_obs_extras_frame_counts():
  """Default configs keep the historical term counts; extras add exactly 4/5."""
  from sit_stand.config import _make_obs_terms

  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  a0 = len(_make_obs_terms(cfg.thresholds, critic=False))
  c0 = len(_make_obs_terms(cfg.thresholds, critic=True))
  a1 = len(_make_obs_terms(cfg.thresholds, critic=False, extras=True))
  c1 = len(_make_obs_terms(cfg.thresholds, critic=True, extras=True))
  assert a0 == 14 and c0 == 15
  assert a1 == a0 + 4 and c1 == c0 + 5


def test_joint_soft_margin_and_arm_action_scale():
  """From-scratch anti-suicide shaping: dense soft-limit margin + arm-only scale."""
  from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale

  # penalty: 0 when every joint is >= margin inside the soft limits, ramps
  # linearly to 1 at the soft limit, clipped at max_penalty
  env = SimpleNamespace()
  soft = torch.tensor(
    [[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]], dtype=torch.float32
  )  # [B=1, J=3, 2]
  q = torch.tensor([[0.5, 0.86, 0.90]], dtype=torch.float32)
  fake_robot = SimpleNamespace(
    data=SimpleNamespace(soft_joint_pos_limits=soft, joint_pos=q)
  )
  env.scene = {"robot": fake_robot}
  with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: {}):
    pen = rewards_mod.joint_soft_margin_penalty(env, margin=0.08, max_penalty=5.0)
  # d = 0.50 / 0.14 / 0.10 -> all >= margin -> 0
  assert float(pen[0]) == 0.0
  # d = 0.07 / 0.04 / 0.04 -> 0.125 + 0.5 + 0.5
  q2 = torch.tensor([[0.93, 0.96, 0.04]], dtype=torch.float32)
  fake_robot.data.joint_pos = q2
  with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: {}):
    pen2 = rewards_mod.joint_soft_margin_penalty(env, margin=0.08, max_penalty=5.0)
  exp = (0.08 - 0.07) / 0.08 + (0.08 - 0.04) / 0.08 + (0.08 - 0.04) / 0.08
  assert abs(float(pen2[0]) - exp) < 1e-5
  # crossing the soft limit scores exactly 1.0 per joint (clipped), not > 1
  fake_robot.data.joint_pos = torch.tensor([[-0.2, 0.0, 1.3]], dtype=torch.float32)
  with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: {}):
    pen3 = rewards_mod.joint_soft_margin_penalty(env, margin=0.08, max_penalty=1.0)
  assert abs(float(pen3[0]) - 3.0) < 1e-6

  # config wiring: term present, default off, params synced
  cfg = make_sit_stand_env_cfg(stage="sit")
  apply_stage_defaults(cfg, "sit")
  assert "joint_soft_margin" in cfg.rewards
  assert cfg.rewards["joint_soft_margin"].weight == 0.0
  cfg.reward_weights.joint_soft_margin = -1.0
  cfg.joint_soft_margin.margin = 0.15
  cfg.joint_soft_margin.max_penalty = 3.0
  sync_reward_weights(cfg)
  term = cfg.rewards["joint_soft_margin"]
  assert term.weight == -1.0
  assert abs(term.params["margin"] - 0.15) < 1e-9
  assert abs(term.params["max_penalty"] - 3.0) < 1e-9

  # arm_action_scale: shoulder+elbow only, waist keeps 0.25
  cfg2 = make_sit_stand_env_cfg(stage="sit")
  apply_stage_defaults(cfg2, "sit")
  cfg2.arm_action_scale = 0.1
  sync_action_scale(cfg2)
  after = cfg2.actions["joint_pos"].scale
  for key in (".*_elbow_joint", ".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"):
    assert after[key] == 0.1
  for key in ("waist_yaw_joint", "waist_roll_joint", ".*_knee_joint", ".*_hip_roll_joint"):
    assert after[key] == 0.25


def test_ik_down_path_and_leg_clearance():
  """Planted-feet IK table endpoints/monotonicity, leg clearance penalty and config wiring."""
  from sit_stand.reference import IK_DOWN_PATH, ik_down_path_interp
  from sit_stand.config import sync_reward_weights

  assert len(IK_DOWN_PATH) == 41
  assert IK_DOWN_PATH[0][0] == 0.0 and IK_DOWN_PATH[-1][0] == 1.0
  px0, pz0, h0, k0, a0 = ik_down_path_interp(torch.tensor([0.0]))
  px1, pz1, h1, k1, a1 = ik_down_path_interp(torch.tensor([1.0]))
  assert abs(float(px0) - 0.22) < 1e-5 and abs(float(pz0) - 0.42) < 1e-5
  assert abs(float(h0) + 0.061) < 1e-5 and abs(float(k0) - 0.162) < 1e-5
  assert abs(float(px1) - 0.03) < 1e-5 and abs(float(pz1) - 0.2387) < 1e-5
  assert abs(float(h1) + 1.6150) < 1e-3 and abs(float(k1) - 1.7473) < 1e-3 and abs(float(a1) + 0.2517) < 1e-3
  us = torch.linspace(0.0, 1.0, 41)
  _, pz, _, knee, _ = ik_down_path_interp(us)
  assert bool((pz[1:] <= pz[:-1] + 1e-6).all())  # pelvis height monotone down
  assert float(knee.max()) > 1.70 and float(knee.max()) < 1.80  # deep seated fold peak
  assert abs(float(knee[-1]) - 1.7473) < 1e-3
  # midpoint interpolation between rows
  pxm, pzm, hm, km, am = ik_down_path_interp(torch.tensor([0.0125]))
  assert abs(float(pxm) - 0.5 * (IK_DOWN_PATH[0][1] + IK_DOWN_PATH[1][1])) < 1e-6

  # dense penalty: 0 beyond d0, linear inside, clipped above 1
  env = _make_fake_env(stage="sit", phase=PHASE_SIT)
  mm = {"leg_seat_clearance": torch.tensor([0.30, 0.03, -0.01])}
  with mock.patch.object(rewards_mod, "compute_metrics", lambda _e: mm):
    pen = rewards_mod.leg_seat_clearance_penalty(env, d0=0.06, max_penalty=5.0)
  assert abs(float(pen[0])) < 1e-6
  assert abs(float(pen[1]) - 0.5) < 1e-6
  assert abs(float(pen[2]) - (0.07 / 0.06)) < 1e-5

  # config wiring: default off, synced weight + params, reference flag default off
  cfg = load_env_cfg("Q1-SitStand-Stool-v0")
  assert "leg_seat_clearance" in cfg.rewards
  assert cfg.rewards["leg_seat_clearance"].weight == 0.0
  assert cfg.reference.ik_down_path is False
  cfg.reward_weights.leg_seat_clearance = -1.0
  cfg.leg_clearance.d0 = 0.08
  sync_reward_weights(cfg)
  term = cfg.rewards["leg_seat_clearance"]
  assert term.weight == -1.0
  assert abs(float(term.params["d0"]) - 0.08) < 1e-9
  assert abs(float(term.params["shin_radius"]) - 0.038) < 1e-9


def test_rise15_stage():
  """rise15: sit_hold_time=15 s, rise/final-stand/success rewards on, sit_progress 750 frames."""
  from sit_stand.config import VALID_STAGES, apply_stage_defaults, make_sit_stand_env_cfg
  assert "rise15" in VALID_STAGES
  cfg = make_sit_stand_env_cfg(stage="sit")
  apply_stage_defaults(cfg, "rise15")
  assert cfg.stage == "rise15"
  assert abs(cfg.thresholds.sit_hold_time - 15.0) < 1e-9
  assert cfg.rewards["sit_progress"].params["hold_frames"] == 750
  w = cfg.reward_weights
  assert w.rise_prep > 0.0 and w.rise_progress > 0.0
  assert w.final_stand > 0.0 and w.success > 0.0
  assert w.sit_progress > 0.0
  assert cfg.rewards["sit_progress"].params["stop_after_achieved"] is True
  assert cfg.rewards["seat_support"].params["require_sit_ok"] is False
  # Direct construction (training entry path): thresholds / hold_frames / obs scale
  cfg_d = make_sit_stand_env_cfg(stage="rise15")
  assert abs(cfg_d.thresholds.sit_hold_time - 15.0) < 1e-9
  assert cfg_d.rewards["sit_progress"].params["hold_frames"] == 750
  assert abs(cfg_d.observations["actor"].terms["phase_progress"].params["sit_hold_time"] - 1.0) < 1e-9
  assert abs(cfg_d.observations["critic"].terms["phase_progress"].params["sit_hold_time"] - 1.0) < 1e-9


if __name__ == "__main__":
  for fn in [
    test_registration,
    test_obs_layout,
    test_stool_and_randomization,
    test_rewards_weights_live_in_config,
    test_apply_stage_defaults,
    test_cli_reward_weight_sync,
    test_terminations_and_sensors,
    test_modification_params_are_placeholders,
    test_continuous_sit_timer,
    test_long_hold_counters_and_acceptance,
    test_continuous_stand_timer,
    test_full_sequence_success,
    test_failure_priority_after_success,
    test_sit_only_scoring_keeps_seated_until_end,
    test_fist_assist_trial_is_switchable,
    test_support_reward_requires_sit_ok,
    test_backward_penalty_window_switch,
    test_elbow_target_cap,
    test_actual_elbow_exceed_still_terminates,
    test_balance_tracking_reward,
    test_landing_gating_reward,
    test_ankle_target_cap,
    test_load_dense_reward,
    test_load_deficit_penalty,
    test_long_sit_progress_reward,
    test_seated_drift_penalty,
    test_landing_impact_penalty,
    test_seat_xy_margin_penalty,
    test_foot_force_sensors_are_netforce,
    test_seat_load_band_penalty,
    test_foot_lr_imbalance_penalty,
    test_sync_randomization_overrides,
    test_foot_drift_penalty,
    test_foot_slip_and_yaw_penalties,
    test_seated_lateral_reference_and_arm_scale,
    test_torso_pitch_floor_penalty,
    test_penalty_gating_and_lean_back_termination,
    test_obs_extras_and_wrist_clearance_config,
    test_pitch_ema_and_extra_obs_terms,
    test_obs_extras_frame_counts,
    test_joint_soft_margin_and_arm_action_scale,
    test_ik_down_path_and_leg_clearance,
    test_rise15_stage,
  ]:
    fn()
    print("PASS", fn.__name__)
  print("ALL TESTS PASSED")
