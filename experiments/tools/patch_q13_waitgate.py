"""rise13 wait-gate patch (实验结论 2026-12-23).

Implements:
  1. per-env release gate: st.go / st.go_frames, sampled U(1,18)s for
     seated-spawn envs (or wait_go_fixed_s for eval); ref clock starts at go.
  2. obs: go_signal term (+-1, appended LAST for actor and critic).
  3. rewards: early_seat_leave penalty (waiting + seat support lost).
  4. SIT->RISE transition additionally requires st.go when enabled.

Every edit asserts its anchor; originals saved as *.q13bak.
"""
import re
import shutil
from pathlib import Path

REPO = Path("/root/q1-training/q1-sit-stand-stool")


def patch(path: Path, edits: list[tuple[str, str]], label: str):
  src = path.read_text(encoding="utf-8")
  shutil.copy(path, str(path) + ".q13bak")
  for old, new in edits:
    assert old in src, f"[{label}] ANCHOR NOT FOUND:\n{old[:200]}"
    assert src.count(old) == 1, f"[{label}] ANCHOR NOT UNIQUE ({src.count(old)}x):\n{old[:200]}"
    src = src.replace(old, new)
  path.write_text(src, encoding="utf-8")
  print(f"[{label}] OK ({len(edits)} edits)")


# ---------------------------------------------------------------- state.py
state = REPO / "sit_stand/mdp/state.py"
patch(state, [
  # 1) dataclass declarations
  (
    "  stand_anchor_xy: torch.Tensor     # [B,2] pelvis world xy at STAND_FINAL entry (hold anchor)\n",
    "  stand_anchor_xy: torch.Tensor     # [B,2] pelvis world xy at STAND_FINAL entry (hold anchor)\n"
    "  # ---- rise13 wait-gate (2026-12-23) ------------------------------------\n"
    "  go: torch.Tensor                  # [B] bool release signal (ref clock starts at go)\n"
    "  go_frames: torch.Tensor           # [B] long release time in control frames\n",
  ),
  # 2) state init
  (
    "    stand_anchor_xy=torch.zeros(b, 2, dtype=torch.float32, device=dev),\n  )",
    "    stand_anchor_xy=torch.zeros(b, 2, dtype=torch.float32, device=dev),\n"
    "    go=torch.ones(b, dtype=torch.bool, device=dev),\n"
    "    go_frames=torch.zeros(b, dtype=torch.long, device=dev),\n  )",
  ),
  # 3) reset: clear
  (
    "  st.stand_anchor_xy[env_ids] = 0.0\n",
    "  st.stand_anchor_xy[env_ids] = 0.0\n"
    "  st.go_frames[env_ids] = 0\n"
    "  st.go[env_ids] = True\n",
  ),
  # 4) reset: seated-spawn sampling (after the preset block)
  (
    "    st.ref_joint_pos[env_ids] = seated\n",
    "    st.ref_joint_pos[env_ids] = seated\n"
    "    # rise13: seated-spawn envs wait for a per-env release time before the\n"
    "    # rise reference may start. The ref clock stays frozen at the seated\n"
    "    # frame until go (phase gate); the sit counters keep their preset\n"
    "    # (saturated) values so the obs stay exactly in-distribution.\n"
    "    _wg_cfg = getattr(env, \"cfg\", None)\n"
    "    if bool(getattr(_wg_cfg, \"wait_go_enabled\", False)):\n"
    "      _fixed = float(getattr(_wg_cfg, \"wait_go_fixed_s\", 0.0) or 0.0)\n"
    "      _dt = float(env.step_dt)\n"
    "      if _fixed > 0.0:\n"
    "        gf = torch.full((len(env_ids),), int(round(_fixed / _dt)), dtype=torch.long, device=dev)\n"
    "      else:\n"
    "        _lo = max(1, int(round(float(_wg_cfg.wait_go_min_s) / _dt)))\n"
    "        _hi = max(_lo, int(round(float(_wg_cfg.wait_go_max_s) / _dt)))\n"
    "        gf = torch.randint(_lo, _hi + 1, (len(env_ids),), dtype=torch.long, device=dev)\n"
    "      st.go_frames[env_ids] = gf\n"
    "      st.go[env_ids] = st.time_frames[env_ids] >= gf\n",
  ),
  # 5) update: latch go after time_frames increment
  (
    "  st.time_frames[act] += 1\n",
    "  st.time_frames[act] += 1\n"
    "  # rise13: latch the release signal (ref clock starts at go)\n"
    "  st.go = st.go | (act & (st.time_frames >= st.go_frames))\n",
  ),
  # 6) transition gate: wait_go takes precedence
  (
    "  _gate_s = float(getattr(getattr(env, \"cfg\", None), \"sit_hold_gate_s\", 0.0) or 0.0)\n"
    "  if _gate_s > 0.0:\n",
    "  _gate_s = float(getattr(getattr(env, \"cfg\", None), \"sit_hold_gate_s\", 0.0) or 0.0)\n"
    "  if bool(getattr(getattr(env, \"cfg\", None), \"wait_go_enabled\", False)):\n"
    "    # rise13: release only when this env's go signal has fired.\n"
    "    ready = lost & st.sit_achieved & st.go\n"
    "  elif _gate_s > 0.0:\n",
  ),
], "state.py")

# --------------------------------------------------------- observations.py
obs = REPO / "sit_stand/mdp/observations.py"
src = obs.read_text(encoding="utf-8")
shutil.copy(obs, str(obs) + ".q13bak")
if "def go_signal" not in src:
  src += '''

def go_signal(env) -> torch.Tensor:
  """rise13 release signal, shape (B, 1): +1 after go, -1 before.

  Emitted as +-1 so the empirical normalization for this new column is
  mean 0 / var 1 by construction (实验结论 2026-12-23: fixed
  normalization). Appended as the LAST obs column for actor and critic.
  """
  st = get_state(env)
  return (st.go.float() * 2.0 - 1.0).unsqueeze(-1)
'''
  obs.write_text(src, encoding="utf-8")
  print("[observations.py] OK (go_signal appended)")
else:
  print("[observations.py] go_signal already present")

# ------------------------------------------------------------- config.py
cfgp = REPO / "sit_stand/config.py"
patch(cfgp, [
  # 1) new cfg fields after sit_hold_gate_s docstring
  (
    "  sit_hold_gate_s: float = 0.0\n"
    "  \"\"\"If > 0, the SIT->RISE transition additionally requires the independent\n"
    "  long_sit counter to have accrued this many seconds of continuous sit_ok\n"
    "  (acceptance mode: real 15 s seated hold before the rise is allowed).\"\"\"\n",
    "  sit_hold_gate_s: float = 0.0\n"
    "  \"\"\"If > 0, the SIT->RISE transition additionally requires the independent\n"
    "  long_sit counter to have accrued this many seconds of continuous sit_ok\n"
    "  (acceptance mode: real 15 s seated hold before the rise is allowed).\"\"\"\n"
    "  wait_go_enabled: bool = False\n"
    "  \"\"\"rise13 (2026-12-23): per-env release gate. While True each\n"
    "  seated-spawn env gets go_frames ~ U(wait_go_min_s, wait_go_max_s)\n"
    "  (or wait_go_fixed_s for eval); the SIT->RISE transition additionally\n"
    "  requires st.go, and the go_signal observation is appended (last\n"
    "  column, actor+critic). The ref clock starts at go; waiting-period\n"
    "  counters keep their preset values.\"\"\"\n"
    "  wait_go_min_s: float = 1.0\n"
    "  wait_go_max_s: float = 18.0\n"
    "  wait_go_fixed_s: float = 0.0\n"
    "  \"\"\"> 0: every seated-spawn env releases at exactly this time (eval).\"\"\"\n"
    "  early_leave_weight: float = -2.0\n"
    "  \"\"\"Per-step penalty while waiting (phase==SIT, pre-go) with the seat\n"
    "  support lost (the policy tried to rise before the release).\"\"\"\n",
  ),
  # 2) obs term registration
  (
    "    if getattr(cfg, \"stage\", \"\") == \"rise_a\":\n"
    "      group.terms[\"rise_u\"] = ObservationTermCfg(func=smdp.rise_u, params={})\n",
    "    if getattr(cfg, \"stage\", \"\") == \"rise_a\":\n"
    "      group.terms[\"rise_u\"] = ObservationTermCfg(func=smdp.rise_u, params={})\n"
    "    if bool(getattr(cfg, \"wait_go_enabled\", False)):\n"
    "      # rise13: release signal; appended AFTER rise_u so it is the LAST\n"
    "      # obs column (hot-start expansion zero-pads the last columns).\n"
    "      group.terms[\"go_signal\"] = ObservationTermCfg(func=smdp.go_signal, params={})\n",
  ),
  # 3) reward registration
  (
    "    \"termination_penalty\": RewardTermCfg(\n"
    "      func=smdp.termination_penalty_flag, weight=-250.0, params={}\n"
    "    ),\n",
    "    \"termination_penalty\": RewardTermCfg(\n"
    "      func=smdp.termination_penalty_flag, weight=-250.0, params={}\n"
    "    ),\n"
    "    # rise13: waiting-period discipline. Zero unless wait_go_enabled\n"
    "    # (runtime guard inside the function). Grace 0.5 s covers the spawn\n"
    "    # contact flicker.\n"
    "    \"early_seat_leave\": RewardTermCfg(\n"
    "      func=smdp.early_seat_leave_penalty,\n"
    "      weight=-2.0,\n"
    "      params={\"grace_s\": 0.5, \"support_min\": 0.05},\n"
    "    ),\n",
  ),
], "config.py")

# ------------------------------------------------------------- rewards.py
rw = REPO / "sit_stand/mdp/rewards.py"
src = rw.read_text(encoding="utf-8")
shutil.copy(rw, str(rw) + ".q13bak")
if "def early_seat_leave_penalty" not in src:
  src += '''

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
'''
  rw.write_text(src, encoding="utf-8")
  print("[rewards.py] OK (early_seat_leave_penalty appended)")
else:
  print("[rewards.py] already present")

# --------------------------------------- evaluate_sit_stand.py (eval side)
ev = REPO / "scripts/evaluate_sit_stand.py"
patch(ev, [
  # 1) yaml restore for the new flags (before sync_reward_weights)
  (
    "    if \"stand_final_ref_bias\" in train_env_yaml:\n"
    "      _b = train_env_yaml[\"stand_final_ref_bias\"]\n"
    "      cfg.stand_final_ref_bias = dict(_b) if _b else {}\n"
    "      applied_from_training[\"stand_final_ref_bias\"] = \"training_env.yaml\"\n"
    "    sync_reward_weights(cfg)",
    "    if \"stand_final_ref_bias\" in train_env_yaml:\n"
    "      _b = train_env_yaml[\"stand_final_ref_bias\"]\n"
    "      cfg.stand_final_ref_bias = dict(_b) if _b else {}\n"
    "      applied_from_training[\"stand_final_ref_bias\"] = \"training_env.yaml\"\n"
    "    if \"wait_go_enabled\" in train_env_yaml:\n"
    "      cfg.wait_go_enabled = bool(train_env_yaml[\"wait_go_enabled\"])\n"
    "      applied_from_training[\"wait_go_enabled\"] = \"training_env.yaml\"\n"
    "    for _k in (\"wait_go_min_s\", \"wait_go_max_s\", \"early_leave_weight\"):\n"
    "      if _k in train_env_yaml:\n"
    "        try:\n"
    "          setattr(cfg, _k, float(train_env_yaml[_k]))\n"
    "        except Exception:\n"
    "          pass\n"
    "    sync_reward_weights(cfg)",
  ),
  # 2) spawn block: route the gate through go for rise13 checkpoints
  (
    "    _rs.params[\"preset_sit_hold\"] = True  # obs stay exactly as trained\n"
    "    _rs.params[\"seated_snapshot_file\"] = \"logs/stage1a/seated_snapshots_m399.npz\"\n"
    "    cfg.sit_hold_gate_s = float(args.long_target_s if args.long_target_s > 0.0 else 15.0)",
    "    _rs.params[\"preset_sit_hold\"] = True  # obs stay exactly as trained\n"
    "    _rs.params[\"seated_snapshot_file\"] = \"logs/stage1a/seated_snapshots_m399.npz\"\n"
    "    if bool(getattr(cfg, \"wait_go_enabled\", False)):\n"
    "      # rise13: the release signal itself carries the acceptance gate.\n"
    "      cfg.wait_go_fixed_s = float(args.long_target_s if args.long_target_s > 0.0 else 15.0)\n"
    "    else:\n"
    "      cfg.sit_hold_gate_s = float(args.long_target_s if args.long_target_s > 0.0 else 15.0)",
  ),
], "evaluate_sit_stand.py")

print("ALL PATCHES APPLIED")
