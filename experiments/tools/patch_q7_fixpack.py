"""Patch: 实验结论 2026-12-23 00:23 fix package.

P1 rewards.py  : +stand_drift_penalty (deadzone 3cm, -50/m, cap -5, STAND_FINAL only)
                 +termination_penalty_flag (1.0 on any non-timeout term step)
P2 config.py   : +stand_final_bias_enabled flag; guard rise_a bias block with it;
                 register stand_drift (w=1.0) and termination_penalty (w=-250)
Run inside WSL repo. Backs up each file to *.bak_q7.
"""
import shutil
from pathlib import Path

REPO = Path("/root/q1-training/q1-sit-stand-stool")


def patch(rel: str, subs: list[tuple[str, str]]):
    p = REPO / rel
    src = p.read_text()
    bak = p.with_suffix(p.suffix + ".bak_q7")
    if not bak.exists():
        shutil.copy(p, bak)
    for old, new in subs:
        if old not in src:
            raise SystemExit(f"[FAIL] anchor not found in {rel}:\n---\n{old[:200]}\n---")
        if src.count(old) != 1:
            raise SystemExit(f"[FAIL] anchor not unique ({src.count(old)}x) in {rel}:\n---\n{old[:200]}\n---")
        src = src.replace(old, new)
    p.write_text(src)
    print(f"[OK] {rel} patched ({len(subs)} subs)")


# ---------- P1: rewards.py ----------
NEW_FUNCS = '''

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
'''

patch("sit_stand/mdp/rewards.py", [
    (
        "def forbidden_contact_penalty(env) -> torch.Tensor:",
        NEW_FUNCS.strip() + "\n\n\ndef forbidden_contact_penalty(env) -> torch.Tensor:",
    ),
])

# ---------- P2: config.py ----------
patch("sit_stand/config.py", [
    # field: bias enable switch
    (
        "  stand_final_ref_bias: dict = field(default_factory=dict)",
        "  stand_final_bias_enabled: bool = True\n"
        "  \"\"\"记录 2026-12-23: canonical bias is TOXIC (true no-bias 1147\n"
        "  control = 35/64 success vs 0 with bias). rise11+ trains with this\n"
        "  OFF via --env.stand-final-bias-enabled=False.\"\"\"\n"
        "  stand_final_ref_bias: dict = field(default_factory=dict)",
    ),
    # guard the rise_a bias block in sync_reward_weights
    (
        '  if getattr(cfg, "stage", "") == "rise_a":\n'
        "    # 2026-12-22 实验结论: static gravity-compensation bias baked into",
        '  if getattr(cfg, "stage", "") == "rise_a" and getattr(\n'
        '    cfg, "stand_final_bias_enabled", True\n'
        "  ):\n"
        "    # 2026-12-22 实验结论: static gravity-compensation bias baked into",
    ),
    # register the two new terms after stand_hold
    (
        '    "stand_hold": RewardTermCfg(func=smdp.stand_hold_reward, weight=w.stand_hold, params={}),',
        '    "stand_hold": RewardTermCfg(func=smdp.stand_hold_reward, weight=w.stand_hold, params={}),\n'
        "    # 记录 2026-12-23: post-stand pelvis drift penalty (deadzone 3 cm,\n"
        "    # -1.0/step @5 cm, -4.5/step @12 cm, cap -5.0) + failure termination\n"
        "    # penalty -250 (kills the die-and-re-earn-208 loop). Fixed weights,\n"
        "    # intentionally NOT routed through RewardWeightsCfg.\n"
        "    \"stand_drift\": RewardTermCfg(\n"
        "      func=smdp.stand_drift_penalty,\n"
        "      weight=1.0,\n"
        "      params={\"deadzone\": 0.03, \"scale\": 50.0, \"max_penalty\": 5.0},\n"
        "    ),\n"
        "    \"termination_penalty\": RewardTermCfg(\n"
        "      func=smdp.termination_penalty_flag, weight=-250.0, params={}\n"
        "    ),",
    ),
])

print("[DONE] all patches applied")
