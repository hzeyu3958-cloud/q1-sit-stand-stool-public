"""rise13 fix 2: anchor the WAIT reference at each env's own seated pose.

Root cause found: during the wait the rise reference sat at the ANALYTIC
table seat (pelvis z 0.239) while the snapshot spawn is at 0.37 — a 13 cm
conflict. ref_tracking (+2.0/step) crushed the robot into the stool, so no
policy could hold the seat; the best PPO found was "leave the stool and
stand next to it" (support_frac 0 all wait, sit_ok never True).

Fix: while waiting (phase==SIT, pre-go) the reference IS the env's own
spawn pose (snapshot joints / pelvis local) — zero tracking error, a real
holdable pose. At go the ref switches back to the standard table-driven
rise path, which the m1245 lineage already rides from a 0.37 spawn.
"""
import shutil
from pathlib import Path

REPO = Path("/root/q1-training/q1-sit-stand-stool")


def patch(path: Path, edits, label: str):
  src = path.read_text(encoding="utf-8")
  shutil.copy(path, str(path) + ".q13bak2")
  for old, new in edits:
    assert old in src, f"[{label}] ANCHOR NOT FOUND:\n{old[:200]}"
    assert src.count(old) == 1, f"[{label}] NOT UNIQUE ({src.count(old)}x)"
    src = src.replace(old, new)
  path.write_text(src, encoding="utf-8")
  print(f"[{label}] OK ({len(edits)} edits)")


state = REPO / "sit_stand/mdp/state.py"
patch(state, [
  # 1) dataclass fields
  (
    "  go_frames: torch.Tensor           # [B] long release time in control frames\n",
    "  go_frames: torch.Tensor           # [B] long release time in control frames\n"
    "  snap_seated_joint_pos: torch.Tensor  # [B,nJ] env's own seated pose (wait ref anchor)\n"
    "  snap_seat_local: torch.Tensor        # [B,3] env's own seated pelvis local\n",
  ),
  # 2) state init
  (
    "    go_frames=torch.zeros(b, dtype=torch.long, device=dev),\n  )",
    "    go_frames=torch.zeros(b, dtype=torch.long, device=dev),\n"
    "    snap_seated_joint_pos=seated_init.clone(),\n"
    "    snap_seat_local=torch.zeros(b, 3, dtype=torch.float32, device=dev),\n  )",
  ),
  # 3) reset defaults (after the analytic seat_local assignment)
  (
    "  st.seat_local[env_ids] = seat_local\n",
    "  st.seat_local[env_ids] = seat_local\n"
    "  # rise13: default wait-ref anchor = the analytic seated pose (analytic\n"
    "  # spawns sit exactly there). Snapshot spawns overwrite it below.\n"
    "  st.snap_seated_joint_pos[env_ids] = st.seated_joint_pos[env_ids]\n"
    "  st.snap_seat_local[env_ids] = seat_local\n",
  ),
  # 4) snapshot spawns: anchor at the actual spawn pose (after reset_state)
  (
    "    st.seat_contact_time[_clock_ids] = snap_used[\"seat_contact_time\"]\n",
    "    st.seat_contact_time[_clock_ids] = snap_used[\"seat_contact_time\"]\n"
    "    if bool(getattr(getattr(env, \"cfg\", None), \"wait_go_enabled\", False)):\n"
    "      # Wait-ref anchor = the pose the robot actually spawns in (snapshot\n"
    "      # joints + spawn noise). Zero tracking error at t=0; a real pose\n"
    "      # model_399 held for 20 s with sit_ok.\n"
    "      _root = robot.data.root_link_pos_w[_clock_ids]\n"
    "      _stool = st.stool_pos[_clock_ids]\n"
    "      _sl = torch.zeros((len(_clock_ids), 3), device=dev)\n"
    "      _sl[:, 0] = _root[:, 0] - _stool[:, 0]\n"
    "      _sl[:, 1] = _root[:, 1] - _stool[:, 1]\n"
    "      _sl[:, 2] = _root[:, 2]\n"
    "      st.snap_seated_joint_pos[_clock_ids] = robot.data.joint_pos[_clock_ids].clone()\n"
    "      st.snap_seat_local[_clock_ids] = _sl\n",
  ),
  # 5) ref computation: waiting override (after ik overrides, before selection)
  (
    "  ref_j = torch.where(use_rise.unsqueeze(-1), rise_j, down_j)\n",
    "  if bool(getattr(getattr(env, \"cfg\", None), \"wait_go_enabled\", False)):\n"
    "    # rise13: while waiting (phase SIT, pre-go) hold the reference at the\n"
    "    # env's own seated pose. The analytic table seat is ~13 cm lower —\n"
    "    # tracking it crushed the robot into the stool. At go the ref returns\n"
    "    # to the standard table-driven rise path (already ridden from 0.37).\n"
    "    _waiting = (phase == PHASE_SIT) & (~st.go)\n"
    "    if bool(_waiting.any()):\n"
    "      rise_j = torch.where(_waiting.unsqueeze(-1), st.snap_seated_joint_pos, rise_j)\n"
    "      ref_up = torch.where(_waiting.unsqueeze(-1), st.snap_seat_local, ref_up)\n"
    "  ref_j = torch.where(use_rise.unsqueeze(-1), rise_j, down_j)\n",
  ),
], "state.py")

print("ALL PATCHES APPLIED")
