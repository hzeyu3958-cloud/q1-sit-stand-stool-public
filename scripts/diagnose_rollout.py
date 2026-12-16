#!/usr/bin/env python
"""Replay one fixed-layout episode and log the imbalance time series.

Designed for the 100-iter review (Q1_坐凳100轮_复核与下一步.md):
  * replays either a trained checkpoint policy or pure reference (empty
    --checkpoint => zero action, i.e. q_target = reference pose only);
  * logs per control step: torso fore-aft pitch & pitch rate, pelvis height /
    local position, left/right foot contact, seat contact / support fraction /
    support_ok, sit_frames, phase, wrist-to-stool minimum distance;
  * rebuilds contacts with MuJoCo (mj_model from the same env) per frame to
    record first collision time / body part / stool geom;
  * saves a JSON with all rows and a summary focused on 1.0-1.7 s.

Example:
  python scripts/diagnose_rollout.py --checkpoint logs/.../model_99.pt \
      --stage sit --seconds 3.0 --out logs/checks/replay_model99.json
  python scripts/diagnose_rollout.py --checkpoint "" --stage sit \
      --seconds 3.0 --out logs/checks/replay_reference.json
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402

import sit_stand  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from sit_stand.config import SitStandEnvCfg, apply_stage_defaults  # noqa: E402
from sit_stand.mdp.state import compute_metrics, get_state  # noqa: E402


@dataclass
class Args:
  checkpoint: str = ""  # empty -> zero action (reference playback)
  stage: str = "sit"
  seconds: float = 3.0
  seed: int = 42
  out: str = "logs/checks/replay.json"
  render: str = "false"
  task_id: str = "Q1-SitStand-Stool-v0"


def _torso_pitch(quat: torch.Tensor) -> tuple[float, float]:
  """Fore-aft pitch (rad) of torso +x? returns (pitch, up_x/up_z based)."""
  w, x, y, z = [float(v) for v in quat]
  up_x = 2.0 * (x * z + w * y)
  up_z = 1.0 - 2.0 * (x * x + y * y)
  return math.atan2(up_x, up_z), up_z


def main() -> None:
  args = tyro.cli(Args)
  render = args.render.lower() in ("true", "1", "yes")
  cfg = load_env_cfg(args.task_id)
  assert isinstance(cfg, SitStandEnvCfg)
  apply_stage_defaults(cfg, args.stage)
  cfg.scene.num_envs = 1
  cfg.auto_reset = False
  cfg.seed = args.seed
  for g in cfg.observations.values():
    g.enable_corruption = False
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array" if render else None)
  robot = env.scene["robot"]
  policy = None
  if args.checkpoint:
    env_wrapped = RslRlVecEnvWrapper(env)
    tmp_dir = ROOT / "logs" / "checks" / "_diag_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    agent_cfg = load_rl_cfg(args.task_id)
    runner = MjlabOnPolicyRunner(env_wrapped, asdict(agent_cfg), str(tmp_dir), device)
    runner.load(args.checkpoint)
    policy = runner.alg.get_policy()
    policy.eval()

  # MuJoCo host mirror for contact / distance queries (mjl data is stale).
  mj_model = env.sim.mj_model
  mj_data = mujoco.MjData(mj_model)
  torso_idx = list(robot.body_names).index("torso_link")
  torso_quat_idx = torso_idx
  try:
    action_term = env.action_manager.get_term("joint_pos")
  except Exception:
    action_term = None

  def geom_body_name(gid: int) -> str:
    bid = int(mj_model.geom_bodyid[gid])
    return mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""

  stool_geoms = [
    i for i in range(mj_model.ngeom)
    if "stool" in geom_body_name(i)
  ]
  wrist_geoms = [
    i for i in range(mj_model.ngeom)
    if "wrist" in geom_body_name(i)
  ]
  seat_geom_id = None
  for g in stool_geoms:
    nm = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    if "seat_geom" in nm:
      seat_geom_id = g
      break
  if seat_geom_id is None and stool_geoms:
    seat_geom_id = stool_geoms[0]

  # Precompute local vertices of wrist collision geoms for distance approx.
  # Wrist_yaw_link collision geoms are BOX (fist) primitives: use their 8
  # corners; do NOT approximate by a bounding sphere (overstates contact).
  wrist_verts: list[tuple[int, np.ndarray, float]] = []
  for g in wrist_geoms:
    gtype = int(mj_model.geom_type[g])
    if gtype == mujoco.mjtGeom.mjGEOM_MESH:
      mid = int(mj_model.geom_dataid[g])
      adr = int(mj_model.mesh_vertadr[mid])
      num = int(mj_model.mesh_vertnum[mid])
      verts = np.array(mj_model.mesh_vert[adr:adr + num], dtype=np.float64)
      wrist_verts.append((g, verts, 0.0))
    elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
      sx, sy, sz = [float(v) for v in mj_model.geom_size[g]]
      corners = np.array(
        [[sx * i, sy * j, sz * k]
         for i in (-1.0, 1.0) for j in (-1.0, 1.0) for k in (-1.0, 1.0)],
        dtype=np.float64,
      )
      wrist_verts.append((g, corners, 0.0))
    elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
      wrist_verts.append((g, np.zeros((1, 3), dtype=np.float64), float(mj_model.geom_size[g][0])))
    else:
      wrist_verts.append((g, np.zeros((1, 3), dtype=np.float64), float(mj_model.geom_rbound[g])))

  def wrist_seat_distance() -> float:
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

  frames = []
  rows = []
  try:
    obs, _ = env_wrapped.reset() if policy is not None else env.reset()
    dt = float(env.step_dt)
    n_steps = int(round(args.seconds / dt))
    prev_pitch = None
    first_contact = None
    first_contact_by_part: dict[str, dict] = {}
    foot_off_time = None
    support_ok_time = None
    min_wrist_dist = float("inf")
    min_wrist_dist_t = None
    first_wrist_contact = None
    sit_frames_max = 0
    term_names = [n for n in env.termination_manager.active_terms if n != "time_out"]
    # host-mirror fist-support geometry (trial task only; zeros on base task)
    hand_contact_frames = {"left": 0, "right": 0}
    hand_force_peak = {"left": 0.0, "right": 0.0}
    hand_force_sum = {"left": 0.0, "right": 0.0}
    hand_force_contact_frames = {"left": 0, "right": 0}
    min_edge_margin = None
    max_slip = {"left": 0.0, "right": 0.0}
    contact_start_local = {"left": None, "right": None}
    seat_size = (
      np.array(mj_model.geom_size[seat_geom_id], dtype=np.float64)
      if seat_geom_id is not None else None
    )

    for step in range(n_steps):
      t = round((step + 1) * dt, 3)  # end-of-step physical time (one step after action)
      with torch.no_grad():
        if policy is not None:
          actions = policy(obs)
        else:
          actions = torch.zeros((1, env.action_manager.total_action_dim), device=device)
      if policy is not None:
        obs_next, rewards, dones, extras = env_wrapped.step(actions)
        obs = obs_next
      else:
        env.step(actions)
      m = compute_metrics(env)
      st = get_state(env)

      # --- host mirror: contacts & distances -------------------------------
      qpos = env.sim.data.qpos[0].detach().cpu().numpy()
      qvel = env.sim.data.qvel[0].detach().cpu().numpy()
      mj_data.qpos[:] = qpos
      mj_data.qvel[:] = qvel
      mocap = env.sim.data.mocap_pos[0].detach().cpu().numpy()
      try:
        mj_data.mocap_pos[:] = np.asarray(mocap).reshape(mj_data.mocap_pos.shape)
        if hasattr(env.sim.data, "mocap_quat") and mj_data.mocap_quat.size:
          mq = env.sim.data.mocap_quat[0].detach().cpu().numpy()
          mj_data.mocap_quat[:] = np.asarray(mq).reshape(mj_data.mocap_quat.shape)
      except Exception:
        pass
      mujoco.mj_forward(mj_model, mj_data)

      contacts = []
      step_wrist_seat_local = {"left": None, "right": None}
      for ci in range(mj_data.ncon):
        c = mj_data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = geom_body_name(g1), geom_body_name(g2)
        if ("stool" in b1) ^ ("stool" in b2):
          robot_body = b1 if "stool" in b2 else b2
          stool_geom_id = g1 if "stool" in b1 else g2
          stool_geom = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, stool_geom_id)
          part = robot_body.replace("robot/", "")
          cdict = {"part": part, "stool_geom": stool_geom, "dist": round(float(c.dist), 5)}
          if "wrist" in part and seat_geom_id is not None and stool_geom_id == seat_geom_id:
            # contact position in the seat-local frame -> edge margin & slip
            pos_w = np.array(c.pos, dtype=np.float64)
            sr = mj_data.geom_xmat[seat_geom_id].reshape(3, 3)
            sp = mj_data.geom_xpos[seat_geom_id]
            local = sr.T @ (pos_w - sp)
            edge_margin = float(min(
              seat_size[0] - abs(local[0]), seat_size[1] - abs(local[1])
            ))
            cdict["seat_local_xy"] = [round(float(local[0]), 5), round(float(local[1]), 5)]
            cdict["edge_margin_m"] = round(edge_margin, 5)
            if min_edge_margin is None or edge_margin < min_edge_margin:
              min_edge_margin = edge_margin
            side = "left" if "left" in part else "right"
            step_wrist_seat_local[side] = local[:2].copy()
          contacts.append(cdict)
          if first_contact is None:
            first_contact = {"t": t, "part": part, "stool_geom": stool_geom, "dist": round(float(c.dist), 5)}
          if part not in first_contact_by_part:
            first_contact_by_part[part] = {"t": t, "stool_geom": stool_geom, "dist": round(float(c.dist), 5)}
          if "wrist" in part and first_wrist_contact is None:
            first_wrist_contact = {"t": t, "part": part, "stool_geom": stool_geom, "dist": round(float(c.dist), 5)}
      for side in ("left", "right"):
        cur = step_wrist_seat_local[side]
        if cur is not None:
          hand_contact_frames[side] += 1
          if contact_start_local[side] is None:
            contact_start_local[side] = cur.copy()
          slip = float(np.linalg.norm(cur - contact_start_local[side]))
          if slip > max_slip[side]:
            max_slip[side] = slip
        else:
          contact_start_local[side] = None

      wd_geom = wrist_seat_distance()
      # Actual wrench contact penalties (negative = penetration) from MuJoCo.
      wd_contacts = [c["dist"] for c in contacts if "wrist" in c["part"]]
      wd = min([wd_geom] + wd_contacts) if (wd_geom is not None or wd_contacts) else float("nan")
      if wd < min_wrist_dist:
        min_wrist_dist = wd
        min_wrist_dist_t = t

      pitch, up_z = _torso_pitch(robot.data.body_link_quat_w[0, torso_quat_idx].detach().cpu())
      diff_rate = 0.0 if prev_pitch is None else (pitch - prev_pitch) / dt
      prev_pitch = pitch
      # Two angular-rate conventions recorded separately:
      #  * angle-difference rate from torso pitch (signed, forward +=lean +x)
      #  * world-frame torso angular velocity about +y read by the reward
      #    (`backward_pitch_angvel_penalty`: forward pitch = +w_y)
      #  * base-frame angular velocity exposed to the actor (base_ang_vel obs)
      world_w = (
        robot.data.body_link_ang_vel_w[0, torso_idx].detach().cpu().numpy()
      )
      base_w = (
        robot.data.root_link_ang_vel_b[0].detach().cpu().numpy()
      )
      world_rate_deg = math.degrees(float(world_w[1]))
      diff_rate_deg = math.degrees(diff_rate)

      left_foot = bool(m["left_foot"][0].item())
      right_foot = bool(m["right_foot"][0].item())
      if foot_off_time is None and not (left_foot and right_foot):
        foot_off_time = t
      support_ok = bool(m["support_ok"][0].item())
      if support_ok and support_ok_time is None:
        support_ok_time = t
      sit_frames = int(st.sit_frames[0].item())
      sit_frames_max = max(sit_frames_max, sit_frames)

      reasons = []
      for name in term_names:
        if bool(env.termination_manager.get_term(name)[0].item()):
          reasons.append(name)
      lf = float(m.get("left_fist_support_force", torch.zeros(1))[0].item())
      rf = float(m.get("right_fist_support_force", torch.zeros(1))[0].item())
      for side, val in (("left", lf), ("right", rf)):
        if val > hand_force_peak[side]:
          hand_force_peak[side] = val
        hand_force_sum[side] += val
        if val > 0.0:
          hand_force_contact_frames[side] += 1
      row = {
        "t": t,
        "torso_pitch_deg": round(math.degrees(pitch), 2),
        "torso_pitch_rate_deg_s": round(diff_rate_deg, 2),
        "torso_pitch_rate_diff_deg_s": round(diff_rate_deg, 2),
        "torso_pitch_rate_world_deg_s": round(world_rate_deg, 2),
        "backward_pitch_rate_diff_deg_s": round(max(-diff_rate_deg, 0.0), 2),
        "backward_pitch_rate_world_deg_s": round(max(-world_rate_deg, 0.0), 2),
        "base_ang_vel_b_deg_s": [round(math.degrees(float(v)), 2) for v in base_w],
        "pelvis_z": round(float(m["pelvis_z"][0].item()), 4),
        "pelvis_local_x": round(float(m["pelvis_local"][0, 0].item()), 4),
        "ref_err_x": round(float(m["ref_err"][0, 0].item()), 4),
        "ref_err_y": round(float(m["ref_err"][0, 1].item()), 4),
        "ref_err_z": round(float(m["ref_err"][0, 2].item()), 4),
        "torso_tilt_deg": round(math.degrees(float(m["torso_tilt"][0].item())), 2),
        "down_progress": round(float(st.down_progress[0].item()), 4),
        "elbow_raw_target_rad": (
          [round(float(v), 4) for v in action_term.elbow_raw_target_last[0].detach().cpu().numpy()]
          if action_term is not None and hasattr(action_term, "elbow_raw_target_last") else None
        ),
        "elbow_safe_target_rad": (
          [round(float(v), 4) for v in action_term.elbow_safe_target_last[0].detach().cpu().numpy()]
          if action_term is not None and hasattr(action_term, "elbow_safe_target_last") else None
        ),
        "elbow_target_limited": (
          [bool(v) for v in action_term.elbow_target_limited_last[0].detach().cpu().numpy()]
          if action_term is not None and hasattr(action_term, "elbow_target_limited_last") else None
        ),
        "left_foot": left_foot,
        "right_foot": right_foot,
        "seat_contact": bool(m["seat_contact"][0].item()),
        "support_frac": round(float(m["support_frac"][0].item()), 4),
        "support_ok": support_ok,
        "sit_ok": bool(m["sit_ok"][0].item()),
        "fist_assist_enabled": bool(m.get("fist_assist_enabled", False)),
        "left_fist_contact": bool(m.get("left_fist_contact", torch.zeros(1, dtype=torch.bool))[0].item()),
        "right_fist_contact": bool(m.get("right_fist_contact", torch.zeros(1, dtype=torch.bool))[0].item()),
        "left_fist_support_force_N": round(lf, 3),
        "right_fist_support_force_N": round(rf, 3),
        "fist_support_force_N": round(lf + rf, 3),
        "sit_frames": sit_frames,
        "phase": int(st.phase[0].item()),
        "forbidden": bool(m["forbidden_torso_contact"][0].item() or m["forbidden_leg_contact"][0].item()),
        "wrist_min_dist_m": None if not math.isfinite(wd) else round(wd, 5),
        "wrist_geom_dist_m": None if not math.isfinite(wd_geom) else round(wd_geom, 5),
        "wrist_contact_penetration_m": min(wd_contacts) if wd_contacts else None,
        "stool_contacts": contacts,
        "terminal": reasons,
      }
      rows.append(row)
      if render:
        frames.append(env.render())
      if reasons or bool(env.reset_buf[0].item()):
        break

    # ---- summary ---------------------------------------------------------
    window = [r for r in rows if 1.0 <= r["t"] <= 1.7]

    def _peak_backward(rows_sel, key):
      vals = [r[key] for r in rows_sel if r.get(key) is not None]
      return round(max(vals), 2) if vals else None

    t_sup = support_ok_time
    if t_sup is None and rows:
      # Fallback: first row with support_ok True
      for r in rows:
        if r.get("support_ok"):
          t_sup = r["t"]
          break
    if t_sup is not None:
      before = [r for r in rows if t_sup - 0.2001 <= r["t"] < t_sup]
      after = [r for r in rows if t_sup < r["t"] <= t_sup + 0.2001]
      after_02 = [r for r in rows if t_sup <= r["t"] <= t_sup + 0.2001]
      last = rows[-1] if rows else {}
    else:
      before, after, after_02, last = [], [], [], (rows[-1] if rows else {})
    rate_summary = {
      "support_ok_first_t_s": t_sup,
      "world_vs_diff_note": (
        "torso_pitch_rate_diff_deg_s = angle difference (forward lean +); "
        "torso_pitch_rate_world_deg_s = world-frame torso w_y (forward = +); "
        "backward_* = max(-rate, 0); base_ang_vel_b_deg_s = actor obs frame."
      ),
      "pre_support_0.2s_window_s": (
        [round(t_sup - 0.2, 3), round(t_sup, 3)] if t_sup is not None else None
      ),
      "post_support_0.2s_window_s": (
        [round(t_sup, 3), round(t_sup + 0.2, 3)] if t_sup is not None else None
      ),
      "pre_support_peak_backward_diff_deg_s": _peak_backward(
        before, "backward_pitch_rate_diff_deg_s"
      ),
      "pre_support_peak_backward_world_deg_s": _peak_backward(
        before, "backward_pitch_rate_world_deg_s"
      ),
      "post_support_peak_backward_diff_deg_s": _peak_backward(
        after_02, "backward_pitch_rate_diff_deg_s"
      ),
      "post_support_peak_backward_world_deg_s": _peak_backward(
        after_02, "backward_pitch_rate_world_deg_s"
      ),
      "last_backward_diff_deg_s": last.get("backward_pitch_rate_diff_deg_s"),
      "last_backward_world_deg_s": last.get("backward_pitch_rate_world_deg_s"),
      "support_frames": sum(1 for r in rows if r.get("support_ok")),
      "support_frames_with_both_feet": sum(
        1 for r in rows if r.get("support_ok") and r.get("left_foot") and r.get("right_foot")
      ),
      "support_frames_with_sit_ok": sum(
        1 for r in rows if r.get("support_ok") and r.get("sit_ok")
      ),
      "support_frames_in_phase_sit": sum(
        1 for r in rows if r.get("support_ok") and int(r.get("phase", -1)) == 2
      ),
    }
    hand_summary = {
      "task_id": args.task_id,
      "fist_assist_enabled": bool(getattr(cfg, "fist_assist_enabled", False)),
      "hand_contact_frames": hand_contact_frames,
      "hand_support_force_peak_N": {
        k: round(v, 3) for k, v in hand_force_peak.items()
      },
      "hand_support_force_mean_on_force_frames_N": {
        k: (
          round(hand_force_sum[k] / hand_force_contact_frames[k], 3)
          if hand_force_contact_frames[k] > 0 else 0.0
        )
        for k in ("left", "right")
      },
      "hand_support_force_total_peak_N": round(
        hand_force_peak["left"] + hand_force_peak["right"], 3
      ),
      "min_seat_edge_margin_m": (
        None if min_edge_margin is None else round(min_edge_margin, 5)
      ),
      "max_slip_m": {k: round(v, 5) for k, v in max_slip.items()},
      "host_wrist_seat_contact_frames": hand_contact_frames,
      "note": (
        "Hand force from task contact sensor (upward netforce); edge margin & "
        "slip from host MuJoCo contact position in seat-local frame "
        "(seat half sizes 0.17 x 0.21 m). Frames with contact may be zero."
      ),
    }
    summary = {
      "checkpoint": args.checkpoint or "(zero action / reference only)",
      "stage": args.stage,
      "seed": args.seed,
      "time_convention": "t = (step + 1) * dt (end-of-step physical time)",
      "angular_rate_summary": rate_summary,
      "hand_metrics": hand_summary,
      "steps": len(rows),
      "duration_s": round(rows[-1]["t"], 3) if rows else 0.0,
      "first_contact": first_contact,
      "first_contact_by_part": first_contact_by_part,
      "first_wrist_contact": first_wrist_contact,
      "min_wrist_dist_m": None if not math.isfinite(min_wrist_dist) else round(min_wrist_dist, 4),
      "min_wrist_dist_t": min_wrist_dist_t,
      "foot_off_time_s": foot_off_time,
      "support_ok_first_t_s": support_ok_time,
      "sit_frames_max": sit_frames_max,
      "max_backward_pitch_deg": round(min((r["torso_pitch_deg"] for r in rows), default=0.0), 2),
      "max_forward_pitch_deg": round(max((r["torso_pitch_deg"] for r in rows), default=0.0), 2),
      "terminal": rows[-1]["terminal"] if rows else [],
      "final_t": rows[-1]["t"] if rows else None,
      "window_1.0_1.7s": [
        {
          k: r[k]
          for k in (
            "t", "torso_pitch_deg", "torso_pitch_rate_deg_s",
            "torso_pitch_rate_world_deg_s", "backward_pitch_rate_diff_deg_s",
            "backward_pitch_rate_world_deg_s", "pelvis_z",
            "left_foot", "right_foot", "support_frac", "support_ok",
            "sit_ok", "sit_frames", "phase", "wrist_min_dist_m", "terminal",
          )
        }
        for r in window
      ],
      "rows": rows,
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
      out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in summary.items() if k not in ("rows", "window_1.0_1.7s")})
    print("saved ->", out_path)
    if render and frames:
      import imageio.v2 as imageio
      vid = out_path.with_suffix(".mp4")
      w = imageio.get_writer(str(vid), fps=int(round(1.0 / dt)), macro_block_size=1)
      for fr in frames:
        w.append_data(np.asarray(fr))
      w.close()
      print("video ->", vid)
  finally:
    env.close()


if __name__ == "__main__":
  main()
