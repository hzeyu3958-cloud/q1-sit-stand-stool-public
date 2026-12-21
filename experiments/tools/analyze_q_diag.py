#!/usr/bin/env python
"""Diagnose the last 4 s of the Q-round frame-log eval (记录 17:06 audit).

Question: in the last seconds before a tilt collapse, is the policy
*actively giving up* (PD target / residual moving backwards) or is it
*passively losing* (target roughly unchanged, pitch drifting down while the
actual joints follow)? Also report weight transfer (support_frac, foot force)
and pitch / pitch-rate over the window.

Usage:
  python analyze_q_diag.py [diag_dir]
Default diag_dir:
  /root/q1-training/q1-sit-stand-stool/eval_outputs/s1q_diag_pbest_frames
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT_DIR = Path(
    "/root/q1-training/q1-sit-stand-stool/eval_outputs/s1q_diag_pbest_frames"
)
HIP = ["left_hip_pitch_joint", "right_hip_pitch_joint"]
KNEE = ["left_knee_joint", "right_knee_joint"]
ANK = ["left_ankle_pitch_joint", "right_ankle_pitch_joint"]
KEY = HIP + KNEE + ANK


def mean(xs):
    return sum(xs) / max(len(xs), 1)


def fmt(x, nd=3):
    return None if x is None else round(x, nd)


def profile(rows, t0, t1, joint):
    sel = [r for r in rows if t0 <= r["t"] <= t1]
    if not sel:
        return None
    tg = [r["joint_all_target_rad"][joint] for r in sel if r.get("joint_all_target_rad")]
    ac = [r["joint_all_actual_rad"][joint] for r in sel if r.get("joint_all_actual_rad")]
    if not tg or not ac:
        return None
    return {
        "target_mean": mean(tg),
        "actual_mean": mean(ac),
        "pd_err_mean": mean([a - b for a, b in zip(tg, ac)]),
        "target_last": tg[-1],
        "actual_last": ac[-1],
    }


def main() -> None:
    diag = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    res_path = diag / "eval_results.json"
    if not res_path.exists():
        print(f"missing {res_path}")
        return
    res = json.loads(res_path.read_text(encoding="utf-8"))
    eps = {int(e["episode"]): e for e in res.get("episodes_detail", [])}
    fl_dir = diag / "frame_logs"
    print(f"diag dir: {diag}")
    print(f"pass: {res.get('success_count')}/{res.get('episodes')}  "
          f"median_max={res.get('median_long_sit_max_duration')}  "
          f"max={res.get('max_long_sit_max_duration')}")
    print()
    for fp in sorted(fl_dir.glob("ep*.jsonl")):
        ep = int(fp.stem[2:])
        e = eps.get(ep, {})
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows:
            continue
        t_end = rows[-1]["t"]
        pre = [r for r in rows if 12.0 <= r["t"] <= max(12.0, t_end - 4.0)]
        last = [r for r in rows if r["t"] >= t_end - 4.0]
        tag = "PASS" if e.get("success") else "FAIL"
        print(f"== ep{ep:02d} {tag} long_max={e.get('long_sit_max_duration')} t_end={t_end}")
        if pre and last:
            print("   t_window        pitch_start -> end (rad)   pitch_rate(mean)   support_frac_start->end    feetF L/R end (N)")
            for label, seg in (("12s..-(4s)", pre), ("last4s", last)):
                p0, p1 = seg[0], seg[-1]
                print(f"   {label:12s}  {p0.get('torso_pitch_signed_rad'):+.3f} -> {p1.get('torso_pitch_signed_rad'):+.3f}"
                      f"      {mean([r.get('torso_angvel_w_y_rad_s', 0.0) for r in seg]):+.4f}"
                      f"        {p0.get('support_frac'):.2f} -> {p1.get('support_frac'):.2f}"
                      f"        {p1.get('left_foot_force_n')}/{p1.get('right_foot_force_n')}")
            # split last 4s in 4 one-second bins to see the trend
            print("   last 4s bins (pitch | hip_pd_err L/R | knee_pd_err L/R | ankle_pd_err L/R | hip_target L/R | support):")
            bins = [(t_end - 4 + i, t_end - 4 + i + 1) for i in range(4)]
            for b0, b1 in bins:
                sel = [r for r in rows if b0 <= r["t"] < b1]
                if not sel:
                    continue
                p = mean([r["torso_pitch_signed_rad"] for r in sel])
                he = [mean([r["joint_all_target_rad"][j] - r["joint_all_actual_rad"][j] for r in sel]) for j in HIP]
                ke = [mean([r["joint_all_target_rad"][j] - r["joint_all_actual_rad"][j] for r in sel]) for j in KNEE]
                ae = [mean([r["joint_all_target_rad"][j] - r["joint_all_actual_rad"][j] for r in sel]) for j in ANK]
                ht = [mean([r["joint_all_target_rad"][j] for r in sel]) for j in HIP]
                sf = mean([r["support_frac"] for r in sel])
                print(f"     {b0:5.1f}-{b1:5.1f}: pitch={p:+.4f} | hipErr={he[0]:+.4f}/{he[1]:+.4f} | "
                      f"kneeErr={ke[0]:+.4f}/{ke[1]:+.4f} | ankleErr={ae[0]:+.4f}/{ae[1]:+.4f} | "
                      f"hipTgt={ht[0]:+.4f}/{ht[1]:+.4f} | sup={sf:.2f}")
            # key deltas: target vs actual change in last 4 s (rad)
            def d(j, field):
                return last[-1][field][j] - last[0][field][j]
            print("   Δ over last4s (target / actual, rad):")
            for j in KEY:
                print(f"     {j:28s} target {d(j, 'joint_all_target_rad'):+.4f}   actual {d(j, 'joint_all_actual_rad'):+.4f}")
            # residual proxy: change of joint_all_target minus reference is unavailable
            print()
    print("Note: pd_err = target - actual (positive means actuator target is more positive than actual).")
    print("      Active give-up would show hip_pitch target moving backward (more negative) while pitch falls;")
    print("      passive collapse shows target ~flat and actual following pitch down.")


if __name__ == "__main__":
    main()
