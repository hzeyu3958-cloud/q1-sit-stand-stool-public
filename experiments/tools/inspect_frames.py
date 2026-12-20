import json, statistics, sys

path = sys.argv[1] if len(sys.argv) > 1 else "eval_outputs/smoke_long2/frame_logs/ep00.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
print("frames", len(rows))
r0 = rows[min(200, len(rows) - 1)]
print("sample:", {k: r0.get(k) for k in ["t", "left_foot_force_n", "right_foot_force_n", "left_foot_contacts", "right_foot_contacts", "pelvis_local_xy_m", "pelvis_vel_w_m_s", "torso_pitch_signed_rad", "torso_angvel_w_y_rad_s", "joint_target_rad", "joint_actual_rad"]})
sit = [r for r in rows if r.get("sit_ok")]
print("n sit frames", len(sit))
for name in ["left_foot_force_n", "right_foot_force_n"]:
    vals = [r[name] for r in sit if r.get(name) is not None]
    if vals:
        vals_s = sorted(vals)
        print(name, "min", round(min(vals), 2), "p10", round(vals_s[len(vals) // 10], 2), "median", round(statistics.median(vals), 2), "max", round(max(vals), 2))
print("last 20 frames:")
for r in rows[-20:]:
    print(
        f"{r['t']:.2f} sit={int(r['sit_ok'])} feet={int(r['both_feet'])} "
        f"lf={r['left_foot_force_n']:.1f}/{r['right_foot_force_n']:.1f} "
        f"tilt={r['torso_tilt_rad']:.3f} pitch={r['torso_pitch_signed_rad']:.3f} "
        f"wy={r['torso_angvel_w_y_rad_s']:.2f} sup={r['support_frac']:.2f}"
    )
