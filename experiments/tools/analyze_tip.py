import json

base = "/root/q1-training/q1-sit-stand-stool/eval_outputs"
rows = [json.loads(l) for l in open(base + "/smoke_long2/frame_logs/ep00.jsonl") if l.strip()]
print("frames", len(rows), "last_t", rows[-1]["t"], "terminal", rows[-1].get("terminal"))

# find first sit_ok run and print a coarse timeline
start = None
for r in rows:
    if r["sit_ok"]:
        start = r["t"]
        break
print("first sit_ok t =", start)

print("\n t     sit  dxy   sup   tilt  pitch   wy    lf    rf   px     pvx")
for r in rows:
    t = r["t"]
    if t < (start or 0) - 0.4:
        continue
    if int(round(t * 50)) % 10 != 0 and not r.get("terminal"):
        continue
    px = r.get("pelvis_local_xy_m", [0, 0])[0]
    pvx = r.get("pelvis_vel_w_m_s", [0, 0, 0])[0]
    print(
        "%5.2f  %d  %.3f %.2f  %.3f %+.3f %+.2f %5.1f %5.1f %+.3f %+.3f  %s"
        % (
            t,
            int(r["sit_ok"]),
            r["dxy"],
            r["support_frac"],
            r["torso_tilt_rad"],
            r.get("torso_pitch_signed_rad", 0.0),
            r.get("torso_angvel_w_y_rad_s", 0.0),
            r.get("left_foot_force_n") or 0.0,
            r.get("right_foot_force_n") or 0.0,
            px,
            pvx,
            r.get("terminal") or "",
        )
    )
