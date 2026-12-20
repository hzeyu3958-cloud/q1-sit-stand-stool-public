import re
from pathlib import Path

root = Path("/root/q1-training/q1-sit-stand-stool/logs/rsl_rl/q1_sit_stand_stool")
keys = (
    "stop_after_achieved", "support_reward_require_sit_ok", "load_scale",
    "deficit_target", "foot_unload_min_frac", "load_dense", "sit_progress",
    "load_deficit", "backward_pitch_angvel",
)
for d in (
    "2026-12-17_02-25-48_overnight_t30_C2_base_cont20",
    "2026-12-16_19-44-35_r4_A_100",
):
    p = root / d / "params" / "env.yaml"
    txt = p.read_text(errors="replace")
    print("---", d)
    for k in keys:
        hits = re.findall(rf"^\s*{k}\s*:\s*(.+)$", txt, re.M)
        print("   %-32s %s" % (k, hits[:3]))
