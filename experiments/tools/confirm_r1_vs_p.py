#!/usr/bin/env python
"""Independent-seed (123) 20-episode comparison: P2 best (old ref) vs R1 mid
(new symmetric sagittal ref). No training."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/q1-training/q1-sit-stand-stool")
PY = "/root/miniconda3/envs/q1-train/bin/python"
OUT = ROOT / "logs/stage1r"
P = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-20_16-41-22_s1p_t04_P2_o3_slipyaw_strong_150/model_2160.pt"
R = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_13-11-49_s1r_t01_lam100ref_150/model_2280.pt"
JOBS = [("confirm_p2160_s123", P), ("confirm_r1_2280_s123", R)]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "confirm.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    for tag, ck in JOBS:
        out_dir = ROOT / "eval_outputs" / f"s1r_{tag}"
        if (out_dir / "eval_results.json").exists():
            log(f"{tag}: exists, skip")
        else:
            log(f"{tag}: start ckpt={ck}")
            t0 = time.time()
            cmd = [PY, "-u", "scripts/evaluate_sit_stand.py", "--checkpoint", str(ck), "--stage", "sit",
                   "--episodes", "20", "--seed", "123", "--render", "false",
                   "--episode-length-s", "20.0", "--long-target-s", "15.0",
                   "--out-dir", str(out_dir), "--no-frame-log"]
            with (OUT / f"{tag}.log").open("w", encoding="utf-8") as fh:
                rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
            log(f"{tag}: rc={rc} elapsed={time.time()-t0:.0f}s")
            if rc != 0:
                continue
        res = json.loads((out_dir / "eval_results.json").read_text(encoding="utf-8"))
        m = {k: res.get(k) for k in ("success_count", "episodes", "hold_pass_count", "hold_15s_reached_count",
                                      "median_long_sit_max_duration", "max_long_sit_max_duration",
                                      "failure_reason_counts")}
        log(f"{tag}: {m}")
    log("confirm done")


if __name__ == "__main__":
    main()
