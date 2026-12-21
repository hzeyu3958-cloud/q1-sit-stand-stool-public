#!/usr/bin/env python
"""R1 trial: fine-tune the best checkpoint (P2 model_2160) with the
measured symmetric sagittal reference (lambda=1 from the lambda scan).

Gate rationale (记录 2026-12-20/21): lambda scan showed pitch decline
10-16 s slows with lambda (-0.0104 -> -0.0064 rad/s), so the reference
drives the slow pitch drift -> from-scratch line worth it, and a short
lambda-blend continuation in the old basin is allowed first.

Only ONE variable changed vs P1 recipe: the three sagittal reference angles.
150 iters, lr 3e-5, everything else = P1 recipe (floor 0.18, slip/yaw etc.).
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/q1-training/q1-sit-stand-stool")
PY = "/root/miniconda3/envs/q1-train/bin/python"
OUT = ROOT / "logs/stage1r"
PARENT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-20_16-41-22_s1p_t04_P2_o3_slipyaw_strong_150/model_2160.pt"
START_DIR = ROOT / "logs/rsl_rl/q1_sit_stand_stool/stage1r_start"
RUN_NAME = "s1r_t01_lam100ref_150"
ITERS = 150

spec = importlib.util.spec_from_file_location("stage1p_opt", "/mnt/d/WSL/stage1p_opt.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

REF_LAM100 = {
    "env.reference.seated_hip_pitch": "-1.3290",
    "env.reference.seated_knee": "1.2791",
    "env.reference.seated_ankle_pitch": "-0.2400",
}
OVER = {**p.BASE_ARGS, **p.M3BASE, **p.GENTLE, **p.SLIP_YAW, **p.FOOT_KEEP, **p.PITCH_FLOOR, **REF_LAM100}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "console.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(cmd, log_path, timeout):
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    return rc, time.time() - t0


def latest_ckpt(run_name: str) -> Path | None:
    base = ROOT / "logs/rsl_rl/q1_sit_stand_stool"
    cands = sorted(base.glob(f"*_{run_name}"), key=lambda x: x.stat().st_mtime)
    if not cands:
        return None
    pts = sorted(cands[-1].glob("model_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
    return pts[-1] if pts else None


def eval_quick(ckpt: Path, tag: str, eps: int = 6):
    out_dir = ROOT / "eval_outputs" / f"s1r_{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [PY, "-u", "scripts/evaluate_sit_stand.py", "--checkpoint", str(ckpt), "--stage", "sit",
           "--episodes", str(eps), "--seed", "42", "--render", "false",
           "--episode-length-s", "20.0", "--long-target-s", "15.0",
           "--out-dir", str(out_dir), "--no-frame-log"]
    rc, el = run(cmd, OUT / f"eval_{tag}.log", 2400.0)
    res_p = out_dir / "eval_results.json"
    if rc != 0 or not res_p.exists():
        return None
    res = json.loads(res_p.read_text(encoding="utf-8"))
    m = {k: res.get(k) for k in ("success_count", "episodes", "hold_pass_count", "hold_15s_reached_count",
                                 "median_long_sit_max_duration", "max_long_sit_max_duration", "failure_reason_counts")}
    return m, el


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"R1 lambda-ref trial start parent={PARENT.name}")
    START_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PARENT, START_DIR / "model_base.pt")
    cmd = [PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
           "--env.stage=sit", "--env.scene.num_envs=64", "--env.episode-length-s=20.0",
           f"--agent.max-iterations={ITERS}", "--agent.save-interval=30",
           "--agent.num-steps-per-env=48", "--agent.seed=42",
           "--agent.resume=True", "--agent.load-run=.*stage1r_start",
           "--agent.load-checkpoint=model_base.pt",
           "--agent.logger=tensorboard", f"--agent.run-name={RUN_NAME}"]
    for k, v in OVER.items():
        flag = f"--{k}="
        cmd = [c for c in cmd if not c.startswith(flag)]
        cmd.append(f"{flag}{v}")
    log("train start over_ref=" + json.dumps(REF_LAM100))
    rc, el = run(cmd, OUT / "train.log", 2400.0)
    log(f"train rc={rc} elapsed={el:.0f}s")
    ckpt = latest_ckpt(RUN_NAME)
    log(f"final ckpt={ckpt}")
    if ckpt is None or not ckpt.exists():
        log("no checkpoint -> abort")
        return
    got = eval_quick(ckpt, "final", 6)
    if got:
        m, el2 = got
        log(f"FINAL 6ep seed42: {m} (eval {el2:.0f}s)")
    pts = sorted(ckpt.parent.glob("model_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
    mids = [q for q in pts if q != ckpt]
    # quick screen latest 2 mid points if final is not clearly good
    if got and got[0].get("hold_pass_count", 0) < 5:
        for q in reversed(mids[-2:]):
            g = eval_quick(q, f"mid{q.stem}", 6)
            if g:
                log(f"MID {q.name} 6ep seed42: {g[0]} (eval {g[1]:.0f}s)")
            else:
                log(f"MID {q.name} EVAL FAILED")
    log("R1 trial done")


if __name__ == "__main__":
    main()
