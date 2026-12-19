#!/usr/bin/env python
"""Exploratory low-noise fine-tune of a stage-1 checkpoint (12-19 morning).

Standalone helper for quick "does this reward gradient help?" runs after the
overnight optimizers finished. It only uses existing reward terms through CLI
overrides (no code change, no acceptance criterion touched) and keeps its logs
under logs/stage1x so the overnight logs stay intact.

Usage (inside WSL, cwd = repo root):
  python -u /mnt/d/WSL/stage1x_explore.py --name E1_commit --parent <ckpt.pt> \
      --iters 200 --seed 50 --over KEY=VALUE [--over ...]
Screens the final checkpoint and the 2/3 and 1/3 checkpoints with 5 episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/root/q1-training/q1-sit-stand-stool")
PY = "/root/miniconda3/envs/q1-train/bin/python"
OUT = ROOT / "logs/stage1x"
EVAL_ROOT = ROOT / "eval_outputs"
START_DIR = ROOT / "logs/rsl_rl/q1_sit_stand_stool/stage1x_start"
RUN_ROOT = ROOT / "logs/rsl_rl/q1_sit_stand_stool"

ENV = os.environ.copy()
ENV.update(
    HOME="/root", CUDA_VISIBLE_DEVICES="0", WANDB_MODE="disabled",
    MUJOCO_GL="egl", PYTHONUNBUFFERED="1",
)
ENV["PATH"] = "/root/miniconda3/envs/q1-train/bin:" + ENV.get("PATH", "")

# The stage-1g G2 recipe every stage-1h run was built on.
BASE_ARGS = {
    "std-override": "0.03",
    "agent.algorithm.learning_rate": "0.0001",
    "agent.algorithm.entropy_coef": "0.0",
    "agent.algorithm.desired_kl": "0.002",
    "agent.algorithm.num_learning_epochs": "3",
    "env.ankle_cap.enabled": "True",
    "env.reward_weights.load_dense": "2.0",
    "env.reward_weights.sit_progress": "4.0",
    "env.reward_weights.action_rate_l2": "-0.02",
    "env.backward_penalty_only_after_sit_achieved": "True",
    "env.reward_weights.backward_pitch_angvel": "-0.5",
    "env.reward_weights.load_deficit": "-3.0",
    "env.load_shaping.deficit_target": "0.40",
    "env.reward_weights.seated_drift": "-1.0",
    "env.seated_drift.pelvis_speed_scale": "0.05",
    "env.seated_drift.pitch_rate_scale": "0.4",
    "env.reference.seated_pelvis_z": "0.267",
    "env.reward_weights.long_sit_progress": "6.0",
    "env.long_hold.target_s": "15.0",
    # L1 recipe (the overnight best): feet loaded from the first sit frame
    "env.foot_unload_only_after_sit_achieved": "False",
    "env.reward_weights.foot_unload": "-1.0",
    "env.load_shaping.foot_unload_min_frac": "0.10",
    "env.reward_weights.foot_lift": "-1.0",
}


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "progress.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list[str], log_path: Path, timeout: float) -> int:
    with log_path.open("w", encoding="utf-8", errors="replace") as lf:
        try:
            return subprocess.run(
                cmd, cwd=str(ROOT), env=ENV, stdout=lf, stderr=subprocess.STDOUT,
                timeout=timeout,
            ).returncode
        except subprocess.TimeoutExpired:
            lf.write(f"\n[stage1x] TIMEOUT after {timeout}s\n")
            return 124


def latest_run(run_name: str) -> Path | None:
    dirs = sorted(RUN_ROOT.glob(f"*_{run_name}"), key=lambda p: p.stat().st_mtime)
    return dirs[-1] if dirs else None


def eval_ckpt(ckpt: Path, name: str) -> dict | None:
    out_dir = EVAL_ROOT / f"s1x_{name}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        PY, "-u", "scripts/evaluate_sit_stand.py", "--checkpoint", str(ckpt),
        "--stage", "sit", "--episodes", "5", "--seed", "42", "--render", "false",
        "--episode-length-s", "20.0", "--long-target-s", "15.0",
        "--out-dir", str(out_dir),
    ]
    t0 = time.time()
    rc = run(cmd, OUT / f"eval_{name}.log", 1800.0)
    res_path = out_dir / "eval_results.json"
    if rc != 0 or not res_path.exists():
        log(f"eval {name} failed rc={rc}")
        return None
    res = json.loads(res_path.read_text(encoding="utf-8"))
    eps = res.get("episodes_detail") or []
    lm = sorted(float(e.get("long_sit_max_duration", 0.0)) for e in eps)
    return {
        "ckpt": str(ckpt), "episodes": len(eps),
        "hold_pass_count": res.get("hold_pass_count"),
        "hold_15s_reached_count": res.get("hold_15s_reached_count"),
        "sit_hold_count": res.get("sit_hold_achieved_count"),
        "median_long_max": res.get("median_long_sit_max_duration"),
        "long_max_sorted": lm,
        "median_support_frac_hold": None,
        "failure_reason_counts": res.get("failure_reason_counts"),
        "eval_elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--seed", type=int, default=50)
    ap.add_argument("--over", action="append", default=[])
    args = ap.parse_args()

    over = dict(BASE_ARGS)
    for kv in args.over:
        k, v = kv.split("=", 1)
        over[k] = v
    parent = Path(args.parent)
    assert parent.exists(), parent
    run_name = f"s1x_{args.name}"
    save_every = max(10, args.iters // 6)
    start_it = int(re.search(r"model_(\d+)\.pt$", parent.name).group(1))

    if START_DIR.exists():
        shutil.rmtree(START_DIR)
    START_DIR.mkdir(parents=True)
    shutil.copy2(parent, START_DIR / "model_base.pt")

    cmd = [
        PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
        "--env.stage=sit", "--env.scene.num_envs=64", "--env.episode-length-s=20.0",
        f"--agent.max-iterations={args.iters}", f"--agent.save-interval={save_every}",
        "--agent.num-steps-per-env=48", f"--agent.seed={args.seed}",
        "--agent.resume=True", "--agent.load-run=.*stage1x_start",
        "--agent.load-checkpoint=model_base.pt",
        "--agent.logger=tensorboard", f"--agent.run-name={run_name}",
    ] + [f"--{k}={v}" for k, v in over.items()]
    log(f"{args.name} START parent={parent.name} iters={args.iters} seed={args.seed} over={over}")

    # retry when a training process dies from a GPU fault before any checkpoint
    for attempt in range(1, 4):
        if attempt > 1:
            log(f"{args.name} training attempt {attempt}")
        t0 = time.time()
        rc = run(cmd, OUT / f"train_{args.name}_a{attempt}.log", 1200.0 + args.iters * 14.0)
        rd = latest_run(run_name)
        ckpts = sorted(rd.glob("model_*.pt")) if rd else []
        if rc == 0 or ckpts:
            break
    log(f"{args.name} train rc={rc} elapsed={time.time() - t0:.0f}s ckpts={[p.name for p in ckpts]}")
    if not ckpts:
        log(f"{args.name} FAILED: no checkpoint")
        return

    results = []
    # final, then the completed-iteration 2/3 and 1/3 checkpoints
    for k in (args.iters, 2 * (args.iters // 3), args.iters // 3):
        p = rd / f"model_{start_it + k - 1}.pt"
        if not p.exists():
            continue
        r = eval_ckpt(p, f"{args.name}_it{k}")
        if r is None:
            continue
        r["completed_iters"] = k
        results.append(r)
        log(f"{args.name} it={k} {p.name}: pass={r['hold_pass_count']} reach15={r['hold_15s_reached_count']} "
            f"sit1s={r['sit_hold_count']} median={r['median_long_max']} long_max={r['long_max_sorted']} "
            f"fails={r['failure_reason_counts']}")
    (OUT / f"{args.name}.json").write_text(
        json.dumps({"name": args.name, "parent": str(parent), "iters": args.iters,
                    "seed": args.seed, "over": over, "train_rc": rc, "results": results},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"{args.name} DONE")


if __name__ == "__main__":
    main()
