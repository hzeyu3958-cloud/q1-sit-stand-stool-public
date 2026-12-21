#!/usr/bin/env python
"""Stage 1t: FROM-SCRATCH line (记录 2026-12-21 plan).

Why: 20-episode independent confirm showed new reference removed the late
tilt collapse (9 -> 0) but pass rate stayed ~50% (R1 10/20 vs P2 9/20), and
the 8-episode frame-log diagnosis showed remaining failures are end-of-hold
foot unload + right wrist touching the seat. Fine-tuning in the old basin
cannot push past ~50%; switch to from-scratch training with:
  * measured symmetric sagittal reference (lambda=1) + P1/M3 reward recipe
  * gamma 0.995, 30 s training episodes (eval stays 20 s / 15 s target)
  * extended observations (obs_extras): signed pitch margin, 4 s pitch EMA
    trend, left/right foot load (actor+critic); time_since_seated (critic)
  * dense wrist/paw-seat clearance penalty (wrist_seat_clearance)
  * PPO from-scratch defaults (lr 1e-3 adaptive, entropy 0.005, 5 epochs,
    init std 0.3) -- deliberately NOT the fine-tune BASE_ARGS settings.

Milestones / stop lines (记录的 proposal, adapted to our harness):
  seg1: train 150 iters, 6-ep seed42 screen; if episodes with >=1 s
        continuous sit < 30% -> STOP (run is not learning at all).
  seg2: +250 iters (total 400); if median longest continuous sit < 8 s -> STOP.
  seg3: +600 iters (total 1000); if pass < 3/6 (< 50%) -> STOP + reassess.
  seg4: +1000 iters (total 2000); then 20-episode seed123 confirmation on
        the best checkpoint (recorded in best.json).
At each milestone the final checkpoint is screened; if it is not clearly
good (< 4/6), the two previous 50-iter checkpoints are screened too and the
best of them becomes the resume parent (chain from validation-best).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/q1-training/q1-sit-stand-stool")
PY = "/root/miniconda3/envs/q1-train/bin/python"
OUT = ROOT / "logs/stage1t"
EVAL_ROOT = ROOT / "eval_outputs"
RUN_NAME = "s1t_scratch_g995_30s"
START_DIR = ROOT / "logs/rsl_rl/q1_sit_stand_stool/stage1t_start"
RL_ROOT = ROOT / "logs/rsl_rl/q1_sit_stand_stool"

SEGMENTS = [(150, "S1_150"), (250, "S2_400"), (600, "S3_1000"), (1000, "S4_2000")]
SCREEN_EPS = 6
CONFIRM_EPS = 20
CONFIRM_SEED = 123

# P1/M3 reward recipe (from stage1p_opt.py dicts) + from-scratch flags.
SCRATCH_RECIPE = {
    # reference: measured symmetric sagittal pose + M3/O3 offsets + arms forward
    "env.reference.seated_pelvis_z": "0.267",
    "env.reference.seated_local_x": "0.03",
    "env.reference.arm_forward_rad": "-0.30",
    "env.reference.seated_hip_pitch": "-1.3290",
    "env.reference.seated_knee": "1.2791",
    "env.reference.seated_ankle_pitch": "-0.2400",
    "env.ankle_cap.enabled": "True",
    # reward recipe (BASE_ARGS minus fine-tune-only lr/entropy/kl/epochs/std)
    "env.reward_weights.load_dense": "2.0",
    "env.reward_weights.sit_progress": "4.0",
    "env.reward_weights.foot_lift": "-1.0",
    "env.reward_weights.action_rate_l2": "-0.02",
    "env.backward_penalty_only_after_sit_achieved": "True",
    "env.reward_weights.backward_pitch_angvel": "-0.5",
    "env.reward_weights.foot_unload": "0.0",
    "env.reward_weights.long_sit_progress": "6.0",
    "env.long_hold.target_s": "15.0",
    "env.reward_weights.load_deficit": "-3.0",
    "env.load_shaping.deficit_target": "0.40",
    "env.reward_weights.seated_drift": "-1.0",
    "env.seated_drift.pelvis_speed_scale": "0.05",
    "env.seated_drift.pitch_rate_scale": "0.4",
    "env.reward_weights.seat_xy_margin": "-2.0",
    "env.seat_xy_margin.margin": "0.03",
    "env.seat_xy_margin.scale": "0.04",
    "env.reward_weights.seat_load_band": "-1.0",
    "env.load_balance.low": "0.30",
    "env.load_balance.high": "0.70",
    # M3BASE / LR_BAL / FOOT_KEEP / SLIP_YAW / PITCH_FLOOR
    "env.reward_weights.foot_lr_imbalance": "-0.5",
    "env.reward_weights.foot_drift": "-1.0",
    "env.foot_drift.deadzone": "0.02",
    "env.foot_drift.scale": "0.03",
    "env.reward_weights.foot_slip": "-0.5",
    "env.foot_drift.slip_speed_scale": "0.05",
    "env.reward_weights.pelvis_yaw": "-1.0",
    "env.foot_drift.yaw_deadzone": "0.026",
    "env.foot_drift.yaw_scale": "0.035",
    "env.reward_weights.torso_pitch_floor": "-1.0",
    "env.foot_drift.pitch_floor": "0.18",
    "env.foot_drift.pitch_floor_scale": "0.10",
    # 2026-12-21 audit extras
    "env.obs_extras": "True",
    "env.pitch_ema_tau_s": "4.0",
    "env.reward_weights.wrist_seat_clearance": "-1.0",
    "env.wrist_clearance.d0": "0.10",
    "env.wrist_clearance.min_sit_frames": "25",
    # from-scratch PPO
    "agent.algorithm.gamma": "0.995",
    "agent.algorithm.lam": "0.95",
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "console.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    with (OUT / "progress.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(cmd, log_path, timeout):
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    return rc, time.time() - t0


def latest_run_dir() -> Path | None:
    cands = sorted(RL_ROOT.glob(f"*_{RUN_NAME}"), key=lambda x: x.stat().st_mtime)
    return cands[-1] if cands else None


def sorted_pts(run_dir: Path) -> list[Path]:
    def num(p: Path) -> int:
        try:
            return int(p.stem.split("_")[1])
        except Exception:
            return -1
    return sorted(run_dir.glob("model_*.pt"), key=num)


def eval_ckpt(ckpt: Path, tag: str, eps: int, seed: int):
    out_dir = EVAL_ROOT / f"s1t_{tag}_s{seed}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [PY, "-u", "scripts/evaluate_sit_stand.py", "--checkpoint", str(ckpt),
           "--stage", "sit", "--episodes", str(eps), "--seed", str(seed),
           "--render", "false", "--episode-length-s", "20.0", "--long-target-s", "15.0",
           "--out-dir", str(out_dir), "--no-frame-log"]
    rc, el = run(cmd, OUT / f"eval_{tag}_s{seed}.log", 4200.0)
    res_p = out_dir / "eval_results.json"
    if rc != 0 or not res_p.exists():
        return None
    res = json.loads(res_p.read_text(encoding="utf-8"))
    return {k: res.get(k) for k in (
        "success_count", "episodes", "sit_hold_achieved_count", "hold_pass_count",
        "hold_15s_reached_count", "median_long_sit_max_duration",
        "max_long_sit_max_duration", "failure_reason_counts")}


def rank_key(m: dict) -> tuple:
    return (
        int(m.get("success_count") or 0),
        int(m.get("hold_15s_reached_count") or 0),
        float(m.get("median_long_sit_max_duration") or 0.0),
        float(m.get("max_long_sit_max_duration") or 0.0),
    )


def save_best(best: dict) -> None:
    (OUT / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")


def build_cmd(delta: int, resume: bool) -> list[str]:
    cmd = [PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
           "--env.stage=sit", "--env.scene.num-envs=64", "--env.episode-length-s=30.0",
           f"--agent.max-iterations={delta}", "--agent.save-interval=50",
           "--agent.num-steps-per-env=48", "--agent.seed=42",
           "--agent.logger=tensorboard", f"--agent.run-name={RUN_NAME}"]
    if resume:
        cmd += ["--agent.resume=True", "--agent.load-run=.*stage1t_start",
                "--agent.load-checkpoint=model_base.pt"]
    for k, v in SCRATCH_RECIPE.items():
        flag = f"--{k}="
        cmd = [c for c in cmd if not c.startswith(flag)]
        cmd.append(f"{flag}{v}")
    return cmd


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    START_DIR.mkdir(parents=True, exist_ok=True)
    best = None
    stop_reason = ""
    for i, (delta, label) in enumerate(SEGMENTS):
        if i == 0:
            cmd = build_cmd(delta, resume=False)
            log(f"{label}: from-scratch start delta={delta} recipe_keys={len(SCRATCH_RECIPE)}")
        else:
            if best is None:
                log(f"{label}: no best checkpoint available -> abort")
                stop_reason = "no_best"
                break
            src = Path(best["ckpt"])
            shutil.copy2(src, START_DIR / "model_base.pt")
            cmd = build_cmd(delta, resume=True)
            log(f"{label}: resume from best {src.name} (iter {best.get('iter')}) delta={delta}")
        rc, el = run(cmd, OUT / f"train_{label}.log", 5.0 * 3600.0)
        run_dir = latest_run_dir()
        log(f"{label}: train rc={rc} elapsed={el:.0f}s run_dir={run_dir.name if run_dir else None}")
        if run_dir is None:
            log(f"{label}: no run dir -> abort")
            stop_reason = "no_run_dir"
            break
        pts = sorted_pts(run_dir)
        if not pts:
            log(f"{label}: no checkpoints -> abort")
            stop_reason = "no_ckpt"
            break
        final = pts[-1]
        m = eval_ckpt(final, f"{label}_final", SCREEN_EPS, 42)
        if m is None:
            log(f"{label}: eval failed for {final.name} -> abort")
            stop_reason = "eval_failed"
            break
        log(f"{label} FINAL {final.name}: {json.dumps(m)}")
        cands = [(final, m)]
        if int(m.get("success_count") or 0) < 4 and len(pts) > 1:
            for q in reversed(pts[-3:-1]):
                mq = eval_ckpt(q, f"{label}_{q.stem}", SCREEN_EPS, 42)
                if mq is not None:
                    log(f"{label} MID {q.name}: {json.dumps(mq)}")
                    cands.append((q, mq))
        ckpt, mm = max(cands, key=lambda t: rank_key(t[1]))
        rec = {"segment": label, "ckpt": str(ckpt), "iter": ckpt.stem,
               "metrics": mm, "screened": [str(c) for c, _ in cands],
               "time": time.strftime("%F %T")}
        if best is None or rank_key(mm) > rank_key(best["metrics"]):
            best = rec
            save_best(best)
            log(f"{label}: best updated -> {ckpt} {json.dumps(mm)}")
        else:
            log(f"{label}: best unchanged ({best['ckpt']} {json.dumps(best['metrics'])})")

        # ---- stop lines (记录 2026-12-21) ----
        if label == "S1_150":
            eps = int(mm.get("episodes") or SCREEN_EPS)
            sit1 = float(mm.get("sit_hold_achieved_count") or 0) / max(eps, 1)
            log(f"{label}: episodes with >=1 s sit = {sit1:.2f}")
            if sit1 < 0.30:
                stop_reason = "STOP_150_lt30pct_sit_1s"
                break
        elif label == "S2_400":
            med = float(mm.get("median_long_sit_max_duration") or 0.0)
            log(f"{label}: median longest sit = {med:.2f}s")
            if med < 8.0:
                stop_reason = "STOP_400_median_lt8s"
                break
        elif label == "S3_1000":
            sc = int(mm.get("success_count") or 0)
            log(f"{label}: pass {sc}/{SCREEN_EPS}")
            if sc < 3:
                stop_reason = "REASSESS_1000_pass_lt50pct"
                break

    if stop_reason:
        log(f"STOP: {stop_reason}")
    else:
        log("all segments complete")
    if best is not None:
        log(f"confirmation: {CONFIRM_EPS} eps seed {CONFIRM_SEED} on best {best['ckpt']}")
        cm = eval_ckpt(Path(best["ckpt"]), "confirm", CONFIRM_EPS, CONFIRM_SEED)
        if cm is not None:
            best["confirm"] = {"seed": CONFIRM_SEED, "episodes": CONFIRM_EPS, "metrics": cm}
            save_best(best)
            log(f"CONFIRM seed{CONFIRM_SEED} {CONFIRM_EPS}ep: {json.dumps(cm)}")
        else:
            log("CONFIRM eval failed")
    log("stage1t done")


if __name__ == "__main__":
    main()
