#!/usr/bin/env python
"""Stage 1u: FROM-SCRATCH retry after the stage1t "suicide" diagnosis.

stage1t (2026-12-21 14:53-15:07, 150 iters from scratch) stopped at 0/6: every
episode terminated at ~0.76 s by joint_soft_limit (shoulder_roll). Log
forensics showed WHY (not a random bug):
  * iter 20-90: mean episode return was -140..-217 over ~70 steps (-3/step).
    All 12+ dense shaping penalties (seated_drift, foot_drift, foot_slip,
    seat_load_band, seat_xy_margin, torso_pitch_floor, ...) were active from
    iteration 0 while positives are only ~+2-4/step -> dying early paid +200;
  * iter ~95-100: the policy found a way to die at 0.76 s by folding the
    shoulder_roll joint into its soft limit (home 0.180 vs soft lower 0.057,
    margin only 0.123 rad). Mean return jumped -142 -> +47 then froze there.

Fixes in this round (training-side only; acceptance criteria unchanged):
  A. Reward curriculum: warm phase = core positives (ref_tracking, upright,
     both_feet, seat_support, load_dense, sit_progress, long_sit_progress,
     success) + only safety penalties (foot_lift, action_rate, joint_limit,
     forbidden, seat_penetration, excessive_joint_vel, backward_pitch,
     load_deficit -1.0, joint_soft_margin). ALL sit-quality shaping terms stay
     0.0 so living is worth more than dying. Full recipe only after the warm
     phase yields a checkpoint that actually sits.
  B. arm_action_scale=0.10: shoulder+elbow residual 0.25 -> 0.10 (waist keeps
     0.25). Random arm exploration can no longer cross the tight shoulder_roll
     soft limit from home (0.10*0.3 = 0.03 rad noise vs 0.123 rad margin).
  C. joint_soft_margin (-1.0, margin 0.08 rad): dense hinge band before the
     soft-limit cliff (new reward term, default off in config).

Segments (from-scratch PPO: lr 1e-3 adaptive, entropy 0.005, 5 epochs, std 0.3):
  U0_warm  400 iters  warm recipe, from scratch, save every 100, screens
                      model_99/199/299/399 (6 ep seed 42)
  U1_full  250 iters  full recipe (WARM + all dense shaping penalties),
                      resume from U0 best, lr 1e-4, std-override 0.10
  U2_full  300 iters  same, resume from U1 best
  U3_full  400 iters  same, resume from U2 best
  final: 20-episode seed-123 confirmation on the overall best checkpoint.

Gate after U0: if the best U0 checkpoint has hold_pass_count == 0 and
median_long_sit_max_duration < 1.0 s -> stop and report (warm phase itself
did not learn to sit; do not waste the full-recipe phases).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/q1-training/q1-sit-stand-stool")
PY = "/root/miniconda3/envs/q1-train/bin/python"
OUT = ROOT / "logs/stage1u"
EVAL_ROOT = ROOT / "eval_outputs"
RL_ROOT = ROOT / "logs/rsl_rl/q1_sit_stand_stool"
START_DIR = RL_ROOT / "stage1u_start"

SCREEN_EPS = 6
SCREEN_SEED = 42
CONFIRM_EPS = 20
CONFIRM_SEED = 123

WARM_OVER = {
    # reference: measured symmetric sagittal pose + arms forward
    "env.reference.seated_pelvis_z": "0.267",
    "env.reference.seated_local_x": "0.03",
    "env.reference.arm_forward_rad": "-0.30",
    "env.reference.seated_hip_pitch": "-1.3290",
    "env.reference.seated_knee": "1.2791",
    "env.reference.seated_ankle_pitch": "-0.2400",
    "env.ankle_cap.enabled": "True",
    # core positives
    "env.reward_weights.load_dense": "2.0",
    "env.reward_weights.sit_progress": "4.0",
    "env.reward_weights.long_sit_progress": "6.0",
    "env.long_hold.target_s": "15.0",
    # core safety penalties
    "env.reward_weights.foot_lift": "-1.0",
    "env.reward_weights.action_rate_l2": "-0.02",
    "env.backward_penalty_only_after_sit_achieved": "True",
    "env.reward_weights.backward_pitch_angvel": "-0.5",
    "env.reward_weights.foot_unload": "0.0",
    "env.reward_weights.load_deficit": "-1.0",
    "env.load_shaping.deficit_target": "0.40",
    # warm-phase anti-suicide shaping
    "env.reward_weights.joint_soft_margin": "-1.0",
    "env.joint_soft_margin.margin": "0.08",
    "env.arm_action_scale": "0.10",
    # obs + RL
    "env.obs_extras": "True",
    "env.pitch_ema_tau_s": "4.0",
    "agent.algorithm.gamma": "0.995",
    "agent.algorithm.lam": "0.95",
}

# Full recipe = warm + all the sit-quality dense penalties from the P1/M3 line
FULL_OVER = {
    **WARM_OVER,
    "env.reward_weights.seated_drift": "-1.0",
    "env.seated_drift.pelvis_speed_scale": "0.05",
    "env.seated_drift.pitch_rate_scale": "0.4",
    "env.reward_weights.seat_xy_margin": "-2.0",
    "env.seat_xy_margin.margin": "0.03",
    "env.seat_xy_margin.scale": "0.04",
    "env.reward_weights.seat_load_band": "-1.0",
    "env.load_balance.low": "0.30",
    "env.load_balance.high": "0.70",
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
    "env.reward_weights.wrist_seat_clearance": "-1.0",
    "env.wrist_clearance.d0": "0.10",
    "env.wrist_clearance.min_sit_frames": "25",
    "env.reward_weights.load_deficit": "-3.0",
}

# resume-time PPO overrides for the full-recipe continuation phases
FULL_FT = {
    "std-override": "0.10",
    "agent.algorithm.learning_rate": "0.0001",
    "agent.algorithm.entropy_coef": "0.003",
    "agent.algorithm.num_learning_epochs": "5",
    "agent.algorithm.desired_kl": "0.005",
}

# (label, delta, recipe_dict, resume: "none" | "best", save_interval,
#  screen_all_initial: also screen checkpoints from the warm phase)
SEGMENTS = [
    ("U0_warm", 400, WARM_OVER, "none", 100),
    ("U1_full", 250, {**FULL_OVER, **FULL_FT}, "best", 50),
    ("U2_full", 300, {**FULL_OVER, **FULL_FT}, "best", 50),
    ("U3_full", 400, {**FULL_OVER, **FULL_FT}, "best", 50),
]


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


def latest_run_dir(run_name: str) -> Path | None:
    cands = sorted(RL_ROOT.glob(f"*_{run_name}"), key=lambda x: x.stat().st_mtime)
    return cands[-1] if cands else None


def num_ckpt(p: Path) -> int:
    try:
        return int(p.stem.split("_")[1])
    except Exception:
        return -1


def sorted_pts(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("model_*.pt"), key=num_ckpt)


def eval_ckpt(ckpt: Path, tag: str, eps: int, seed: int):
    out_dir = EVAL_ROOT / f"s1u_{tag}_s{seed}"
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


def build_cmd(label: str, delta: int, over: dict, resume: bool, save_interval: int) -> list[str]:
    run_name = f"s1u_{label}"
    cmd = [PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
           "--env.stage=sit", "--env.scene.num-envs=64", "--env.episode-length-s=30.0",
           f"--agent.max-iterations={delta}", f"--agent.save-interval={save_interval}",
           "--agent.num-steps-per-env=48", "--agent.seed=42",
           "--agent.logger=tensorboard", f"--agent.run-name={run_name}"]
    if resume:
        cmd += ["--agent.resume=True", "--agent.load-run=.*stage1u_start",
                "--agent.load-checkpoint=model_base.pt"]
    for k, v in over.items():
        flag = f"--{k}="
        cmd = [c for c in cmd if not c.startswith(flag)]
        cmd.append(f"{flag}{v}")
    return cmd


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    START_DIR.mkdir(parents=True, exist_ok=True)
    best = None
    stop_reason = ""
    for label, delta, over, resume, save_iv in SEGMENTS:
        if resume == "none":
            run_name = f"s1u_{label}"
        else:
            if best is None:
                log(f"{label}: no best checkpoint -> abort")
                stop_reason = "no_best"
                break
            src = Path(best["ckpt"])
            shutil.copy2(src, START_DIR / "model_base.pt")
            run_name = f"s1u_{label}"
            log(f"{label}: resume from best {src.name} (rank {rank_key(best['metrics'])})")
        cmd = build_cmd(label, delta, over, resume != "none", save_iv)
        rc, el = run(cmd, OUT / f"train_{label}.log", 6.0 * 3600.0)
        run_dir = latest_run_dir(run_name)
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
        # screen: final first; for U0 also all saved checkpoints (it's only ~4)
        if label == "U0_warm":
            cands_list = list(pts)
        else:
            cands_list = [pts[-1]] + list(reversed(pts[-3:-1]))
        cands = []
        seen = set()
        for q in cands_list:
            if q in seen:
                continue
            seen.add(q)
            mq = eval_ckpt(q, f"{label}_{q.stem}", SCREEN_EPS, SCREEN_SEED)
            if mq is None:
                log(f"{label} {q.name}: eval failed")
                continue
            log(f"{label} {q.name}: {json.dumps(mq)}")
            cands.append((q, mq))
            # early exit of extras for non-warm segments once a good one is found
            if label != "U0_warm" and q == pts[-1] and int(mq.get("success_count") or 0) >= 4:
                break
        if not cands:
            log(f"{label}: all screens failed -> abort")
            stop_reason = "screen_failed"
            break
        ckpt, mm = max(cands, key=lambda t: rank_key(t[1]))
        rec = {"segment": label, "ckpt": str(ckpt), "iter": ckpt.stem,
               "metrics": mm, "screened": [f"{c.name}:{json.dumps(m)}" for c, m in cands],
               "time": time.strftime("%F %T")}
        if best is None or rank_key(mm) > rank_key(best["metrics"]):
            best = rec
            save_best(best)
            log(f"{label}: best updated -> {ckpt} {json.dumps(mm)}")
        else:
            log(f"{label}: best unchanged ({Path(best['ckpt']).name} {json.dumps(best['metrics'])})")

        if label == "U0_warm":
            med = float(mm.get("median_long_sit_max_duration") or 0.0)
            hp = int(mm.get("hold_pass_count") or 0)
            log(f"{label}: warm gate: hold_pass={hp}/{SCREEN_EPS}, median_long={med:.2f}s")
            if hp == 0 and med < 1.0:
                stop_reason = "STOP_WARM_NO_SIT"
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
    log("stage1u done")


if __name__ == "__main__":
    main()
