#!/usr/bin/env python
"""Stage 1w: from-scratch warm line with the corrected (IK-consistent) sit reference.

What changed vs stage1v (2026-12-21 audit, CPU kinematics):
  * Seated reference was kinematically inconsistent: pelvis z=0.267 with the
    old measured joint angles pushed the feet 3.7 cm into the floor and the
    butt 2-5 cm into the seat.  Actual seated pelvis height (feet flat, butt
    resting) is 0.3125 m; consistent pose = hip -1.2285, knee 1.2271,
    ankle -0.0873, px 0.03.
  * Descent was a single smoothstep: CoM left the heels ~0.4 s before seat
    contact (policy compensated by hunching) and feet were 2.6 cm underground
    mid-descent.  Now `reference.ik_down_path=True` uses the planted-feet IK
    table (squat above feet -> slide pelvis back onto seat; butt contact 0.15 s
    after the CoM crosses the heel line; feet flat/planted throughout).
  * Dense leg-stool clearance penalty `leg_seat_clearance` (-1.0, d0 6 cm)
    added, plus wrist clearance (-1.0), so forbidden_leg/torso contacts have
    a gradient before the cliff (model_598 died 6/6 by knee contact at 1.7 s).

Protocol: resume from the stage1v best warm ckpt (model_550); 150-iter warm
segments up to +600 iters, 6-ep seed-42 screens; switch to FULL recipe once a
screen shows sit_hold>=4/6 or median_long>=4 s; FULL phases F1 250/F2 300/F3
400; final 20-ep seed-123 confirmation on the overall best.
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
OUT = ROOT / "logs/stage1w"
EVAL_ROOT = ROOT / "eval_outputs"
RL_ROOT = ROOT / "logs/rsl_rl/q1_sit_stand_stool"
START_DIR = RL_ROOT / "stage1w_start"

spec = importlib.util.spec_from_file_location("stage1u", "/mnt/d/WSL/stage1u_fromscratch.py")
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)

REF_FIX = {
    "env.reference.seated_pelvis_z": "0.3125",
    "env.reference.seated_local_x": "0.03",
    "env.reference.seated_hip_pitch": "-1.2285",
    "env.reference.seated_knee": "1.2271",
    "env.reference.seated_ankle_pitch": "-0.0873",
    "env.reference.arm_forward_rad": "-0.30",
    "env.reference.ik_down_path": "True",
    "env.reward_weights.leg_seat_clearance": "-1.0",
    "env.reward_weights.wrist_seat_clearance": "-1.0",
    "env.leg_clearance.d0": "0.06",
}
WARM_OVER = {**u.WARM_OVER, **REF_FIX}
FULL_OVER = {**u.FULL_OVER, **REF_FIX}
FULL_FT = dict(u.FULL_FT)

PARENT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_16-07-31_s1v_W600_warm/model_550.pt"
WARM_DELTA = 150
WARM_SEGMENTS = 4  # up to +600 iters
FULL_PHASES = [("F1_full", 250), ("F2_full", 300), ("F3_full", 400)]

SCREEN_EPS = 6
SCREEN_SEED = 42
CONFIRM_EPS = 20
CONFIRM_SEED = 123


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
    out_dir = EVAL_ROOT / f"s1w_{tag}_s{seed}"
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
        int(m.get("sit_hold_achieved_count") or 0),
        float(m.get("median_long_sit_max_duration") or 0.0),
        float(m.get("max_long_sit_max_duration") or 0.0),
    )


def save_best(best: dict) -> None:
    (OUT / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")


def build_cmd(label: str, delta: int, over: dict, resume: bool, save_interval: int) -> list[str]:
    run_name = f"s1w_{label}"
    cmd = [PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
           "--env.stage=sit", "--env.scene.num-envs=64", "--env.episode-length-s=30.0",
           f"--agent.max-iterations={delta}", f"--agent.save-interval={save_interval}",
           "--agent.num-steps-per-env=48", "--agent.seed=42",
           "--agent.logger=tensorboard", f"--agent.run-name={run_name}"]
    if resume:
        cmd += ["--agent.resume=True", "--agent.load-run=.*stage1w_start",
                "--agent.load-checkpoint=model_base.pt"]
    for k, v in over.items():
        flag = f"--{k}="
        cmd = [c for c in cmd if not c.startswith(flag)]
        cmd.append(f"{flag}{v}")
    return cmd


def screen_segment(label: str, run_name: str, over: dict, delta: int, resume: bool,
                   save_iv: int) -> tuple[Path, dict] | None:
    if resume:
        src = Path(best_global["ckpt"])
        shutil.copy2(src, START_DIR / "model_base.pt")
        log(f"{label}: resume from best {src.name} rank={rank_key(best_global['metrics'])}")
    cmd = build_cmd(label, delta, over, resume, save_iv)
    rc, el = run(cmd, OUT / f"train_{label}.log", 6.0 * 3600.0)
    run_dir = latest_run_dir(run_name)
    log(f"{label}: train rc={rc} elapsed={el:.0f}s run_dir={run_dir.name if run_dir else None}")
    if run_dir is None:
        return None
    pts = sorted_pts(run_dir)
    if not pts:
        return None
    cands_list = [pts[-1]]
    if len(pts) > 1:
        cands_list.append(pts[-2])
    cands = []
    for i, q in enumerate(cands_list):
        mq = eval_ckpt(q, f"{label}_{q.stem}", SCREEN_EPS, SCREEN_SEED)
        if mq is None:
            log(f"{label} {q.name}: eval failed")
            continue
        log(f"{label} {q.name}: {json.dumps(mq)}")
        cands.append((q, mq))
        if i == 0 and (int(mq.get("success_count") or 0) >= 4 or
                       float(mq.get("median_long_sit_max_duration") or 0.0) >= 6.0):
            break
    if not cands:
        return None
    return max(cands, key=lambda t: rank_key(t[1]))


best_global: dict = {}


def consider_best(label: str, ckpt: Path, mm: dict) -> None:
    global best_global
    rec = {"segment": label, "ckpt": str(ckpt), "iter": ckpt.stem,
           "metrics": mm, "time": time.strftime("%F %T")}
    if not best_global or rank_key(mm) > rank_key(best_global["metrics"]):
        best_global = rec
        save_best(best_global)
        log(f"{label}: best updated -> {ckpt} {json.dumps(mm)}")
    else:
        log(f"{label}: best unchanged ({Path(best_global['ckpt']).name} {json.dumps(best_global['metrics'])})")


def switch_ready(m: dict) -> bool:
    return (
        int(m.get("sit_hold_achieved_count") or 0) >= 4
        or float(m.get("median_long_sit_max_duration") or 0.0) >= 4.0
    )


def main() -> None:
    global best_global
    OUT.mkdir(parents=True, exist_ok=True)
    START_DIR.mkdir(parents=True, exist_ok=True)
    if not PARENT.exists():
        log(f"parent missing: {PARENT}")
        return
    pm = eval_ckpt(PARENT, "parent", SCREEN_EPS, SCREEN_SEED)
    if pm is None:
        log("parent eval failed -> abort")
        return
    log(f"parent {PARENT.name}: {json.dumps(pm)}")
    best_global = {"segment": "V_W600", "ckpt": str(PARENT), "iter": PARENT.stem,
                   "metrics": pm, "time": time.strftime("%F %T")}
    save_best(best_global)

    stop_reason = ""
    switched = switch_ready(pm)
    for seg in range(1, WARM_SEGMENTS + 1):
        if switched:
            break
        label = f"W{seg}_ik"
        got = screen_segment(label, f"s1w_{label}", WARM_OVER, WARM_DELTA, True, 50)
        if got is None:
            log(f"{label}: screen failed -> abort")
            stop_reason = "screen_failed"
            break
        ckpt, mm = got
        consider_best(label, ckpt, mm)
        if switch_ready(best_global["metrics"]):
            switched = True
            log(f"SWITCH: warm gate met at {label} "
                f"(sit_hold={best_global['metrics'].get('sit_hold_achieved_count')}/6, "
                f"median_long={best_global['metrics'].get('median_long_sit_max_duration')}s)")
    if not switched and not stop_reason:
        stop_reason = "STOP_WARM_PLATEAU"
        log("STOP: warm reached its segment budget without meeting switch gate")

    if switched:
        for label, delta in FULL_PHASES:
            got = screen_segment(label, f"s1w_{label}", {**FULL_OVER, **FULL_FT}, delta, True, 50)
            if got is None:
                log(f"{label}: screen failed -> abort")
                stop_reason = "screen_failed"
                break
            ckpt, mm = got
            consider_best(label, ckpt, mm)

    if stop_reason:
        log(f"STOP: {stop_reason}")
    else:
        log("all segments complete")
    if best_global:
        log(f"confirmation: {CONFIRM_EPS} eps seed {CONFIRM_SEED} on best {best_global['ckpt']}")
        cm = eval_ckpt(Path(best_global["ckpt"]), "confirm", CONFIRM_EPS, CONFIRM_SEED)
        if cm is not None:
            best_global["confirm"] = {"seed": CONFIRM_SEED, "episodes": CONFIRM_EPS, "metrics": cm}
            save_best(best_global)
            log(f"CONFIRM seed{CONFIRM_SEED} {CONFIRM_EPS}ep: {json.dumps(cm)}")
        else:
            log("CONFIRM eval failed")
    log("stage1w done")


if __name__ == "__main__":
    main()
