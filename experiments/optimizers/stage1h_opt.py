#!/usr/bin/env python
"""Stage 1h long-hold optimizer: fix the LANDING (the only remaining failure).

Stage 1g produced the first policy that passes the stage-1 acceptance
(continuous sit 16.5-16.8 s, full 20 s episode, seated at the end, no failure
termination) -- but only in 1 of 10 episodes. The 10-episode audit shows one
single failure mode, and it is NOT the hold:

  * 8 of 10 episodes die at 2.4-2.8 s, before a single sit_ok frame: at ~1.9 s
    the LEFT foot is already off the ground (0 N) while the right still carries
    10-16 N; the body then drops onto the seat (pelvis vz -0.12 .. -0.28 m/s,
    seat load spikes to 0.9-1.8 of body weight), both feet leave and the torso
    pitches back at -2.5 rad/s -> tilt_exceeded / forbidden_torso_contact.
  * The episodes that survive land softly: both feet stay down, the load
    transfers smoothly (vz ~ -0.01 m/s, seat load 0.5 -> 0.4) and the robot
    then holds for 16+ s.

So this round keeps the stage-1g recipe and attacks the landing: feet planted
from the first seat frame, a new ``landing_impact`` penalty (seat overload +
pelvis downward speed while the seat is loaded, before ``sit_achieved``), an
always-on backward pitch penalty and a stronger forbidden-contact penalty.
Screening uses 5 episodes (3 episodes picked a lucky checkpoint in 1g).
Acceptance criteria are NOT modified: 20 s episode, 15 s continuous sit
(support_frac >= 0.20 throughout), full episode, no failure termination.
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
OUT = ROOT / "logs/stage1h"
WIN = Path("/mnt/d/Q1Sim/sit_stand_checks/long_hold/opt_stage1h")
EVAL_ROOT = ROOT / "eval_outputs"
START_DIR_NAME = "logs/rsl_rl/q1_sit_stand_stool/stage1h_start"

L2_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_14-49-41_s1c_t05_L2_e1_commit06_BC_250/model_814.pt"
L9_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_16-16-40_s1c_t07_L9_l2_chain06_BC_300/model_1100.pt"
# Stage 1f F1: reference height fixed to 0.267 -> physically seated for ~15.6 s,
# but the seat load flickers around the 0.20 acceptance threshold (median 2.20 s).
# Stage 1f F2: same + long-hold reward -> best so far (median 2.42 s, max 2.54 s).
F1_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-18_20-38-53_s1f_t03_F1_l2_refz267_300/model_1113.pt"
F2_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-18_21-16-33_s1f_t04_F2_l2_refz267_long15_w6_/model_1113.pt"
# Stage 1g G2: first policy that PASSES the stage-1 acceptance (16.5-16.8 s
# continuous sit, full episode, seated at the end) -- but only 1 of 10 episodes;
# the other 9 die at the landing (2.4-2.8 s).
G2_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-18_22-48-41_s1g_t04_G2_f2_def04_w3_long_drif/model_1412.pt"

EP_LEN_S = 20.0
TARGET_HOLD_S = 15.0
QUICK_EPS = 5
MAX_TRAIN_ATTEMPTS = 3

ENV = os.environ.copy()
ENV.update(
    HOME="/root",
    CUDA_VISIBLE_DEVICES="0",
    WANDB_MODE="disabled",
    MUJOCO_GL="egl",
    PYTHONUNBUFFERED="1",
)
ENV["PATH"] = "/root/miniconda3/envs/q1-train/bin:" + ENV.get("PATH", "")

REFZ = {"env.reference.seated_pelvis_z": "0.267"}
DEF04_W3 = {
    "env.load_shaping.deficit_target": "0.40",
    "env.reward_weights.load_deficit": "-3.0",
}
DRIFT = {
    "env.reward_weights.seated_drift": "-1.0",
    "env.seated_drift.pelvis_speed_scale": "0.05",
    "env.seated_drift.pitch_rate_scale": "0.4",
}
LONG15_W6 = {
    "env.reward_weights.long_sit_progress": "6.0",
    "env.long_hold.target_s": "15.0",
}
FEET_ALWAYS = {
    "env.foot_unload_only_after_sit_achieved": "False",
    "env.reward_weights.foot_unload": "-1.0",
    "env.load_shaping.foot_unload_min_frac": "0.10",
    "env.reward_weights.foot_lift": "-1.0",
}
IMPACT = {
    "env.reward_weights.landing_impact": "-2.0",
    "env.landing_impact.max_support": "0.85",
    "env.landing_impact.max_down_speed": "0.06",
}
BWD_ALL = {
    "env.backward_penalty_only_after_sit_achieved": "False",
    "env.backward_penalty_after_sit_achieved": "True",
    "env.reward_weights.backward_pitch_angvel": "-0.5",
    "env.reward_weights.forbidden_contact": "-0.5",
}

# The stage-1g G2 recipe (the first policy that passes the acceptance).
BASE_ARGS = {
    "std-override": "0.08",
    "agent.algorithm.learning_rate": "0.0002",
    "agent.algorithm.entropy_coef": "0.0",
    "agent.algorithm.desired_kl": "0.005",
    "agent.algorithm.num_learning_epochs": "3",
    "env.ankle_cap.enabled": "True",
    "env.reward_weights.load_dense": "2.0",
    "env.reward_weights.sit_progress": "4.0",
    "env.reward_weights.foot_lift": "-0.1",
    "env.reward_weights.action_rate_l2": "-0.02",
    "env.backward_penalty_only_after_sit_achieved": "True",
    "env.reward_weights.backward_pitch_angvel": "-0.5",
    "env.reward_weights.foot_unload": "-0.5",
    "env.load_shaping.foot_unload_min_frac": "0.05",
    **REFZ,
    **LONG15_W6,
    **DEF04_W3,
    **DRIFT,
}


def _rec(name, parent, iters, over, steps=48):
    return {"name": name, "parent": parent, "iters": iters, "over": over, "steps": steps}


H1_FEET = _rec("H1_g2_feet_300", "g2", 300, {**FEET_ALWAYS})
H2_IMPACT = _rec("H2_g2_impact_300", "g2", 300, {**IMPACT})
H3_FEET_IMPACT = _rec("H3_g2_feet_impact_300", "g2", 300, {**FEET_ALWAYS, **IMPACT})
H4_BWD = _rec("H4_g2_bwdall_forb_300", "g2", 300, {**BWD_ALL})
H5_ALL = _rec("H5_g2_all_300", "g2", 300, {**FEET_ALWAYS, **IMPACT, **BWD_ALL})

# Cycle 0 from G2, in this order. Mid-night evidence (12-19 02:30): H1 (200 it)
# and the fist-assist I1 (300 it, no new penalty) both land in 10/10 episodes and
# then tip over 12-15 s after sit_achieved -- continued training alone fixes the
# landing -- so H3/H4 are deferred and the remaining time goes to chained runs.
CYCLE0_RECIPES = [H1_FEET, H2_IMPACT, H5_ALL]

# Later cycles: short low-noise fine-tunes chained from the current best.
# Mid-night evidence (12-19 06:00): chaining from H1@1611 for 300 more
# iterations at the G2 recipe (std 0.08, lr 2e-4) made the deterministic eval
# worse (H1_c1: max 3.98 s vs 10.56 s; I2@1700/1711: 0.2 s) while the noisy
# training rollouts stayed fine (I2 at it 300: 98 % tilt-only terminations,
# mean episode 15 s) -- the mean action drifts away from the behaviour that is
# being trained. So the chained runs anneal the exploration noise, shrink the
# step and are short; the hold-phase foot load is the remaining bottleneck.
FINE_TUNE = {
    "std-override": "0.03",
    "agent.algorithm.learning_rate": "0.00005",
    "agent.algorithm.desired_kl": "0.001",
}
HOLD_FEET_STRONG = {
    "env.reward_weights.foot_unload": "-2.0",
    "env.load_shaping.foot_unload_min_frac": "0.15",
}
CHAIN_ITERS = 150
CHAIN_RECIPES = [
    _rec("L1_best_ft_feet", "best", CHAIN_ITERS, {**FEET_ALWAYS, **FINE_TUNE}),
    _rec("L2_best_ft_all", "best", CHAIN_ITERS, {**FEET_ALWAYS, **IMPACT, **BWD_ALL, **FINE_TUNE}),
    _rec(
        "L3_best_ft_feet_stronghold", "best", CHAIN_ITERS,
        {**FEET_ALWAYS, **HOLD_FEET_STRONG, **FINE_TUNE},
    ),
]


def now() -> datetime:
    return datetime.now()


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def log(msg: str) -> None:
    line = f"[{now().strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "progress.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd: list[str], log_path: Path, timeout: float) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as lf:
        try:
            proc = subprocess.run(
                cmd, cwd=str(ROOT), env=ENV, stdout=lf, stderr=subprocess.STDOUT,
                timeout=max(30.0, float(timeout)),
            )
            return proc.returncode
        except subprocess.TimeoutExpired:
            lf.write(f"\n[stage1h] TIMEOUT after {timeout}s\n")
            return 124
        except Exception as exc:
            lf.write(f"\n[stage1h] EXCEPTION {exc!r}\n")
            return 125


def latest_checkpoint(run_name: str) -> Path | None:
    dirs = list((ROOT / "logs/rsl_rl/q1_sit_stand_stool").glob(f"*_{run_name}"))
    if not dirs:
        return None
    rd = sorted(dirs, key=lambda p: p.stat().st_mtime)[-1]
    ckpts = []
    for p in rd.glob("model_*.pt"):
        m = re.search(r"model_(\d+)\.pt$", p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    return max(ckpts)[1] if ckpts else None


def all_checkpoints(ckpt: Path) -> list[Path]:
    out = []
    for p in ckpt.parent.glob("model_*.pt"):
        m = re.search(r"model_(\d+)\.pt$", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return [p for _, p in sorted(out)]


def earlier_targets(parent_ckpt: Path, iters: int, ckpt: Path) -> list[Path]:
    """The 2/3- and 1/3-point checkpoints of a run (latest first).

    The trainer numbers checkpoints by absolute iteration and also saves the
    completed-iteration targets (start + k - 1 for k = iters/3, 2*iters/3,
    iters). Performance can peak before the last third, so those two are the
    ones worth a fallback screening; if the numbering does not match, fall
    back to the two checkpoints before the last one.
    """
    cands: list[Path] = []
    m = re.search(r"model_(\d+)\.pt$", parent_ckpt.name)
    if m:
        start = int(m.group(1))
        third = max(1, iters // 3)
        for k in (2 * third, third):
            p = ckpt.parent / f"model_{start + k - 1}.pt"
            if p.exists() and p != ckpt:
                cands.append(p)
    if not cands:
        cands = [p for p in all_checkpoints(ckpt) if p != ckpt][-2:][::-1]
    return cands


def eval_metrics(res: dict) -> dict:
    eps = res.get("episodes_detail") or []
    long_max = sorted(float(e.get("long_sit_max_duration", 0.0)) for e in eps)
    final_runs = sorted(float(e.get("long_sit_final_duration", 0.0)) for e in eps)
    return {
        "episodes": len(eps),
        "hold_pass_count": int(res.get("hold_pass_count", 0)),
        "hold_15s_reached_count": int(res.get("hold_15s_reached_count", 0)),
        "sit_hold_count": int(res.get("sit_hold_achieved_count", 0)),
        "median_long_max": float(res.get("median_long_sit_max_duration", 0.0)),
        "max_long_max": float(res.get("max_long_sit_max_duration", 0.0)),
        "median_final_run": float(res.get("median_long_sit_final_duration", 0.0)),
        "max_final_run": float(res.get("max_long_sit_final_duration", 0.0)),
        "max_support_frac": float(res.get("max_support_frac", 0.0)),
        "soft_limit_episodes": int(res.get("joint_soft_limit_episodes", 0)),
        "elbow_exceed_episodes": int(res.get("elbow_actual_exceed_episodes", 0)),
        "failure_reason_counts": res.get("failure_reason_counts", {}),
        "long_max_sorted": long_max,
        "final_runs_sorted": final_runs,
    }


def score_tuple(m: dict) -> list:
    return [
        m["hold_pass_count"],
        m["hold_15s_reached_count"],
        m["sit_hold_count"],
        round(m["median_long_max"], 3),
        round(m["max_long_max"], 3),
        round(m["max_support_frac"], 3),
        -m["soft_limit_episodes"],
        -m["elbow_exceed_episodes"],
    ]


def quick_eval(ckpt: Path, name: str, episodes: int, timeout: float = 2400.0):
    out_dir = EVAL_ROOT / f"s1h_{name}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        PY, "-u", "scripts/evaluate_sit_stand.py",
        "--checkpoint", str(ckpt), "--stage", "sit",
        "--episodes", str(episodes), "--seed", "42",
        "--render", "false",
        "--episode-length-s", str(EP_LEN_S),
        "--long-target-s", str(TARGET_HOLD_S),
        "--out-dir", str(out_dir),
    ]
    log_path = OUT / f"eval_{name}.log"
    t0 = time.time()
    rc = run_cmd(cmd, log_path, timeout)
    el = time.time() - t0
    res_path = out_dir / "eval_results.json"
    if rc != 0 or not res_path.exists():
        return None, f"eval_rc={rc} ({log_path.name})", el
    try:
        return json.loads(res_path.read_text(encoding="utf-8")), "", el
    except Exception as exc:
        return None, f"parse_error={exc!r}", el


def write_progress_md(best: dict | None, records: list[dict]) -> None:
    lines = [
        "# 阶段一H 长时间坐稳优化进度（修复落座冲击）",
        "",
        f"更新时间：{now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"评估口径：{QUICK_EPS} 回合快速筛选，seed 42，20 s 回合 / 15 s 目标（验收条件未改）",
        "",
    ]
    if best:
        lines.append("## 当前最优")
        lines += [
            "```json",
            json.dumps(
                {k: best.get(k) for k in ("trial", "name", "cycle", "args", "ckpt", "quick")},
                indent=2, ensure_ascii=False,
            ),
            "```",
        ]
    lines += [
        "",
        "## 试验记录",
        "| # | 名称 | 起点 | 轮数 | pass15 | reached15 | sit1s | 中位最长s | 最大最长s | 末段最长s | 状态 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in records[-80:]:
        q = r.get("quick") or {}
        lines.append(
            f"| {r.get('trial')} | {r.get('name')} | {r.get('parent', '-')} | {r.get('iters', '-')} | "
            f"{q.get('hold_pass_count', '-')}/{q.get('episodes', '-')} | {q.get('hold_15s_reached_count', '-')} | "
            f"{q.get('sit_hold_count', '-')} | {q.get('median_long_max', '-')} | {q.get('max_long_max', '-')} | "
            f"{q.get('max_final_run', '-')} | {r.get('status', '-')} |"
        )
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "progress.md").write_text(text, encoding="utf-8")
    WIN.mkdir(parents=True, exist_ok=True)
    (WIN / "progress.md").write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-trials", default="2026-12-19 09:00:00")
    ap.add_argument("--hard-stop", default="2026-12-19 09:30:00")
    args = ap.parse_args()
    stop_trials = parse_dt(args.stop_trials)
    hard_stop = parse_dt(args.hard_stop)

    OUT.mkdir(parents=True, exist_ok=True)
    WIN.mkdir(parents=True, exist_ok=True)
    log(
        f"stage1h_opt start; stop_trials={stop_trials} hard_stop={hard_stop} "
        f"ep_len={EP_LEN_S}s target={TARGET_HOLD_S}s quick_eps={QUICK_EPS}"
    )
    log(
        "policy: cycle 0 = H1, H2, H5 from G2 (H3/H4 deferred); cycle>=1 = short "
        "low-noise fine-tunes from the best (L1 feet / L2 all / L3 feet+strong "
        "hold, std 0.03, lr 5e-5, 150 it); final re-eval always runs "
        "(>= 10 episodes, 20 if the window allows)"
    )

    records: list[dict] = []
    trials_path = OUT / "trials.jsonl"
    if trials_path.exists():
        for ln in trials_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    records.append(json.loads(ln))
                except Exception:
                    pass
    best_path = OUT / "best.json"
    best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else None
    best_ckpt = Path(best["ckpt"]) if best else None
    done_keys = {
        (int(r.get("cycle", 0)), r.get("name"))
        for r in records if r.get("status") in ("ok", "new_best")
    }
    trial_id = max([int(r.get("trial", 0)) for r in records] + [0]) + 1

    for bname, bck in (("bench_g2", G2_CKPT), ("bench_f2", F2_CKPT)):
        if (0, bname) in done_keys:
            continue
        if not bck.exists():
            log(f"bench skip {bname}: missing {bck}")
            continue
        res, err, el = quick_eval(bck, bname, QUICK_EPS)
        if res is None:
            log(f"bench {bname} failed: {err}")
            continue
        m = eval_metrics(res)
        rec = {
            "trial": trial_id, "name": bname, "cycle": 0, "iters": 0,
            "parent": "bench", "status": "ok", "ckpt": str(bck), "quick": m,
            "eval_elapsed_s": round(el, 1),
            "ts": now().isoformat(timespec="seconds"), "args": {},
        }
        if best is None or score_tuple(m) > score_tuple(best["quick"]):
            rec["status"] = "new_best"
            best = rec
            best_ckpt = bck
            shutil.copy2(bck, OUT / "best_model.pt")
            write_json(best_path, best)
            log(f"bench {bname} NEW BEST: {score_tuple(m)}")
        else:
            log(f"bench {bname}: {score_tuple(m)}")
        records.append(rec)
        append_jsonl(trials_path, rec)
        write_progress_md(best, records)
        trial_id += 1

    cycle = 0
    while now() < stop_trials and not (OUT / "STOP").exists() and not (OUT / "DONE").exists():
        recipes = CYCLE0_RECIPES if cycle == 0 else CHAIN_RECIPES
        for rec_def in recipes:
            if now() >= stop_trials or (OUT / "STOP").exists():
                break
            name = rec_def["name"] + (f"_c{cycle}" if cycle > 0 else "")
            if (cycle, name) in done_keys:
                continue
            # Cycles >= 1 chain from the current best instead of repeating
            # cycle 0 from G2 with the same seed.
            chained = cycle > 0 and best is not None and best.get("parent") != "bench"
            pkey = "best" if chained else rec_def.get("parent", "best")
            # No trained trial beat the bench yet: keep the original parent,
            # but with a new seed so the repeat is a fresh sample.
            seed = 42 + cycle
            if pkey == "l2":
                parent_ckpt, parent_label = L2_CKPT, "l2_814"
            elif pkey == "l9":
                parent_ckpt, parent_label = L9_CKPT, "l9_1100"
            elif pkey == "f1":
                parent_ckpt, parent_label = F1_CKPT, "f1_1113"
            elif pkey == "f2":
                parent_ckpt, parent_label = F2_CKPT, "f2_1113"
            elif pkey == "g2":
                parent_ckpt, parent_label = G2_CKPT, "g2_1412"
            else:
                parent_ckpt = best_ckpt if (best_ckpt and best_ckpt.exists()) else G2_CKPT
                parent_label = (
                    f"best(trial {best.get('trial')}:{best.get('name')})" if best else "g2_1412"
                )
            iters = int(rec_def["iters"])
            steps = int(rec_def.get("steps", 48))
            over = dict(BASE_ARGS)
            over.update({k: str(v) for k, v in rec_def["over"].items()})
            run_name = f"s1h_t{trial_id:02d}_{rec_def['name'][:24]}"
            cmd = [
                PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
                "--env.stage=sit", "--env.scene.num_envs=64",
                f"--env.episode-length-s={EP_LEN_S}",
                f"--agent.max-iterations={iters}",
                f"--agent.save-interval={max(10, min(50, iters // 6))}",
                f"--agent.num-steps-per-env={steps}", f"--agent.seed={seed}",
                "--agent.resume=True", "--agent.load-run=.*stage1h_start",
                "--agent.load-checkpoint=model_base.pt",
                "--agent.logger=tensorboard", f"--agent.run-name={run_name}",
            ]
            for k, v in over.items():
                cmd.append(f"--{k}={v}")
            start_dir = ROOT / START_DIR_NAME
            if start_dir.exists():
                shutil.rmtree(start_dir)
            start_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent_ckpt, start_dir / "model_base.pt")

            train_timeout = 900.0 + iters * (14.0 if steps <= 48 else 26.0)
            t0 = time.time()
            train_log = OUT / f"train_{trial_id:02d}_{rec_def['name']}.log"
            log(
                f"trial {trial_id} START {name} parent={parent_label} iters={iters} "
                f"steps={steps} seed={seed} timeout={train_timeout:.0f}s args={over}"
            )
            # A training process can die from a GPU fault ("CUDA error:
            # unspecified launch failure", 3 times tonight). Retry when it died
            # before saving any checkpoint; otherwise screen the last one saved.
            for attempt in range(1, MAX_TRAIN_ATTEMPTS + 1):
                if attempt > 1:
                    train_log = OUT / f"train_{trial_id:02d}_{rec_def['name']}_retry{attempt}.log"
                    log(f"trial {trial_id} training attempt {attempt}")
                rc = run_cmd(cmd, train_log, train_timeout)
                ckpt = latest_checkpoint(run_name)
                if rc == 0 or ckpt is not None:
                    break
            train_el = time.time() - t0
            if rc != 0:
                log(
                    f"trial {trial_id} WARNING training exited rc={rc} after {train_el:.0f}s "
                    f"(not {iters} iterations); evaluating the last saved checkpoint"
                )
            ckpt = latest_checkpoint(run_name)
            record = {
                "trial": trial_id, "name": name, "cycle": cycle,
                "parent": parent_label, "parent_ckpt": str(parent_ckpt),
                "iters": iters, "steps": steps, "seed": seed, "args": over, "run_name": run_name,
                "train_rc": rc, "train_elapsed_s": round(train_el, 1),
                "ckpt": str(ckpt) if ckpt else None,
                "train_log": str(train_log),
                "ts": now().isoformat(timespec="seconds"),
                "status": "trained",
            }
            if ckpt is None or not ckpt.exists():
                record["status"] = f"train_failed(rc={rc})"
                records.append(record)
                append_jsonl(trials_path, record)
                write_progress_md(best, records)
                log(f"trial {trial_id} FAILED training rc={rc}")
                trial_id += 1
                continue

            res, err, el = quick_eval(ckpt, f"t{trial_id:02d}_{rec_def['name']}", QUICK_EPS)
            if res is not None and best is not None:
                m_final = eval_metrics(res)
                if score_tuple(m_final) <= score_tuple(best["quick"]):
                    cands = earlier_targets(parent_ckpt, iters, ckpt)
                    for mid_ckpt in cands:
                        res_mid, err_mid, el_mid = quick_eval(
                            mid_ckpt, f"t{trial_id:02d}mid{mid_ckpt.stem}_{rec_def['name']}", QUICK_EPS
                        )
                        if res_mid is None:
                            continue
                        m_mid = eval_metrics(res_mid)
                        el += el_mid
                        if score_tuple(m_mid) > score_tuple(eval_metrics(res)):
                            log(
                                f"trial {trial_id} mid {mid_ckpt.name} better: "
                                f"final={score_tuple(m_final)} mid={score_tuple(m_mid)}"
                            )
                            res, err = res_mid, err_mid
                            ckpt = mid_ckpt
                            record["ckpt"] = str(ckpt)
            if res is None:
                record["status"] = f"eval_failed({err})"
                records.append(record)
                append_jsonl(trials_path, record)
                write_progress_md(best, records)
                log(f"trial {trial_id} EVAL FAILED {err}")
                trial_id += 1
                continue
            m = eval_metrics(res)
            record["quick"] = m
            record["eval_elapsed_s"] = round(el, 1)
            is_new_best = (best is None) or (score_tuple(m) > score_tuple(best["quick"]))
            if is_new_best:
                record["status"] = "new_best"
                best = record
                best_ckpt = ckpt
                shutil.copy2(ckpt, OUT / "best_model.pt")
                write_json(best_path, best)
                log(f"trial {trial_id} NEW BEST {name}: {score_tuple(m)}")
            else:
                record["status"] = "ok"
            records.append(record)
            append_jsonl(trials_path, record)
            write_progress_md(best, records)
            log(
                f"trial {trial_id} DONE {name}: quick={score_tuple(m)} "
                f"eval_s={el:.0f} train_s={train_el:.0f}"
            )
            trial_id += 1
        cycle += 1

    final20 = None
    if best_ckpt is not None and best_ckpt.exists():
        remain = (hard_stop - now()).total_seconds()
        # Always re-evaluate the best model on >= 10 episodes (20 when the
        # window allows): the 5-episode screening is too noisy to report, and
        # episodes are not reproducible run-to-run even with the same seed.
        eps_final = 20 if remain > 2600 else 10
        t0 = time.time()
        res, err, el = quick_eval(
            best_ckpt, f"final{eps_final}_seed42", eps_final, timeout=2400.0,
        )
        if res is not None:
            final20 = eval_metrics(res)
            final20["eval_elapsed_s"] = round(time.time() - t0, 1)
            log(f"final{eps_final} seed42: {score_tuple(final20)} fail={final20['failure_reason_counts']}")
        else:
            log(f"final confirm failed: {err}")

    final = {
        "generated_at": now().strftime("%Y-%m-%d %H:%M:%S"),
        "best": best,
        "final20_seed42": final20,
        "ep_len_s": EP_LEN_S,
        "target_hold_s": TARGET_HOLD_S,
        "trials": len(records),
    }
    write_json(OUT / "final.json", final)
    write_progress_md(best, records)
    lines = [
        "# 阶段一H 长时间坐稳优化结果（修复落座冲击）",
        "",
        f"生成时间：{final['generated_at']}",
        f"试验数：{len(records)}",
        f"最优试次：{best.get('trial')} {best.get('name')}" if best else "无",
        "",
        "## 最优（快速筛选）",
        "```json",
        json.dumps(best, indent=2, ensure_ascii=False) if best else "{}",
        "```",
        "",
        "## 最优模型多回合复评（seed 42）",
        "```json",
        json.dumps(final20, indent=2, ensure_ascii=False) if final20 else "{}",
        "```",
    ]
    report = "\n".join(lines) + "\n"
    (OUT / "stage1h_opt_report.md").write_text(report, encoding="utf-8")
    WIN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT / "stage1h_opt_report.md", WIN / "stage1h_opt_report.md")
    shutil.copy2(OUT / "trials.jsonl", WIN / "trials.jsonl")
    if best_ckpt is not None and best_ckpt.exists():
        shutil.copy2(OUT / "best_model.pt", WIN / "best_model.pt")
    (OUT / "DONE").write_text(now().isoformat(timespec="seconds"), encoding="utf-8")
    log("stage1h_opt finished")


if __name__ == "__main__":
    main()
