#!/usr/bin/env python
"""Stage 1b long-hold optimizer: gamma/discount + trust-region sweep.

Key hypothesis: default PPO gamma=0.99 has an effective horizon of ~2 s, so
the policy has no incentive to prevent the slow backward tip at ~2.4-4 s.
Sweep gamma 0.995/0.998/0.999 with conservative lr/std/trust-region and the
post-sit backward/foot-unload shaping; also evaluate the mid checkpoint.

Official target: continuous stable sit for 15 s within a 20 s episode, hold
to episode end, no failure termination (16/20 per seed).  Starts from the
overnight best model_734 (median ~2.2 s, tips backward at ~4 s) and tries,
one factor at a time, the task-book B (backward pitch-rate penalty ONLY after
sit_achieved) and C (dense single-foot unloading penalty after sit_achieved)
shaping variants, plus longer training / lr / std variants.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/root/q1-training/q1-sit-stand-stool")
PY = "/root/miniconda3/envs/q1-train/bin/python"
OUT = ROOT / "logs/stage1b"
WIN = Path("/mnt/d/Q1Sim/sit_stand_checks/long_hold/opt_stage1b")
EVAL_ROOT = ROOT / "eval_outputs"
START_DIR_NAME = "logs/rsl_rl/q1_sit_stand_stool/stage1b_start"
BASE_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_02-25-48_overnight_t30_C2_base_cont20/model_734.pt"
T26_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_02-06-27_overnight_t26_C12_std012/model_715.pt"
BASE546_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-16_19-44-35_r4_A_100/model_546.pt"

EP_LEN_S = 20.0
TARGET_HOLD_S = 15.0

ENV = os.environ.copy()
ENV.update(
    HOME="/root",
    CUDA_VISIBLE_DEVICES="0",
    WANDB_MODE="disabled",
    MUJOCO_GL="egl",
    PYTHONUNBUFFERED="1",
)
ENV["PATH"] = "/root/miniconda3/envs/q1-train/bin:" + ENV.get("PATH", "")

BASE_ARGS = {
    "std-override": "0.08",
    "agent.algorithm.learning_rate": "0.0002",
    "agent.algorithm.entropy_coef": "0.0",
    "agent.algorithm.desired_kl": "0.005",
    "agent.algorithm.num_learning_epochs": "3",
    "env.ankle_cap.enabled": "True",
    "env.reward_weights.load_dense": "2.0",
    "env.reward_weights.sit_progress": "4.0",
    "env.reward_weights.load_deficit": "-1.0",
    "env.reward_weights.foot_lift": "-0.1",
    "env.reward_weights.action_rate_l2": "-0.02",
}

RECIPES = [
    {"name": "G1_g995_lr5e5_std05", "parent": "best", "iters": 20, "over": {
        "agent.algorithm.gamma": "0.995",
        "agent.algorithm.learning_rate": "0.00005",
        "std-override": "0.05",
    }},
    {"name": "G2_g998_lr5e5_std05", "parent": "best", "iters": 20, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.00005",
        "std-override": "0.05",
    }},
    {"name": "G3_g999_lr5e5_std05", "parent": "best", "iters": 20, "over": {
        "agent.algorithm.gamma": "0.999",
        "agent.algorithm.learning_rate": "0.00005",
        "std-override": "0.05",
    }},
    {"name": "G4_g998_lr1e4_std08", "parent": "best", "iters": 25, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.0001",
        "std-override": "0.08",
    }},
    {"name": "G5_g998_lr5e5_BC", "parent": "best", "iters": 30, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.00005",
        "std-override": "0.05",
        "env.backward_penalty_only_after_sit_achieved": "True",
        "env.reward_weights.backward_pitch_angvel": "-0.5",
        "env.reward_weights.foot_unload": "-0.5",
        "env.load_shaping.foot_unload_min_frac": "0.05",
    }},
    {"name": "G6_g998_lr3e5_BC", "parent": "best", "iters": 30, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.00003",
        "std-override": "0.05",
        "env.backward_penalty_only_after_sit_achieved": "True",
        "env.reward_weights.backward_pitch_angvel": "-0.5",
        "env.reward_weights.foot_unload": "-0.5",
        "env.load_shaping.foot_unload_min_frac": "0.05",
    }},
    {"name": "G7_g995_tight_BC", "parent": "best", "iters": 30, "over": {
        "agent.algorithm.gamma": "0.995",
        "agent.algorithm.learning_rate": "0.0001",
        "agent.algorithm.clip_param": "0.1",
        "agent.algorithm.num_learning_epochs": "2",
        "agent.algorithm.desired_kl": "0.003",
        "std-override": "0.05",
        "env.backward_penalty_only_after_sit_achieved": "True",
        "env.reward_weights.backward_pitch_angvel": "-1.0",
        "env.reward_weights.foot_unload": "-1.0",
        "env.load_shaping.foot_unload_min_frac": "0.05",
    }},
    {"name": "G8_t26_g998_BC", "parent": "t26", "iters": 25, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.00005",
        "std-override": "0.05",
        "env.backward_penalty_only_after_sit_achieved": "True",
        "env.reward_weights.backward_pitch_angvel": "-0.5",
        "env.reward_weights.foot_unload": "-0.5",
        "env.load_shaping.foot_unload_min_frac": "0.05",
    }},
    {"name": "G9_base546_g998_40", "parent": "base546", "iters": 40, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.0001",
        "std-override": "0.08",
    }},
    {"name": "G10_g998_lr5e5_40_up1_BC", "parent": "best", "iters": 40, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.00005",
        "std-override": "0.05",
        "env.reward_weights.upright": "1.0",
        "env.backward_penalty_only_after_sit_achieved": "True",
        "env.reward_weights.backward_pitch_angvel": "-0.5",
        "env.reward_weights.foot_unload": "-0.5",
        "env.load_shaping.foot_unload_min_frac": "0.05",
    }},
    {"name": "G11_g998_footOnly", "parent": "best", "iters": 30, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.00005",
        "std-override": "0.05",
        "env.reward_weights.foot_unload": "-1.0",
        "env.load_shaping.foot_unload_min_frac": "0.05",
    }},
    {"name": "G12_g998_backOnly", "parent": "best", "iters": 30, "over": {
        "agent.algorithm.gamma": "0.998",
        "agent.algorithm.learning_rate": "0.00005",
        "std-override": "0.05",
        "env.backward_penalty_only_after_sit_achieved": "True",
        "env.reward_weights.backward_pitch_angvel": "-1.0",
    }},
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
            lf.write(f"\n[stage1] TIMEOUT after {timeout}s\n")
            return 124
        except Exception as exc:
            lf.write(f"\n[stage1] EXCEPTION {exc!r}\n")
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


def quick_eval(ckpt: Path, name: str, episodes: int, timeout: float = 1800.0) -> tuple[dict | None, str, float]:
    out_dir = EVAL_ROOT / f"s1_{name}"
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
    lines = ["# 阶段一B 长时间坐稳优化进度", "", f"更新时间：{now().strftime('%Y-%m-%d %H:%M:%S')}", ""]
    if best:
        lines.append("## 当前最优（2 回合快速筛选，seed 42，20 s 回合 / 15 s 目标）")
        lines += ["```json", json.dumps({k: best.get(k) for k in ("trial", "name", "cycle", "args", "ckpt", "quick")}, indent=2, ensure_ascii=False), "```"]
    lines += ["", "## 试验记录", "| # | 名称 | 轮数 | pass15 | reached15 | sit1s | 中位最长s | 最大最长s | 状态 |", "|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in records[-80:]:
        q = r.get("quick") or {}
        lines.append(
            f"| {r.get('trial')} | {r.get('name')} | {r.get('iters', '-')} | "
            f"{q.get('hold_pass_count', '-')}/{q.get('episodes', '-')} | {q.get('hold_15s_reached_count', '-')} | "
            f"{q.get('sit_hold_count', '-')} | {q.get('median_long_max', '-')} | {q.get('max_long_max', '-')} | {r.get('status', '-')} |"
        )
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "progress.md").write_text(text, encoding="utf-8")
    WIN.mkdir(parents=True, exist_ok=True)
    (WIN / "progress.md").write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-trials", default="2026-12-17 11:40:00")
    ap.add_argument("--hard-stop", default="2026-12-17 12:10:00")
    args = ap.parse_args()
    stop_trials = parse_dt(args.stop_trials)
    hard_stop = parse_dt(args.hard_stop)

    OUT.mkdir(parents=True, exist_ok=True)
    WIN.mkdir(parents=True, exist_ok=True)
    log(f"stage1b_opt start; stop_trials={stop_trials} hard_stop={hard_stop} ep_len={EP_LEN_S}s target={TARGET_HOLD_S}s")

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

    if best is None:
        res, err, el = quick_eval(BASE_CKPT, "bench_best734", 2)
        if res is not None:
            m = eval_metrics(res)
            rec = {
                "trial": 0, "name": "bench_best734", "cycle": 0, "iters": 0,
                "status": "new_best", "ckpt": str(BASE_CKPT), "quick": m,
                "eval_elapsed_s": round(el, 1), "ts": now().isoformat(timespec="seconds"),
                "args": {},
            }
            records.append(rec)
            append_jsonl(trials_path, rec)
            best = rec
            best_ckpt = BASE_CKPT
            shutil.copy2(BASE_CKPT, OUT / "best_model.pt")
            write_json(best_path, best)
            log(f"bench best734: {m}")
            write_progress_md(best, records)
        else:
            log(f"bench failed: {err}")

    trial_id = max([int(r.get("trial", 0)) for r in records] + [0]) + 1
    cycle = 0
    while now() < stop_trials and not (OUT / "STOP").exists() and not (OUT / "DONE").exists():
        for rec_def in RECIPES:
            if now() >= stop_trials or (OUT / "STOP").exists():
                break
            name = rec_def["name"] + (f"_c{cycle}" if cycle > 0 else "")
            if (cycle, name) in done_keys:
                continue
            pkey = rec_def.get("parent", "best")
            if pkey == "t26":
                parent_ckpt, parent_label = T26_CKPT, "t26_715"
            elif pkey == "base546":
                parent_ckpt, parent_label = BASE546_CKPT, "base546"
            else:
                parent_ckpt = best_ckpt if (best_ckpt and best_ckpt.exists()) else BASE_CKPT
                parent_label = f"best(trial {best.get('trial')}:{best.get('name')})" if best else "base734"
            iters = int(rec_def["iters"])
            over = dict(BASE_ARGS)
            over.update({k: str(v) for k, v in rec_def["over"].items()})
            run_name = f"stage1_t{trial_id:02d}_{rec_def['name'][:24]}"
            cmd = [
                PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
                "--env.stage=sit", "--env.scene.num_envs=64",
                f"--env.episode-length-s={EP_LEN_S}",
                f"--agent.max-iterations={iters}",
                f"--agent.save-interval={max(5, iters // 2)}",
                "--agent.num-steps-per-env=48", "--agent.seed=42",
                "--agent.resume=True", "--agent.load-run=.*stage1_start",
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

            t0 = time.time()
            train_log = OUT / f"train_{trial_id:02d}_{rec_def['name']}.log"
            log(f"trial {trial_id} START {name} parent={parent_label} iters={iters} args={over}")
            rc = run_cmd(cmd, train_log, 1500.0)
            train_el = time.time() - t0
            ckpt = latest_checkpoint(run_name)
            record = {
                "trial": trial_id, "name": name, "cycle": cycle,
                "parent": parent_label, "parent_ckpt": str(parent_ckpt),
                "iters": iters, "args": over, "run_name": run_name,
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
            res, err, el = quick_eval(ckpt, f"t{trial_id:02d}_{rec_def['name']}", 2)
            if res is not None and best is not None and iters >= 20:
                # Also screen the intermediate checkpoint when the final one
                # did not beat the current best (fine-tuning can overshoot).
                m_final = eval_metrics(res)
                if score_tuple(m_final) <= score_tuple(best["quick"]):
                    rd = ckpt.parent
                    mids = []
                    for p in rd.glob("model_*.pt"):
                        mm = re.search(r"model_(\d+)\.pt$", p.name)
                        if mm and p != ckpt:
                            mids.append((int(mm.group(1)), p))
                    if mids:
                        mid_ckpt = sorted(mids)[-1][1]
                        res_mid, err_mid, el_mid = quick_eval(mid_ckpt, f"t{trial_id:02d}mid_{rec_def['name']}", 2)
                        if res_mid is not None:
                            m_mid = eval_metrics(res_mid)
                            if score_tuple(m_mid) > score_tuple(m_final):
                                log(f"trial {trial_id} mid ckpt better: final={score_tuple(m_final)} mid={score_tuple(m_mid)}")
                                res, err, el = res_mid, err_mid, el + el_mid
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
            log(f"trial {trial_id} DONE {name}: quick={score_tuple(m)} eval_s={el:.0f} train_s={train_el:.0f}")
            trial_id += 1
        cycle += 1

    final = {
        "generated_at": now().strftime("%Y-%m-%d %H:%M:%S"),
        "best": best,
        "ep_len_s": EP_LEN_S,
        "target_hold_s": TARGET_HOLD_S,
    }
    write_json(OUT / "final.json", final)
    write_progress_md(best, records)
    lines = [
        "# 阶段一B 长时间坐稳优化过程结果",
        f"生成时间：{final['generated_at']}",
        f"最优试次：{best.get('trial')} {best.get('name')}" if best else "无",
        "```json",
        json.dumps(best, indent=2, ensure_ascii=False) if best else "{}",
        "```",
    ]
    report = "\n".join(lines) + "\n"
    (OUT / "stage1b_opt_report.md").write_text(report, encoding="utf-8")
    shutil.copy2(OUT / "stage1_opt_report.md", WIN / "stage1_opt_report.md")
    (OUT / "DONE").write_text(now().isoformat(timespec="seconds"), encoding="utf-8")
    log("stage1b_opt finished")


if __name__ == "__main__":
    main()
