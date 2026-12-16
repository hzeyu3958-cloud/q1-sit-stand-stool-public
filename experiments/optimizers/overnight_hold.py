#!/usr/bin/env python
"""Hold-extension optimizer for Q1-SitStand-Stool-v0 (stage sit): from the
best overnight checkpoint (continuous sit ~2.2 s, tips backward at ~4 s),
maximise pass_count (stable sit through episode) and sit duration.

Runs structured recipe trials: train from a parent checkpoint with small-std
/low-lr settings + reward shaping, then deterministic screening evaluation.
Keeps the best checkpoint by lexicographic score (sit_hold count, pass count,
median/max continuous sit, max support). Stops at --stop-trials, then runs full
20-episode validation (seed 42, seed 123 if time permits) and writes reports.

All resumable state lives in logs/overnight/ (trials.jsonl, best.json).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/root/q1-training/q1-sit-stand-stool")
PY = "/root/miniconda3/envs/q1-train/bin/python"
OUT = ROOT / "logs/overnight_hold"
WIN = Path("/mnt/d/Q1Sim/sit_stand_checks/overnight_hold")
EVAL_ROOT = ROOT / "eval_outputs"
START_DIR_NAME = "logs/rsl_rl/q1_sit_stand_stool/hold_start"

BASE = {
    "best30": ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_02-25-48_overnight_t30_C2_base_cont20/model_734.pt",
    "t26": ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_02-06-27_overnight_t26_C12_std012/model_715.pt",
    "base": ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-16_19-44-35_r4_A_100/model_546.pt",
    "e1": ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-16_23-07-07_r7_E_smallstd20/model_565.pt",
    "e2": ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-16_23-16-41_r7_E_smallstd60/model_604.pt",
}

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

# Recipe dicts: name, parent ('best'|'e1'|'e2'|'base'), iterations, overrides
# NOTE (2026-12-17 00:05): arm_forward_rad experiments were removed. Even
# -0.2 rad on the seated shoulder targets collapses sit (max_sup 0.66, pelvis
# hovers at z=0.345, sit_hold 0) because the policy cannot adapt instantly to
# a shifted action reference. The real failure chain in e1/e2 frame logs is:
# sit holds ~0.6 s -> a foot lifts -> balance loss -> wrist touches seat.
# So recipes now keep the reference pose unchanged and focus on foot/seat
# holding rewards, training length, std and learning rate.
RECIPES = [
    {
        "name": "H1_cont20",
        "parent": "best",
        "iters": 20,
        "over": {},
    },
    {
        "name": "H2_upright1",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.reward_weights.upright": "1.0",
        },
    },
    {
        "name": "H3_upright3",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.reward_weights.upright": "3.0",
        },
    },
    {
        "name": "H4_back_always_m1",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.backward_penalty_after_sit_achieved": "True",
            "env.reward_weights.backward_pitch_angvel": "-1.0",
        },
    },
    {
        "name": "H5_back_always_m3",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.backward_penalty_after_sit_achieved": "True",
            "env.reward_weights.backward_pitch_angvel": "-3.0",
        },
    },
    {
        "name": "H6_up2_back_m2",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.backward_penalty_after_sit_achieved": "True",
            "env.reward_weights.backward_pitch_angvel": "-2.0",
            "env.reward_weights.upright": "2.0",
        },
    },
    {
        "name": "H7_up3_back_m2_seat4",
        "parent": "best",
        "iters": 30,
        "over": {
            "env.backward_penalty_after_sit_achieved": "True",
            "env.reward_weights.backward_pitch_angvel": "-2.0",
            "env.reward_weights.upright": "3.0",
            "env.reward_weights.seat_support": "4.0",
        },
    },
    {
        "name": "H8_feet_hold",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.reward_weights.feet_both": "1.5",
            "env.reward_weights.foot_lift": "-0.4",
        },
    },
    {
        "name": "H9_ref_tracking3",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.reward_weights.ref_tracking": "3.0",
        },
    },
    {
        "name": "H10_lr1e4_40_up2_back",
        "parent": "best",
        "iters": 40,
        "over": {
            "agent.algorithm.learning_rate": "0.0001",
            "env.backward_penalty_after_sit_achieved": "True",
            "env.reward_weights.backward_pitch_angvel": "-1.0",
            "env.reward_weights.upright": "2.0",
        },
    },
    {
        "name": "H11_std012_up2_back2",
        "parent": "best",
        "iters": 25,
        "over": {
            "std-override": "0.12",
            "env.backward_penalty_after_sit_achieved": "True",
            "env.reward_weights.backward_pitch_angvel": "-2.0",
            "env.reward_weights.upright": "2.0",
        },
    },
    {
        "name": "H12_sitprog8_seat4_up1",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.reward_weights.sit_progress": "8.0",
            "env.reward_weights.seat_support": "4.0",
            "env.reward_weights.upright": "1.0",
        },
    },
    {
        "name": "H13_lr1e4_60_up2_back2",
        "parent": "best",
        "iters": 60,
        "over": {
            "agent.algorithm.learning_rate": "0.0001",
            "env.backward_penalty_after_sit_achieved": "True",
            "env.reward_weights.backward_pitch_angvel": "-2.0",
            "env.reward_weights.upright": "2.0",
        },
    },
    {
        "name": "H14_back_m5",
        "parent": "best",
        "iters": 25,
        "over": {
            "env.backward_penalty_after_sit_achieved": "True",
            "env.reward_weights.backward_pitch_angvel": "-5.0",
        },
    },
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
    t0 = time.time()
    with log_path.open("w", encoding="utf-8", errors="replace") as lf:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                env=ENV,
                stdout=lf,
                stderr=subprocess.STDOUT,
                timeout=max(30.0, float(timeout)),
            )
            return proc.returncode
        except subprocess.TimeoutExpired:
            lf.write(f"\n[overnight] TIMEOUT after {time.time()-t0:.1f}s\n")
            return 124
        except Exception as exc:  # pragma: no cover
            lf.write(f"\n[overnight] EXCEPTION {exc!r}\n")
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
    if not ckpts:
        return None
    return max(ckpts)[1]


def eval_metrics(res: dict) -> dict:
    eps = res.get("episodes_detail") or []
    sit_runs = sorted(float(e.get("sit_stable_max_duration", 0.0)) for e in eps)
    med = float(res.get("median_sit_stable_max_duration", 0.0))
    return {
        "episodes": len(eps),
        "sit_hold_count": int(res.get("sit_hold_achieved_count", 0)),
        "pass_count": int(res.get("success_count", 0)),
        "median_sit": med,
        "max_sit": float(res.get("max_sit_stable_duration", 0.0)),
        "max_support_frac": float(res.get("max_support_frac", 0.0)),
        "soft_limit_episodes": int(res.get("joint_soft_limit_episodes", 0)),
        "elbow_exceed_episodes": int(res.get("elbow_actual_exceed_episodes", 0)),
        "failure_reason_counts": res.get("failure_reason_counts", {}),
        "sit_runs_sorted": sit_runs,
    }


def score_tuple(m: dict) -> list:
    # Lexicographic; higher is better. Hold-extension phase: whole-episode
    # stability (pass_count) first, then keeping the 1 s sit hold, then
    # duration and balance quality.
    return [
        m["pass_count"],
        m["sit_hold_count"],
        round(m["median_sit"], 3),
        round(m["max_sit"], 3),
        round(m["max_support_frac"], 3),
        -m["soft_limit_episodes"],
        -m["elbow_exceed_episodes"],
    ]


def quick_eval(ckpt: Path, name: str, episodes: int, max_steps: int) -> tuple[dict | None, str, float]:
    out_dir = EVAL_ROOT / f"hold_{name}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        PY, "-u", "scripts/evaluate_sit_stand.py",
        "--checkpoint", str(ckpt),
        "--stage", "sit",
        "--episodes", str(episodes),
        "--seed", "42",
        "--render", "false",
        "--max-steps", str(max_steps),
        "--out-dir", str(out_dir),
    ]
    log_path = OUT / f"eval_{name}.log"
    t0 = time.time()
    rc = run_cmd(cmd, log_path, 2700.0)
    el = time.time() - t0
    res_path = out_dir / "eval_results.json"
    if rc != 0 or not res_path.exists():
        return None, f"eval_rc={rc} ({log_path.name})", el
    try:
        res = json.loads(res_path.read_text(encoding="utf-8"))
        return res, "", el
    except Exception as exc:
        return None, f"parse_error={exc!r}", el


def extract_train_summary(run_name: str) -> dict:
    dirs = list((ROOT / "logs/rsl_rl/q1_sit_stand_stool").glob(f"*_{run_name}"))
    if not dirs:
        return {}
    logs = [d for d in dirs]
    # training console log is logs/train/<run_name>.console.log
    lp = ROOT / "logs/train" / f"{run_name}.console.log"
    if not lp.exists():
        # try any log containing run name
        cand = list((ROOT / "logs/train").glob(f"*{run_name}*"))
        if cand:
            lp = cand[0]
    if not lp.exists():
        return {}
    text = lp.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks, cur = [], []
    for line in text:
        if "Learning iteration" in line:
            if cur:
                blocks.append(cur)
            cur = [line]
        elif cur:
            cur.append(line)
    if cur:
        blocks.append(cur)
    if not blocks:
        return {}
    b = blocks[-1]
    def get(pat):
        for l in b:
            if re.search(pat, l):
                return l.split(":")[-1].strip()
        return None
    return {
        "mean_reward": get("Mean reward"),
        "ep_len": get("Mean episode length"),
        "action_std": get("Mean action std"),
        "ref_tracking": get("Reward/ref_tracking"),
        "seat_support": get("Reward/seat_support"),
        "load_dense": get("Reward/load_dense"),
        "load_deficit": get("Reward/load_deficit"),
        "sit_progress": get("Reward/sit_progress"),
        "time_out": get("Termination/time_out"),
        "tilt": get("Termination/tilt_exceeded"),
        "forb_torso": get("Termination/forbidden_torso_contact"),
        "forb_leg": get("Termination/forbidden_leg_contact"),
        "soft": get("Termination/joint_soft_limit"),
        "exit_line": text[-1][-200:] if text else "",
    }


def write_progress_md(best: dict, records: list[dict], final: dict | None = None) -> None:
    lines = ["# 夜间优化进度", "", f"更新时间：{now().strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines.append("## 当前最优（快速筛选口径 2 回合，seed 42，12 s 上限）" if not final else "## 最终结果")
    if best:
        lines.append("```json")
        lines.append(json.dumps(best, indent=2, ensure_ascii=False))
        lines.append("```")
    if final:
        lines += ["", "## 最终 20 回合验证", "```json", json.dumps(final, indent=2, ensure_ascii=False), "```"]
    lines += ["", "## 试验记录", "| # | 试验 | 父模型 | 轮数 | sit_hold | pass | 中位s | 最大s | 最大承重 | soft | 状态 |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in records[-80:]:
        q = r.get("quick") or {}
        lines.append(
            f"| {r.get('trial')} | {r.get('name')} | {r.get('parent')} | {r.get('iters','-')} | "
            f"{q.get('sit_hold_count','-')}/{q.get('episodes','-')} | {q.get('pass_count','-')} | "
            f"{q.get('median_sit','-')} | {q.get('max_sit','-')} | {q.get('max_support_frac','-')} | "
            f"{q.get('soft_limit_episodes','-')} | {r.get('status','-')} |"
        )
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "progress.md").write_text(text, encoding="utf-8")
    WIN.mkdir(parents=True, exist_ok=True)
    (WIN / "progress.md").write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-trials", default="2026-12-17 04:30:00")
    ap.add_argument("--hard-stop", default="2026-12-17 05:55:00")
    ap.add_argument("--quick-episodes", type=int, default=2)
    ap.add_argument("--quick-max-steps", type=int, default=600)
    ap.add_argument("--cycle", type=int, default=0)
    args = ap.parse_args()
    stop_trials = parse_dt(args.stop_trials)
    hard_stop = parse_dt(args.hard_stop)

    OUT.mkdir(parents=True, exist_ok=True)
    WIN.mkdir(parents=True, exist_ok=True)
    log(f"overnight_opt start; stop_trials={stop_trials} hard_stop={hard_stop} quick_eps={args.quick_episodes}")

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

    def check_parent(parent: str) -> Path:
        nonlocal best_ckpt
        if parent == "best":
            if best_ckpt and best_ckpt.exists():
                return best_ckpt
            return BASE["base"]
        return BASE.get(parent, BASE["base"])

    # Initial benchmark of e1/e2 quick evals if best missing or to compare.
    if best is None:
        for tag in ("best30", "t26"):
            ck = BASE[tag]
            if not ck.exists():
                continue
            res, err, el = quick_eval(ck, f"bench_{tag}", args.quick_episodes, args.quick_max_steps)
            if res is None:
                log(f"bench {tag} failed: {err}")
                continue
            m = eval_metrics(res)
            rec = {
                "trial": 0, "name": f"bench_{tag}", "parent": tag, "iters": 0,
                "status": "benchmark", "ckpt": str(ck), "quick": m,
                "eval_elapsed_s": round(el, 1), "ts": now().isoformat(timespec="seconds"),
            }
            records.append(rec)
            append_jsonl(trials_path, rec)
            if best is None or score_tuple(m) > score_tuple(best["quick"]):
                best = rec
                best_ckpt = ck
                shutil.copy2(ck, OUT / "best_model.pt")
                write_json(best_path, best)
                log(f"new best <- {rec['name']} score={score_tuple(m)}")
            write_progress_md(best, records)
            log(f"bench {tag}: {m}")

    trial_id = max([int(r.get("trial", 0)) for r in records] + [0]) + 1
    done_keys = {
        (int(r.get("cycle", 0)), r.get("name"))
        for r in records
        if r.get("status") in ("ok", "new_best")
    }
    cycle = int(args.cycle)
    stop_requested = (OUT / "STOP").exists()
    while now() < stop_trials and not stop_requested:
        stop_requested = (OUT / "STOP").exists()
        if stop_requested:
            break
        if cycle > 0:
            # Later cycles all refine current best.
            cycle_recipes = [dict(r, parent="best") for r in RECIPES]
        else:
            cycle_recipes = RECIPES
        for rec_def in cycle_recipes:
            if now() >= stop_trials or (OUT / "STOP").exists():
                break
            parent_key = rec_def["parent"]
            parent_ckpt = check_parent(parent_key)
            if parent_key == "best" and best_ckpt is not None and best_ckpt.exists():
                parent_label = f"best(trial {best.get('trial')}:{best.get('name')})"
            else:
                parent_label = parent_key
            name = rec_def["name"] + (f"_c{cycle}" if cycle > 0 else "")
            if (cycle, name) in done_keys:
                continue
            run_name = f"hold_t{trial_id:02d}_{rec_def['name'][:28]}"
            iters = int(rec_def["iters"])
            over = dict(BASE_ARGS)
            over.update({k: str(v) for k, v in rec_def["over"].items()})
            # build training cli
            cmd = [
                PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
                "--env.stage=sit", "--env.scene.num_envs=64",
                f"--agent.max-iterations={iters}",
                f"--agent.save-interval={iters}",
                "--agent.num-steps-per-env=48", "--agent.seed=42",
                "--agent.resume=True", "--agent.load-run=.*overnight_start",
                "--agent.load-checkpoint=model_base.pt",
                "--agent.logger=tensorboard", f"--agent.run-name={run_name}",
            ]
            for k, v in over.items():
                cmd.append(f"--{k}={v}")
            # prepare start dir (fresh copy of parent)
            start_dir = ROOT / START_DIR_NAME
            if start_dir.exists():
                shutil.rmtree(start_dir)
            start_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent_ckpt, start_dir / "model_base.pt")
            t0 = time.time()
            train_log = OUT / f"train_{trial_id:02d}_{rec_def['name']}.log"
            log(f"trial {trial_id} START {name} parent={parent_label} iters={iters} args={over}")
            rc = run_cmd(cmd, train_log, 1200.0)
            train_el = time.time() - t0
            ckpt = latest_checkpoint(run_name)
            record = {
                "trial": trial_id, "name": name, "cycle": cycle, "parent": parent_label,
                "parent_ckpt": str(parent_ckpt), "iters": iters, "args": over,
                "run_name": run_name, "train_rc": rc,
                "train_elapsed_s": round(train_el, 1),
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
            record["train_summary"] = extract_train_summary(run_name)
            # quick eval
            res, err, el = quick_eval(ckpt, f"t{trial_id:02d}_{rec_def['name']}", args.quick_episodes, args.quick_max_steps)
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
            record["status"] = "ok"
            is_new_best = (best is None) or (score_tuple(m) > score_tuple(best["quick"]))
            if is_new_best:
                record["status"] = "new_best"
                best = record
                best_ckpt = ckpt
                shutil.copy2(ckpt, OUT / "best_model.pt")
                write_json(best_path, best)
                log(f"trial {trial_id} NEW BEST {name}: {score_tuple(m)}")
                # Trigger a full 20-ep validation if quick looks promising.
                if m["pass_count"] >= 1 or m["median_sit"] >= 4.0:
                    full_res, ferr, fel = quick_eval(ckpt, f"full_t{trial_id:02d}", 20, 0)
                    if full_res is not None:
                        fm = eval_metrics(full_res)
                        record["full20_seed42"] = fm
                        best["full20_seed42"] = fm
                        write_json(best_path, best)
                        log(f"trial {trial_id} FULL20 seed42: {score_tuple(fm)}")
                    else:
                        log(f"trial {trial_id} full20 failed: {ferr}")
            records.append(record)
            append_jsonl(trials_path, record)
            write_progress_md(best, records)
            log(f"trial {trial_id} DONE {name}: quick={score_tuple(m)} eval_s={el:.0f} train_s={train_el:.0f}")
            trial_id += 1
        cycle += 1

    # ---------------- final validation & report ----------------
    log("trials phase done; starting final validation")
    final: dict = {"generated_at": now().strftime("%Y-%m-%d %H:%M:%S"), "best_before_final": best}
    if best is not None and best_ckpt is not None and best_ckpt.exists():
        # full seed 42
        if now() < hard_stop - __import__("datetime").timedelta(minutes=1):
            res, err, el = quick_eval(best_ckpt, "hold_final_seed42", 20, 0)
            if res is not None:
                final["seed42"] = eval_metrics(res)
                log(f"FINAL seed42: {score_tuple(final['seed42'])}")
            else:
                final["seed42_error"] = err
                log(f"FINAL seed42 failed: {err}")
        # seed 123 if enough time (reserve 20 min)
        if now() < hard_stop - __import__("datetime").timedelta(minutes=20):
            out_dir = EVAL_ROOT / "hold_final_seed123"
            if out_dir.exists():
                shutil.rmtree(out_dir)
            cmd = [
                PY, "-u", "scripts/evaluate_sit_stand.py",
                "--checkpoint", str(best_ckpt), "--stage", "sit",
                "--episodes", "20", "--seed", "123", "--render", "false",
                "--out-dir", str(out_dir),
            ]
            rc = run_cmd(cmd, OUT / "eval_final_seed123.log", 2700.0)
            rp = out_dir / "eval_results.json"
            if rc == 0 and rp.exists():
                final["seed123"] = eval_metrics(json.loads(rp.read_text(encoding="utf-8")))
                log(f"FINAL seed123: {score_tuple(final['seed123'])}")
            else:
                final["seed123_error"] = f"rc={rc}"
        # copy best artifacts
        try:
            best_dir = WIN
            best_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_ckpt, best_dir / "best_model.pt")
            shutil.copy2(OUT / "best.json", best_dir / "best.json")
            # copy params next to checkpoint
            params_dir = best_ckpt.parent / "params"
            if params_dir.exists():
                for p in params_dir.glob("*"):
                    shutil.copy2(p, best_dir / f"params_{p.name}")
        except Exception as exc:
            final["copy_error"] = repr(exc)
    write_json(OUT / "final.json", final)
    write_progress_md(best, records, final)

    # markdown report
    lines = [
        "# Q1 坐稳保持优化结果（延续夜间最优，目标 pass_count / 长时坐稳）", "",
        f"生成时间：{final['generated_at']}", "",
        "## 最优模型",
        "```json",
        json.dumps(final.get("best_before_final"), indent=2, ensure_ascii=False),
        "```",
        "", "## 最终验证", "```json",
        json.dumps({k: v for k, v in final.items() if k != "best_before_final"}, indent=2, ensure_ascii=False),
        "```", "", "## 试验汇总（最近 100 条）", "| # | 试验 | 父 | 轮数 | 状态 | sit_hold | pass | 中位s | 最大s | 最大承重 | soft |",
        "|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records[-100:]:
        q = r.get("quick") or {}
        lines.append(
            f"| {r.get('trial')} | {r.get('name')} | {r.get('parent')} | {r.get('iters','-')} | {r.get('status','-')} | "
            f"{q.get('sit_hold_count','-')}/{q.get('episodes','-')} | {q.get('pass_count','-')} | {q.get('median_sit','-')} | "
            f"{q.get('max_sit','-')} | {q.get('max_support_frac','-')} | {q.get('soft_limit_episodes','-')} |"
        )
    report = "\n".join(lines) + "\n"
    (OUT / "overnight_report.md").write_text(report, encoding="utf-8")
    (WIN / "overnight_report.md").write_text(report, encoding="utf-8")
    shutil.copy2(OUT / "overnight_report.md", Path("/mnt/d/Q1Sim/坐稳保持优化结果.md") if Path("/mnt/d/Q1Sim").exists() else OUT / "overnight_report.md")
    try:
        (OUT / "DONE").write_text(now().isoformat(timespec="seconds"), encoding="utf-8")
    except Exception:
        pass
    log("overnight_opt finished")


if __name__ == "__main__":
    main()
