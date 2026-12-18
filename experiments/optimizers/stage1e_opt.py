#!/usr/bin/env python
"""Stage 1e long-hold optimizer: stop the seated CREEP (frame-audit driven).

Frame-level audit of the best stage-1c policy (L2 model_814, 20 s episode):
  * 3.0-4.8 s: the joint targets are essentially CONSTANT (hip -1.12/-1.14,
    knee 0.85/1.10, ankle -0.36/-0.69) yet the body keeps creeping: pelvis
    slides backward and sinks (vz -0.006 -> -0.026 m/s), seat load creeps up
    0.23 -> 0.43, torso pitch drifts back +0.21 -> -0.03 rad;
  * 4.88 s: right foot unloads to 0 N, then both feet leave at 5.0 s while the
    seat takes 1.0-1.2 of body weight, torso pitch rate hits -3.9 rad/s and
    tilt reaches 0.93 rad -> tilt_exceeded at 5.24 s.
  => the policy is not holding an equilibrium, it is holding a pose that
     slowly collapses; the collapse only becomes visible to the reward when it
     is already fatal.

Stage 1d confirmed that rewarding the hold itself (long_sit_progress) plus a
longer horizon (gamma 0.995) is not enough on its own (median 1.86 -> 1.06 s).

This round adds the missing dense signal -- ``seated_drift`` (pelvis speed +
torso pitch rate while in PHASE_SIT) -- and tries it alone, with the long-hold
reward, with always-on foot planting, and with a lower weight-commitment
target. Acceptance criteria are NOT modified: 20 s episode, 15 s continuous
sit, full episode, no failure termination; evaluations always use 15 s.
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
OUT = ROOT / "logs/stage1e"
WIN = Path("/mnt/d/Q1Sim/sit_stand_checks/long_hold/opt_stage1e")
EVAL_ROOT = ROOT / "eval_outputs"
START_DIR_NAME = "logs/rsl_rl/q1_sit_stand_stool/stage1e_start"

L2_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_14-49-41_s1c_t05_L2_e1_commit06_BC_250/model_814.pt"
L9_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_16-16-40_s1c_t07_L9_l2_chain06_BC_300/model_1100.pt"

EP_LEN_S = 20.0
TARGET_HOLD_S = 15.0
QUICK_EPS = 3

ENV = os.environ.copy()
ENV.update(
    HOME="/root",
    CUDA_VISIBLE_DEVICES="0",
    WANDB_MODE="disabled",
    MUJOCO_GL="egl",
    PYTHONUNBUFFERED="1",
)
ENV["PATH"] = "/root/miniconda3/envs/q1-train/bin:" + ENV.get("PATH", "")

# 1c L2 recipe: the first policy that both commits weight and holds.
BASE_ARGS = {
    "std-override": "0.08",
    "agent.algorithm.learning_rate": "0.0002",
    "agent.algorithm.entropy_coef": "0.0",
    "agent.algorithm.desired_kl": "0.005",
    "agent.algorithm.num_learning_epochs": "3",
    "env.ankle_cap.enabled": "True",
    "env.reward_weights.load_dense": "2.0",
    "env.reward_weights.sit_progress": "4.0",
    "env.reward_weights.load_deficit": "-2.0",
    "env.load_shaping.deficit_target": "0.6",
    "env.reward_weights.foot_lift": "-0.1",
    "env.reward_weights.action_rate_l2": "-0.02",
    "env.backward_penalty_only_after_sit_achieved": "True",
    "env.reward_weights.backward_pitch_angvel": "-0.5",
    "env.reward_weights.foot_unload": "-0.5",
    "env.load_shaping.foot_unload_min_frac": "0.05",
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
    "env.load_shaping.foot_unload_min_frac": "0.12",
}


def _rec(name, parent, iters, over, steps=48):
    return {"name": name, "parent": parent, "iters": iters, "over": over, "steps": steps}


RECIPES = [
    # 1) isolate the new drift damping
    _rec("E4_l2_drift1_300", "l2", 300, {**DRIFT}),
    # 2) drift damping + long-hold reward
    _rec("E1_l2_drift1_long15_w6_300", "l2", 300, {**DRIFT, **LONG15_W6}),
    # 3) drift damping + long-hold + feet planted from the first sit frame
    _rec("E3_l2_drift2_long15_feet_300", "l2", 300, {
        **DRIFT,
        **LONG15_W6,
        **FEET_ALWAYS,
        "env.reward_weights.seated_drift": "-2.0",
    }),
    # 4) stop pushing for full weight transfer (tripod equilibrium instead)
    _rec("E5_l2_drift1_long15_feet_def04_300", "l2", 300, {
        **DRIFT,
        **LONG15_W6,
        **FEET_ALWAYS,
        "env.load_shaping.deficit_target": "0.4",
        "env.reward_weights.load_deficit": "-1.0",
    }),
    # 5) drift damping + longer horizon
    _rec("E2_l2_drift1_long15_g995_300", "l2", 300, {
        **DRIFT,
        **LONG15_W6,
        "agent.algorithm.gamma": "0.995",
    }),
    # 6) chain from the best of this round
    _rec("E6_best_chain_drift1_long15_300", "best", 300, {**DRIFT, **LONG15_W6}),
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
            lf.write(f"\n[stage1e] TIMEOUT after {timeout}s\n")
            return 124
        except Exception as exc:
            lf.write(f"\n[stage1e] EXCEPTION {exc!r}\n")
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
    out_dir = EVAL_ROOT / f"s1e_{name}"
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
        "# 阶段一E 长时间坐稳优化进度（抑制坐姿蠕变）",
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
    ap.add_argument("--stop-trials", default="2026-12-18 23:30:00")
    ap.add_argument("--hard-stop", default="2026-12-19 00:15:00")
    args = ap.parse_args()
    stop_trials = parse_dt(args.stop_trials)
    hard_stop = parse_dt(args.hard_stop)

    OUT.mkdir(parents=True, exist_ok=True)
    WIN.mkdir(parents=True, exist_ok=True)
    log(
        f"stage1e_opt start; stop_trials={stop_trials} hard_stop={hard_stop} "
        f"ep_len={EP_LEN_S}s target={TARGET_HOLD_S}s quick_eps={QUICK_EPS}"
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

    for bname, bck in (("bench_l2_814", L2_CKPT), ("bench_l9_1100", L9_CKPT)):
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
        for rec_def in RECIPES:
            if now() >= stop_trials or (OUT / "STOP").exists():
                break
            name = rec_def["name"] + (f"_c{cycle}" if cycle > 0 else "")
            if (cycle, name) in done_keys:
                continue
            pkey = rec_def.get("parent", "best")
            if pkey == "l2":
                parent_ckpt, parent_label = L2_CKPT, "l2_814"
            elif pkey == "l9":
                parent_ckpt, parent_label = L9_CKPT, "l9_1100"
            else:
                parent_ckpt = best_ckpt if (best_ckpt and best_ckpt.exists()) else L2_CKPT
                parent_label = (
                    f"best(trial {best.get('trial')}:{best.get('name')})" if best else "l2_814"
                )
            iters = int(rec_def["iters"])
            steps = int(rec_def.get("steps", 48))
            over = dict(BASE_ARGS)
            over.update({k: str(v) for k, v in rec_def["over"].items()})
            run_name = f"s1e_t{trial_id:02d}_{rec_def['name'][:24]}"
            cmd = [
                PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
                "--env.stage=sit", "--env.scene.num_envs=64",
                f"--env.episode-length-s={EP_LEN_S}",
                f"--agent.max-iterations={iters}",
                f"--agent.save-interval={max(10, iters // 3)}",
                f"--agent.num-steps-per-env={steps}", "--agent.seed=42",
                "--agent.resume=True", "--agent.load-run=.*stage1e_start",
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
                f"steps={steps} timeout={train_timeout:.0f}s args={over}"
            )
            rc = run_cmd(cmd, train_log, train_timeout)
            train_el = time.time() - t0
            ckpt = latest_checkpoint(run_name)
            record = {
                "trial": trial_id, "name": name, "cycle": cycle,
                "parent": parent_label, "parent_ckpt": str(parent_ckpt),
                "iters": iters, "steps": steps, "args": over, "run_name": run_name,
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
                    cands = [p for p in all_checkpoints(ckpt) if p != ckpt][-2:]
                    for mid_ckpt in reversed(cands):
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
        eps_final = 20 if remain > 2600 else (10 if remain > 1500 else (5 if remain > 900 else 0))
        if eps_final > 0:
            t0 = time.time()
            res, err, el = quick_eval(
                best_ckpt, f"final{eps_final}_seed42", eps_final,
                timeout=max(300.0, remain - 120.0),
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
        "# 阶段一E 长时间坐稳优化结果（抑制坐姿蠕变）",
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
    (OUT / "stage1e_opt_report.md").write_text(report, encoding="utf-8")
    WIN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT / "stage1e_opt_report.md", WIN / "stage1e_opt_report.md")
    shutil.copy2(OUT / "trials.jsonl", WIN / "trials.jsonl")
    if best_ckpt is not None and best_ckpt.exists():
        shutil.copy2(OUT / "best_model.pt", WIN / "best_model.pt")
    (OUT / "DONE").write_text(now().isoformat(timespec="seconds"), encoding="utf-8")
    log("stage1e_opt finished")


if __name__ == "__main__":
    main()
