#!/usr/bin/env python
"""Stage 1g long-hold optimizer: keep the seat load ABOVE the 0.20 threshold.

What stage 1f showed (F1 = reference height fixed to 0.267, nothing else):

  The robot now stays physically seated from ~2.4 s to ~18 s -- about 15.6 s of
  continuous seat contact with both feet down, tilt ~0.3 rad and pelvis xy
  inside the limit. But the measured "continuous sit" is still only 2.2 s,
  because ``sit_ok`` needs ``support_frac >= 0.20`` and the seat load hovers
  right at that boundary: it flickers 0.19-0.35 the whole time (feet carry
  60-80 % of the weight), so every dip below 0.20 resets the counter.
  A second, slower problem: the load creeps up over the hold (0.20 -> 0.35 ->
  0.63) until the feet leave the ground at ~18 s and the robot topples back.

So the remaining gap is NOT "can it hold the pose" (it can, for 15 s) but
  1) put a comfortable margin on the seat load (>= 0.35) so the 0.20 threshold
     is never crossed, and
  2) stop the slow creep that ends in a full weight transfer + topple.

This round starts from the F1 checkpoint and tries a REACHABLE load target
(0.40-0.45 instead of the 0.60 that the policy cannot sustain), an
arms-forward posture (moves the COM forward so more seat load is sustainable),
drift damping, and foot planting. Acceptance criteria are NOT modified: 20 s
episode, 15 s continuous sit (support_frac >= 0.20 throughout), full episode,
no failure termination; evaluations always use the 15 s target.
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
OUT = ROOT / "logs/stage1q"
WIN = Path("/mnt/d/Q1Sim/sit_stand_checks/long_hold/opt_stage1q")
EVAL_ROOT = ROOT / "eval_outputs"
START_DIR_NAME = "logs/rsl_rl/q1_sit_stand_stool/stage1q_start"

L2_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_14-49-41_s1c_t05_L2_e1_commit06_BC_250/model_814.pt"
L9_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-17_16-16-40_s1c_t07_L9_l2_chain06_BC_300/model_1100.pt"
# Stage 1f F1: reference height fixed to 0.267 -> physically seated for ~15.6 s,
# but the seat load flickers around the 0.20 acceptance threshold (median 2.20 s).
# Stage 1f F2: same + long-hold reward -> best so far (median 2.42 s, max 2.54 s).
F1_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-18_20-38-53_s1f_t03_F1_l2_refz267_300/model_1113.pt"
F2_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-18_21-16-33_s1f_t04_F2_l2_refz267_long15_w6_/model_1113.pt"
# Stage 1h winner (10-episode confirm: 10/10 sit 1 s, median 10.38 s, 0 pass --
# the pelvis slides to the sit_xy_max limit at ~13 s and then topples).
HBEST_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-19_06-40-26_s1h_t09_L1_best_ft_feet/model_1760.pt"
# Stage 1j J2: best so far (median 11.82 s, max 14.0 s, 3/5 episodes run the full 20 s).
J2_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-19_22-21-23_s1j_t04_J2_hbest_xymargin_w2_150/model_1909.pt"
# Stage 1m M2: measurement fix + seat-load band + x target 0.03 (median 11.22 s).
M2_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-20_02-52-56_s1m_t04_M2_j2_x03_band_150/model_2058.pt"
# Stage 1m M3 MID checkpoint: 4/5 full acceptance pass (17.8-18.5 s continuous,
# full 20 s episode, final frame seated, no termination). The final
# checkpoint of the same run degraded to 1/5, so continue from the mid one.
M3_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-20_03-17-07_s1m_t05_M3_j2_x03_band_arms_lr_1/model_2008.pt"
# Stage 1o O3 (penalties only, reference untouched): 4/6 pass, median 17.93 s.
# Changing the seated reference (lateral) breaks the policy during fine-tuning
# (O1/O2: 0/6, all torso contact), so this round keeps the reference fixed.
O3_CKPT = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-20_14-50-25_s1o_t05_O3_m3_slipyaw_footkeep_1/model_2157.pt"

EP_LEN_S = 20.0
TARGET_HOLD_S = 15.0
QUICK_EPS = 6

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
    "std-override": "0.03",
    "agent.algorithm.learning_rate": "0.00005",
    "agent.algorithm.entropy_coef": "0.0",
    "agent.algorithm.desired_kl": "0.001",
    "agent.algorithm.num_learning_epochs": "3",
    "env.ankle_cap.enabled": "True",
    "env.reward_weights.load_dense": "2.0",
    "env.reward_weights.sit_progress": "4.0",
    "env.reward_weights.foot_lift": "-1.0",
    "env.reward_weights.action_rate_l2": "-0.02",
    "env.backward_penalty_only_after_sit_achieved": "True",
    "env.reward_weights.backward_pitch_angvel": "-0.5",
    # foot_unload used to read ONE arbitrary contact point (0-3 N while the real
    # per-foot load was ~84 N), so it fired almost constantly. The sensors are
    # netforce now, but the term stays OFF this round: the two-sided seat-load
    # band is the only weight-distribution term.
    "env.reward_weights.foot_unload": "0.0",
    "env.reference.seated_pelvis_z": "0.267",
    "env.reward_weights.long_sit_progress": "6.0",
    "env.long_hold.target_s": "15.0",
    "env.reward_weights.load_deficit": "-3.0",
    "env.load_shaping.deficit_target": "0.40",
    "env.reward_weights.seated_drift": "-1.0",
    "env.seated_drift.pelvis_speed_scale": "0.05",
    "env.seated_drift.pitch_rate_scale": "0.4",
    "env.reward_weights.seat_xy_margin": "-2.0",
    "env.seat_xy_margin.margin": "0.06",
    "env.seat_xy_margin.scale": "0.04",
    "env.reward_weights.seat_load_band": "-1.0",
    "env.load_balance.low": "0.30",
    "env.load_balance.high": "0.70",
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


def _rec(name, parent, iters, over, steps=48, scratch=False):
    return {"name": name, "parent": parent, "iters": iters, "over": over,
            "steps": steps, "scratch": scratch}


REFZ = {"env.reference.seated_pelvis_z": "0.267"}
DEF04_W3 = {
    "env.load_shaping.deficit_target": "0.40",
    "env.reward_weights.load_deficit": "-3.0",
}

X03 = {"env.reference.seated_local_x": "0.03", "env.seat_xy_margin.margin": "0.03"}
ARMS = {"env.reference.arm_forward_rad": "-0.30"}
LR_BAL = {"env.reward_weights.foot_lr_imbalance": "-0.5"}
M3BASE = {**X03, **ARMS, **LR_BAL}
GENTLE = {"agent.algorithm.learning_rate": "0.00003"}

# 矢状面参考仍是按骨盆高度 0.33 算的旧 IK（髋 −65.5°/膝 77°/踝 −11.5°），
# 保持期残差 0.07–0.21 rad。换成保持期实际角的左右平均（对称化）。
SAG_SYM = {
    "env.reference.seated_hip_pitch": "-1.3290",   # −76.2°
    "env.reference.seated_knee": "1.2791",         # 73.3°
    "env.reference.seated_ankle_pitch": "-0.2400",  # −13.8°
}
# 侧向参考：对称化（s = −1，由站立姿态左右反号推出）
LAT_SYM = {
    "env.reference.seated_hip_roll_left": "-0.0497",
    "env.reference.seated_hip_roll_right": "0.0497",
    "env.reference.seated_hip_yaw_left": "-0.0209",
    "env.reference.seated_hip_yaw_right": "0.0209",
    "env.reference.seated_ankle_roll_left": "0.0050",
    "env.reference.seated_ankle_roll_right": "-0.0050",
}
# 侧向参考：非对称版（= 站立值 + 实测 PD 误差，只去预紧、不改姿势）
REF_LATERAL = {
    "env.reference.seated_hip_roll_left": "-0.1022",
    "env.reference.seated_hip_roll_right": "-0.0028",
    "env.reference.seated_hip_yaw_left": "0.0217",
    "env.reference.seated_hip_yaw_right": "0.0635",
    "env.reference.seated_ankle_roll_left": "-0.0509",
    "env.reference.seated_ankle_roll_right": "-0.0608",
}
# 单侧“不许后靠”：有符号俯仰低于 0.18 开始罚（失败回合在 0.13 时角速度跌破 −0.2）
PITCH_FLOOR = {
    "env.reward_weights.torso_pitch_floor": "-1.0",
    "env.foot_drift.pitch_floor": "0.18",
    "env.foot_drift.pitch_floor_scale": "0.10",
}
FOOT_KEEP = {
    "env.reward_weights.foot_drift": "-1.0",
    "env.foot_drift.deadzone": "0.02",
    "env.foot_drift.scale": "0.03",
}
SLIP_YAW = {
    "env.reward_weights.foot_slip": "-0.5",
    "env.foot_drift.slip_speed_scale": "0.05",
    "env.reward_weights.pelvis_yaw": "-1.0",
    "env.foot_drift.yaw_deadzone": "0.026",
    "env.foot_drift.yaw_scale": "0.035",
}
NEWIK03 = {
    "env.reference.seated_local_x": "0.03",
    "env.reference.seated_hip_pitch": "-1.5184",
    "env.reference.seated_knee": "1.6232",
    "env.reference.seated_ankle_pitch": "-0.1047",
    "env.seat_xy_margin.margin": "0.03",
}
PERTURB_SMALL = {
    "env.init_yaw_range": "0.017",
    "env.init_xy_range": "0.005",
    "env.init_stool_dx_range": "0.010",
}
SCRATCH = {
    "agent.algorithm.learning_rate": "0.0003",
    "agent.algorithm.desired_kl": "0.01",
    "agent.algorithm.entropy_coef": "0.005",
    "agent.algorithm.num_learning_epochs": "5",
    "env.reward_weights.load_deficit": "0.0",
    "env.reward_weights.action_rate_l2": "-0.01",
    "env.scene.num_envs": "128",
}

# Stage 1q (Q round, from 记录 2026-12-20 17:06 review):
# stay on P1's dense pitch lower-bound recipe. Raise the *floor* (0.18 -> 0.22 /
# 0.24) instead of raising the weight, keep slip/yaw terms untouched, and try
# aligning long_sit_progress with the 20 s episode. Each trial starts from the
# verified-best checkpoint of round P (no collinear multi-step continuation).
P1_RECIPE = {**M3BASE, **GENTLE, **SLIP_YAW, **FOOT_KEEP, **PITCH_FLOOR}

RECIPES = [
    # 1) P1 recipe + pitch floor 0.22
    _rec("Q1_floor022_150", "pbest", 150, {**P1_RECIPE, "env.foot_drift.pitch_floor": "0.22"}),
    # 2) P1 recipe + pitch floor 0.24
    _rec("Q2_floor024_150", "pbest", 150, {**P1_RECIPE, "env.foot_drift.pitch_floor": "0.24"}),
    # 3) floor 0.22 + long_sit_progress target 20 s (= episode length)
    _rec("Q3_floor022_long20_150", "pbest", 150, {
        **P1_RECIPE, "env.foot_drift.pitch_floor": "0.22", "env.long_hold.target_s": "20.0",
    }),
    # 4) floor 0.24 + long target 20 s
    _rec("Q4_floor024_long20_150", "pbest", 150, {
        **P1_RECIPE, "env.foot_drift.pitch_floor": "0.24", "env.long_hold.target_s": "20.0",
    }),
    # 5) chained fine-tune from the verified best (150 iters, floor 0.22 recipe)
    _rec("Q5_best_chain_150", "best", 150, {**P1_RECIPE, "env.foot_drift.pitch_floor": "0.22"}),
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
            lf.write(f"\n[stage1q] TIMEOUT after {timeout}s\n")
            return 124
        except Exception as exc:
            lf.write(f"\n[stage1q] EXCEPTION {exc!r}\n")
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
    out_dir = EVAL_ROOT / f"s1q_{name}"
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
        "--no-frame-log",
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
        "# 阶段一Q 长时间坐稳优化进度（P1 稠密下限带上移 0.22/0.24 + 长回合对齐）",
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
    ap.add_argument("--stop-trials", default="2026-12-20 09:00:00")
    ap.add_argument("--hard-stop", default="2026-12-20 09:30:00")
    args = ap.parse_args()
    stop_trials = parse_dt(args.stop_trials)
    hard_stop = parse_dt(args.hard_stop)

    OUT.mkdir(parents=True, exist_ok=True)
    WIN.mkdir(parents=True, exist_ok=True)
    log(
        f"stage1q_opt start; stop_trials={stop_trials} hard_stop={hard_stop} "
        f"ep_len={EP_LEN_S}s target={TARGET_HOLD_S}s quick_eps={QUICK_EPS}"
    )

    p_best_json = ROOT / "logs/stage1p/best.json"
    p_best = (
        json.loads(p_best_json.read_text(encoding="utf-8"))
        if p_best_json.exists()
        else None
    )
    if p_best and p_best.get("ckpt") and Path(p_best["ckpt"]).exists():
        p_best_ckpt = Path(p_best["ckpt"])
        p_best_label = f"pbest_t{p_best.get('trial')}"
    else:
        p_best_ckpt = O3_CKPT
        p_best_label = "o3_2157"
    log(f"q parent pbest={p_best_ckpt}")

    # One-off diagnostic (记录 17:06): per-frame audit log of the current
    # best, to separate passive collapse from active give-up in the last 4 s.
    diag_dir = EVAL_ROOT / "s1q_diag_pbest_frames"
    if not (OUT / "diag_done").exists() and p_best_ckpt.exists():
        if diag_dir.exists():
            shutil.rmtree(diag_dir)
        diag_cmd = [
            PY, "-u", "scripts/evaluate_sit_stand.py",
            "--checkpoint", str(p_best_ckpt), "--stage", "sit",
            "--episodes", "6", "--seed", "42", "--render", "false",
            "--episode-length-s", str(EP_LEN_S),
            "--long-target-s", str(TARGET_HOLD_S),
            "--out-dir", str(diag_dir),
        ]
        log(f"diag start: frame-log 6-ep eval of {p_best_label} -> {diag_dir.name}")
        rc_diag = run_cmd(diag_cmd, OUT / "diag_eval.log", 2400.0)
        log(f"diag rc={rc_diag}")
        if rc_diag == 0 and (diag_dir / "eval_results.json").exists():
            (OUT / "diag_done").write_text(
                now().isoformat(timespec="seconds"), encoding="utf-8"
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

    for bname, bck in (("bench_pbest", p_best_ckpt), ("bench_o3", O3_CKPT)):
        if bname == "bench_o3" and p_best_ckpt == O3_CKPT:
            continue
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
            elif pkey == "f1":
                parent_ckpt, parent_label = F1_CKPT, "f1_1113"
            elif pkey == "f2":
                parent_ckpt, parent_label = F2_CKPT, "f2_1113"
            elif pkey == "hbest":
                parent_ckpt, parent_label = HBEST_CKPT, "hbest_1760"
            elif pkey == "j2":
                parent_ckpt, parent_label = J2_CKPT, "j2_1909"
            elif pkey == "m2":
                parent_ckpt, parent_label = M2_CKPT, "m2_2058"
            elif pkey == "m3":
                parent_ckpt, parent_label = M3_CKPT, "m3_2008"
            elif pkey == "o3":
                parent_ckpt, parent_label = O3_CKPT, "o3_2157"
            elif pkey == "pbest":
                parent_ckpt, parent_label = p_best_ckpt, p_best_label
            else:
                parent_ckpt = best_ckpt if (best_ckpt and best_ckpt.exists()) else O3_CKPT
                parent_label = (
                    f"best(trial {best.get('trial')}:{best.get('name')})" if best else "hbest_1760"
                )
            iters = int(rec_def["iters"])
            steps = int(rec_def.get("steps", 48))
            over = dict(BASE_ARGS)
            over.update({k: str(v) for k, v in rec_def["over"].items()})
            run_name = f"s1q_t{trial_id:02d}_{rec_def['name'][:24]}"
            cmd = [
                PY, "-u", "scripts/train_sit_stand.py", "Q1-SitStand-Stool-v0",
                "--env.stage=sit", "--env.scene.num_envs=64",
                f"--env.episode-length-s={EP_LEN_S}",
                f"--agent.max-iterations={iters}",
                f"--agent.save-interval={max(10, iters // 5)}",
                f"--agent.num-steps-per-env={steps}", "--agent.seed=42",
                "--agent.resume=True", "--agent.load-run=.*stage1q_start",
                "--agent.load-checkpoint=model_base.pt",
                "--agent.logger=tensorboard", f"--agent.run-name={run_name}",
            ]
            for k, v in over.items():
                flag = f"--{k}="
                cmd = [c for c in cmd if not c.startswith(flag)]
                cmd.append(f"{flag}{v}")
            if rec_def.get("scratch"):
                cmd = [c for c in cmd if not c.startswith("--agent.resume")
                       and not c.startswith("--agent.load-run")
                       and not c.startswith("--agent.load-checkpoint")
                       and not c.startswith("--std-override")]
                cmd.append("--agent.resume=False")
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
                    cands = [p for p in all_checkpoints(ckpt) if p != ckpt]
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
        "# 阶段一Q 长时间坐稳优化结果（P1 稠密下限带上移 0.22/0.24 + 长回合对齐）",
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
    (OUT / "stage1q_opt_report.md").write_text(report, encoding="utf-8")
    WIN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT / "stage1q_opt_report.md", WIN / "stage1q_opt_report.md")
    shutil.copy2(OUT / "trials.jsonl", WIN / "trials.jsonl")
    if best_ckpt is not None and best_ckpt.exists():
        shutil.copy2(OUT / "best_model.pt", WIN / "best_model.pt")
    (OUT / "DONE").write_text(now().isoformat(timespec="seconds"), encoding="utf-8")
    log("stage1q_opt finished")


if __name__ == "__main__":
    main()
