#!/usr/bin/env python
"""Lambda-scan diagnostic (记录 2026-12-21 suggestion).

No training. Evaluate the current best checkpoint (model_2160) with the
seated sagittal reference blended between the old IK reference (lambda=0)
and the empirically measured symmetric seated pose (lambda=1), and measure
the signed torso pitch decline rate over 10-16 s in the hold phase.

If the pitch decline rate shrinks as lambda -> 1, the reference is really
driving the drift (from-scratch with correct reference is worth it).
If it does not change, the drift has another source (feet slip etc.).
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/q1-training/q1-sit-stand-stool")
PY = "/root/miniconda3/envs/q1-train/bin/python"
CK = ROOT / "logs/rsl_rl/q1_sit_stand_stool/2026-12-20_16-41-22_s1p_t04_P2_o3_slipyaw_strong_150/model_2160.pt"
SRC_YAML = CK.parent / "params" / "env.yaml"
OUT = ROOT / "logs/stage1q/lambda_scan"
EVAL_ROOT = ROOT / "eval_outputs"

OLD = {"seated_hip_pitch": -1.1432, "seated_knee": 1.3439, "seated_ankle_pitch": -0.2007}
NEW = {"seated_hip_pitch": -1.3290, "seated_knee": 1.2791, "seated_ankle_pitch": -0.2400}
LAMBDAS = [0.0, 0.5, 1.0]
EPISODES = 6
SEED = 42


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with (OUT / "progress.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def make_yaml(lam: float) -> Path:
    if lam == 0.0:
        return SRC_YAML
    text = SRC_YAML.read_text(encoding="utf-8")
    for k in OLD:
        old_v = OLD[k]
        new_v = round(old_v + lam * (NEW[k] - old_v), 5)
        # replace only the reference block lines (exact key match, 2-space indent)
        src = f"  {k}: {old_v}"
        dst = f"  {k}: {new_v}"
        if src not in text:
            raise RuntimeError(f"pattern not found in yaml: {src!r}")
        text = text.replace(src, dst, 1)
    path = OUT / f"env_lam{int(round(lam * 100)):03d}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def nearest(rows, t):
    return min(rows, key=lambda r: abs(r["t"] - t))


def analyze(out_dir: Path) -> dict:
    res = json.loads((out_dir / "eval_results.json").read_text(encoding="utf-8"))
    eps = {int(e["episode"]): e for e in res.get("episodes_detail", [])}
    ep_stats = []
    for fp in sorted((out_dir / "frame_logs").glob("ep*.jsonl")):
        ep = int(fp.stem[2:])
        e = eps.get(ep, {})
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) < 2:
            continue
        t_end = rows[-1]["t"]
        t16 = min(16.0, t_end)
        if t16 < 11.0:
            ep_stats.append({"ep": ep, "success": e.get("success"), "long": e.get("long_sit_max_duration"),
                             "t_end": t_end, "slope": None, "p10": None, "p16": None})
            continue
        p10 = nearest(rows, 10.0)["torso_pitch_signed_rad"]
        p16 = nearest(rows, t16)["torso_pitch_signed_rad"]
        slope = (p16 - p10) / max(t16 - 10.0, 1e-6)
        ep_stats.append({"ep": ep, "success": e.get("success"), "long": e.get("long_sit_max_duration"),
                         "t_end": t_end, "p10": round(p10, 4), "p16": round(p16, 4),
                         "slope": round(slope, 5), "reason": e.get("failure_reason")})
    slopes = [s["slope"] for s in ep_stats if s.get("slope") is not None]
    return {
        "pass": res.get("success_count"),
        "hold_pass": res.get("hold_pass_count"),
        "eps": res.get("episodes"),
        "median_long_max": res.get("median_long_sit_max_duration"),
        "max_long_max": res.get("max_long_sit_max_duration"),
        "failure_reasons": res.get("failure_reason_counts"),
        "mean_slope_10_16": round(sum(slopes) / len(slopes), 5) if slopes else None,
        "median_slope_10_16": round(sorted(slopes)[len(slopes) // 2], 5) if slopes else None,
        "per_episode": ep_stats,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"lambda scan start ckpt={CK.name} episodes={EPISODES} seed={SEED}")
    summary = {}
    for lam in LAMBDAS:
        tag = f"lam{int(round(lam * 100)):03d}"
        out_dir = EVAL_ROOT / f"s1q_lambda_{tag}"
        if (out_dir / "eval_results.json").exists():
            log(f"{tag}: already evaluated, skip")
        else:
            yml = make_yaml(lam)
            cmd = [
                PY, "-u", "scripts/evaluate_sit_stand.py",
                "--checkpoint", str(CK), "--stage", "sit",
                "--episodes", str(EPISODES), "--seed", str(SEED),
                "--render", "false",
                "--episode-length-s", "20.0", "--long-target-s", "15.0",
                "--train-env-yaml", str(yml),
                "--out-dir", str(out_dir),
            ]
            log(f"{tag}: eval start yaml={yml.name}")
            t0 = time.time()
            with (OUT / f"eval_{tag}.log").open("w", encoding="utf-8") as fh:
                rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
            log(f"{tag}: eval rc={rc} elapsed={time.time()-t0:.0f}s")
            if rc != 0 or not (out_dir / "eval_results.json").exists():
                log(f"{tag}: FAILED, see eval_{tag}.log")
                continue
        st = analyze(out_dir)
        summary[tag] = st
        log(f"{tag}: pass={st['pass']}/{st['eps']} median_long={st['median_long_max']} "
            f"mean_slope10_16={st['mean_slope_10_16']} median_slope={st['median_slope_10_16']} "
            f"reasons={st['failure_reasons']}")
        for e in st["per_episode"]:
            log(f"   {tag} ep{e['ep']:02d} success={e['success']} long={e['long']} "
                f"p10={e.get('p10')} p16={e.get('p16')} slope={e.get('slope')}")
    (OUT / "lambda_scan_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("lambda scan done")
    log("SUMMARY " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_episode'}
                                 for k, v in summary.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
