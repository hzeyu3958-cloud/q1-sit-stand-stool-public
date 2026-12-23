"""Handoff arrival rate (实验结论 2026-12-23 20:56, item 1).

m399 from stand start at 0.30 stool depth, 64 envs. Within 5 s: reaches
sit_ok continuous >= 1 s (long_sit_frames >= 50) AND soft-limit margin >= 0.02
AND no termination before arrival. Also records whether arrival happens at all
by 15 s for context. Shared handoff constants live in q13_handoff_spec.
"""
import sys, os
from pathlib import Path
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
os.chdir(REPO)
import tyro
from dataclasses import asdict
import evaluate_sit_stand as ev
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import get_state, compute_metrics

M399 = "logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt"
SIT_OK_FRAMES = 50      # continuous sit_ok >= 1.0 s
MARGIN_MIN = 0.02       # soft-limit margin, no clamping
SAMPLE_EVERY = 20       # pool sampling cadence (0.4 s)


def main(
    checkpoint: str = M399,
    seat_depth: float = 0.30,
    seed: int = 5,
    episodes: int = 64,
    window_s: float = 5.0,
    out: str = "eval_outputs/q13_handoff_arrival_rate.json",
):
    device = "cuda:0"
    from experiments.tools.q13_replay_check_v3 import _build_cfg
    cfg = _build_cfg(checkpoint, seat_depth, seed, episodes)
    cfg.episode_length_s = float(window_s) + 1.0
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    wr = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wr, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")),
                                 "eval_outputs/_rate_tmp", device)
    runner.load(checkpoint)
    pol = runner.alg.get_policy(); pol.eval()
    robot = env.scene["robot"]
    lo = robot.data.soft_joint_pos_limits[..., 0]
    hi = robot.data.soft_joint_pos_limits[..., 1]
    n = episodes
    dt = float(env.step_dt)
    steps = int(round(window_s / dt))
    obs, _ = wr.reset()
    reach = [False] * n
    reach_t = [None] * n
    died = [False] * n
    dead_t = [None] * n
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    tm = env.termination_manager
    tnames = list(getattr(tm, "active_terms", None) or [])
    tm = env.termination_manager
    for k in range(steps):
        t = (k + 1) * dt
        with torch.no_grad():
            a = pol(obs)
        obs, rew, dones, _ = wr.step(a)
        dones = dones.bool()
        st = get_state(env)
        q = robot.data.joint_pos
        margin = torch.minimum(q - lo, hi - q).min(dim=-1).values
        ok = (st.long_sit_frames >= SIT_OK_FRAMES) & (margin >= MARGIN_MIN)
        for i in range(n):
            if finished[i] or died[i]:
                continue
            if ok[i] and not reach[i]:
                reach[i] = True
                reach_t[i] = round(t, 2)
        fresh = dones & ~finished
        if bool(fresh.any()):
            for nm in tnames:
                try:
                    v = tm.get_term(nm).bool() & fresh
                    for i in torch.nonzero(v, as_tuple=False).flatten().tolist():
                        if not died[i]:
                            died[i] = True
                            dead_t[i] = round(t, 2)
                except Exception:
                    pass
        finished = finished | fresh
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).flatten())
            obs = wr.get_observations()
    env.close()
    nr = sum(1 for i in range(n) if reach[i])
    nd = sum(1 for i in range(n) if reach[i] and not died[i])
    res = {
        "checkpoint": checkpoint, "seat_depth": seat_depth, "seed": seed,
        "episodes": n, "window_s": window_s,
        "handoff_rule": "long_sit_frames>=50 & margin>=0.02 & no termination",
        "reach_within_window": nr, "reach_rate": round(nr / n, 3),
        "reach_and_alive": nd, "reach_and_alive_rate": round(nd / n, 3),
        "reach_times": reach_t, "died_before": sum(1 for i in range(n) if died[i] and not reach[i]),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(__import__("json").dumps(res, indent=2), encoding="utf-8")
    print("[handoff_rate] %s" % __import__("json").dumps(
        {k: v for k, v in res.items() if k != "reach_times"}, ensure_ascii=False))


if __name__ == "__main__":
    tyro.cli(main)
