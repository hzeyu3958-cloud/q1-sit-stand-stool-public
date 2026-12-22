"""Fast parallel evaluation of a Stage A (rise_a) checkpoint.

Runs N envs x 10 s episodes in one rollout, records per-env success and stand
metrics. This is an iteration gate only; formal acceptance still uses the full
rise15 20-turn x 2-seed protocol.
"""
import sys, os, json, math
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)

import tyro
import sit_stand
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import compute_metrics, get_state

TASK = "Q1-SitStand-Stool-v0"


def main(
    checkpoint: str,
    out: str = "logs/stage1a/eval_fast.json",
    episodes: int = 64,
    seed: int = 42,
    episode_length_s: float = 10.0,
):
    cfg = make_sit_stand_env_cfg("rise_a", play=False)
    cfg.scene.num_envs = int(episodes)
    cfg.sim.nconmax = 60
    cfg.sim.njmax = 120
    cfg.episode_length_s = float(episode_length_s)
    cfg.auto_reset = False
    cfg.seed = int(seed)
    cfg.arm_action_scale = 0.10
    cfg.pitch_ema_tau_s = 4.0
    cfg.soft_limit_terminate = False
    sync_reward_weights(cfg)
    sync_randomization(cfg)
    sync_action_scale(cfg)
    sync_obs_extras(cfg)

    device = "cuda:0"
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env_wrapped = RslRlVecEnvWrapper(env)
    tmp = Path(out).parent / "_eval_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg(TASK)), str(tmp), device)
    runner.load(checkpoint)
    policy = runner.alg.get_policy()
    policy.eval()

    st = get_state(env)
    n = int(episodes)
    ever_success = torch.zeros(n, dtype=torch.bool, device=device)
    first_success = torch.full((n,), -1.0, device=device)
    final_stand = torch.zeros(n, dtype=torch.bool, device=device)
    max_pz = torch.zeros(n, device=device)
    max_support = torch.zeros(n, device=device)
    min_tilt = torch.full((n,), float("inf"), device=device)
    dt = float(env.step_dt)
    steps = int(round(float(episode_length_s) / dt))
    obs, _ = env_wrapped.reset()
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    for step in range(steps):
        with torch.no_grad():
            actions = policy(obs)
        obs, rewards, dones, extras = env_wrapped.step(actions)
        dones = dones.bool()
        fresh_done = dones & ~finished
        finished = finished | dones
        if bool(dones.any()):
            env.reset(env_ids=torch.nonzero(dones, as_tuple=False).squeeze(-1))
        m = compute_metrics(env)
        just = st.success & ~ever_success & ~finished
        first_success = torch.where(just, torch.full_like(first_success, (step + 1) * dt), first_success)
        ever_success = ever_success | (st.success & ~finished)
        max_pz = torch.maximum(max_pz, torch.where(finished, torch.zeros_like(m["pelvis_z"]), m["pelvis_z"]))
        max_support = torch.maximum(max_support, torch.where(finished, torch.zeros_like(m["support_frac"]), m["support_frac"]))
        min_tilt = torch.minimum(min_tilt, torch.where(finished, torch.full_like(m["torso_tilt"], float("inf")), m["torso_tilt"]))
    final_stand = m["stand_ok"].clone() & ~finished
    final_pz = m["pelvis_z"].detach().cpu().numpy()
    final_tilt = m["torso_tilt"].detach().cpu().numpy()
    success_cpu = ever_success.detach().cpu().numpy()
    first_cpu = first_success.detach().cpu().numpy()
    result = {
        "checkpoint": checkpoint,
        "stage": "rise_a",
        "episodes": n,
        "seed": seed,
        "success_count": int(success_cpu.sum()),
        "success_rate": float(success_cpu.mean()),
        "final_stand_count": int(final_stand.sum().item()),
        "first_success_time": [round(float(v), 2) for v in first_cpu[success_cpu]],
        "final_pelvis_z": [round(float(v), 4) for v in final_pz],
        "final_tilt": [round(float(v), 4) for v in final_tilt],
        "max_pelvis_z": [round(float(v), 4) for v in max_pz.detach().cpu().numpy()],
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, indent=2))
    print("first success times", result["first_success_time"][:20])
    print("final pz sample", result["final_pelvis_z"][:10], "final tilt sample", result["final_tilt"][:10])
    env.close()


if __name__ == "__main__":
    tyro.cli(main)
