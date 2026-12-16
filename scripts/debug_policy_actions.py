import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, "/root/q1-training/q1-sit-stand-stool")

import torch
import numpy as np
import sit_stand  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from sit_stand.mdp.state import compute_metrics, get_state

ckpt_dir = Path("/root/q1-training/q1-sit-stand-stool/logs/rsl_rl/q1_sit_stand_stool/2026-12-16_12-12-46_sit_stage3")
ckpts = [ckpt_dir / f"model_{i}.pt" for i in (100, 200, 300, 399)]

cfg = load_env_cfg("Q1-SitStand-Stool-v0")
cfg.stage = "full"
from sit_stand.config import randomization_for_stage, weights_for_stage
cfg.rand = randomization_for_stage("full")
cfg.reward_weights = weights_for_stage("full")
cfg.scene.num_envs = 1
cfg.seed = 42
for g in cfg.observations.values():
    g.enable_corruption = False

env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
envw = RslRlVecEnvWrapper(env)
agent_cfg = load_rl_cfg("Q1-SitStand-Stool-v0")
robot = env.scene["robot"]
jnames = robot.joint_names

for ck in ckpts:
    runner = MjlabOnPolicyRunner(envw, asdict(agent_cfg), str(ckpt_dir / "_dbg_tmp"), "cuda:0")
    runner.load(str(ck))
    pol = runner.alg.get_policy()
    pol.eval()
    obs, _ = envw.reset()
    with torch.no_grad():
        a = pol(obs)
    a0 = a[0].detach().cpu().numpy()
    q0 = robot.data.joint_pos[0].detach().cpu().numpy()
    lo = robot.data.soft_joint_pos_limits[0, :, 0].detach().cpu().numpy()
    hi = robot.data.soft_joint_pos_limits[0, :, 1].detach().cpu().numpy()
    # simulate target = default + 0.25 * action
    tgt = robot.data.default_joint_pos[0].detach().cpu().numpy() + 0.25 * a0
    viol = [(jnames[i], float(a0[i]), float(tgt[i]), float(lo[i]), float(hi[i])) for i in range(22) if tgt[i] < lo[i] or tgt[i] > hi[i]]
    print(f"\n=== {ck.name} ===")
    print("action min/max/mean_abs:", float(a0.min()), float(a0.max()), float(np.abs(a0).mean()))
    print("first 6 actions:", np.round(a0[:6], 3))
    print("target violations vs soft limits:", len(viol))
    for v in viol[:8]:
        print("   ", v[0], "a=%.3f tgt=%.3f lim=[%.3f,%.3f]" % (v[1], v[2], v[3], v[4]))

    # step rollout
    for step in range(15):
        with torch.no_grad():
            act = pol(obs)
        obs, rew, dones, extras = envw.step(act)
        m = compute_metrics(env)
        q = robot.data.joint_pos[0].cpu().numpy()
        lo_n = robot.data.soft_joint_pos_limits[0, :, 0].cpu().numpy()
        hi_n = robot.data.soft_joint_pos_limits[0, :, 1].cpu().numpy()
        over = np.where((q < lo_n) | (q > hi_n))[0]
        if step < 5 or len(over) or bool(dones[0].item()):
            print(f"  step{step:02d} done={bool(dones[0].item())} term={bool(env.reset_terminated[0].item())} over={[jnames[i] for i in over]} q={np.round(q[over],3)}")
        if bool(dones[0].item()):
            break
    print("final pelvis_z=%.3f tilt=%.3f phase=%d" % (float(m["pelvis_z"][0]), float(m["torso_tilt"][0]), int(get_state(env).phase[0])))
