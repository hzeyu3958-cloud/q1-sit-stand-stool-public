import sys, time
sys.path.insert(0, '/root/q1-training/q1-sit-stand-stool')
import torch, numpy as np, mujoco
import sit_stand
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from sit_stand.config import apply_stage_defaults
cfg = load_env_cfg('Q1-SitStand-Stool-v0')
apply_stage_defaults(cfg, 'sit')
cfg.scene.num_envs = 1
cfg.auto_reset = False
cfg.seed = 42
for g in cfg.observations.values():
    g.enable_corruption = False
env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0', render_mode=None)
obs, _ = env.reset()
a = torch.zeros((1, env.action_manager.total_action_dim), device='cuda:0')
# warmup
for _ in range(5):
    env.step(a)
t0 = time.time()
N = 30
for _ in range(N):
    env.step(a)
t1 = time.time()
print('env.step avg ms', (t1-t0)/N*1000)
m = env.sim.mj_model
d = mujoco.MjData(m)
import inspect
print('ngeom', m.ngeom)
qpos = env.sim.data.qpos[0].detach().cpu().numpy()
qvel = env.sim.data.qvel[0].detach().cpu().numpy()
t0 = time.time()
for _ in range(20):
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    mujoco.mj_forward(m, d)
t1 = time.time()
print('mj_forward avg ms', (t1-t0)/20*1000)
t0 = time.time()
for _ in range(20):
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    mujoco.mj_kinematics(m, d)
t1 = time.time()
print('mj_kinematics avg ms', (t1-t0)/20*1000)
env.close()
