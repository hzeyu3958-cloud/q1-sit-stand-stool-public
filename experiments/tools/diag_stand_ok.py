"""Diagnose which stand_ok condition blocks success (record BEFORE reset)."""
import sys, os
from dataclasses import asdict
import numpy as np
import torch

REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)
import sit_stand
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from sit_stand.mdp.state import compute_metrics, get_state, robot_weight, PHASE_STAND_FINAL

ckpt = sys.argv[1] if len(sys.argv) > 1 else "logs/rsl_rl/q1_sit_stand_stool/2026-12-22_13-48-56_s1a_rise3/model_550.pt"
cfg = make_sit_stand_env_cfg("rise_a", play=False)
cfg.scene.num_envs = 64
cfg.sim.nconmax = 60
cfg.sim.njmax = 120
cfg.episode_length_s = 10.0
cfg.auto_reset = False
cfg.seed = 42
cfg.arm_action_scale = 0.10
cfg.pitch_ema_tau_s = 4.0
cfg.soft_limit_terminate = True
sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
device = "cuda:0"
env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
env_wrapped = RslRlVecEnvWrapper(env)
tmp = "/root/q1-training/q1-sit-stand-stool/logs/stage1a/_diag_stand_tmp"
os.makedirs(tmp, exist_ok=True)
runner = MjlabOnPolicyRunner(env_wrapped, asdict(load_rl_cfg("Q1-SitStand-Stool-v0")), tmp, device)
runner.load(ckpt)
policy = runner.alg.get_policy(); policy.eval()
st = get_state(env)
n = cfg.scene.num_envs
dt = float(env.step_dt)
steps = int(round(10.0 / dt))
trace = []
finished = torch.zeros(n, dtype=torch.bool, device=device)
obs, _ = env_wrapped.reset()
for step in range(steps):
    with torch.no_grad(): actions = policy(obs)
    obs, rew, dones, extras = env_wrapped.step(actions)
    dones = dones.bool()
    fresh = ~finished
    m = compute_metrics(env)
    bw = robot_weight(env)
    foot = torch.stack([m["left_foot_force"], m["right_foot_force"]], dim=-1) / bw.clamp(min=1.0).unsqueeze(-1)
    bad = m["forbidden_torso_contact"] | m["forbidden_leg_contact"]
    trace.append(dict(
        phase=torch.where(fresh, st.phase, torch.full_like(st.phase, -1)).cpu(),
        pz=torch.where(fresh, m["pelvis_z"], torch.full_like(m["pelvis_z"], -1)).cpu(),
        tilt=torch.where(fresh, m["torso_tilt"], torch.full_like(m["torso_tilt"], 99)).cpu(),
        foot=torch.where(fresh.unsqueeze(-1), foot, torch.full_like(foot, -1)).cpu(),
        seat=torch.where(fresh, m["seat_contact"], torch.zeros_like(m["seat_contact"])).cpu(),
        feet=torch.where(fresh, m["both_feet"], torch.zeros_like(m["both_feet"])).cpu(),
        bad=torch.where(fresh, bad, torch.ones_like(bad)).cpu(),
        stand_ok=torch.where(fresh, m["stand_ok"], torch.zeros_like(m["stand_ok"])).cpu(),
        stand_frames=torch.where(fresh, st.stand_frames, torch.zeros_like(st.stand_frames)).cpu(),
        max_stand=torch.where(fresh, st.max_stand_frames, torch.zeros_like(st.max_stand_frames)).cpu(),
        success=torch.where(fresh, st.success, torch.zeros_like(st.success)).cpu(),
        just=torch.where(fresh, st.just_succeeded, torch.zeros_like(st.just_succeeded)).cpu(),
    ))
    finished = finished | dones
    if bool(dones.any()):
        env.reset(env_ids=torch.nonzero(dones, as_tuple=False).squeeze(-1))

def k(name):
    return torch.stack([t[name] for t in trace])

def max_run(x):
    run = torch.zeros(x.shape[1], dtype=torch.long)
    best = torch.zeros_like(run)
    for row in x:
        run = (run + 1) * row.long()
        best = torch.maximum(best, run)
    return best

phase = k("phase")
final = phase == PHASE_STAND_FINAL
print("checkpoint", ckpt)
print("frames in STAND_FINAL (per-env mean):", float(final.float().mean()))
conds = {
    "seat": ~k("seat"),
    "feet": k("feet"),
    "bad": ~k("bad"),
    "tilt": k("tilt") < 0.20,
    "pz": k("pz") >= 0.40,
    "load30": k("foot").amin(-1) >= 0.30,
}
def n_pass(skip=None):
    ok = final.clone()
    for name, c in conds.items():
        if name != skip:
            ok &= c
    return int((max_run(ok) >= 40).sum().item())
for name, c in conds.items():
    rate = float(c[final].float().mean()) if bool(final.any()) else 0.0
    print(f"{name:8s} satisfied rate among STAND_FINAL frames = {rate:.3f}, pass>=40 if dropped = {n_pass(name)}")
print("all conditions pass>=40:", n_pass())


def n_pass_relaxed(tilt_t, load_t):
    ok = (
        final
        & (~k("seat"))
        & k("feet")
        & (~k("bad"))
        & (k("tilt") < tilt_t)
        & (k("pz") >= 0.40)
        & (k("foot").amin(-1) >= load_t)
    )
    return int((max_run(ok) >= 40).sum().item())


for tt, ll in ((0.25, 0.30), (0.20, 0.20), (0.25, 0.20), (0.30, 0.20)):
    print(f"relaxed tilt<{tt}, load>={ll}: pass>=40 =", n_pass_relaxed(tt, ll))
print("stand_ok pass>=40:", int((max_run(k("stand_ok")) >= 40).sum().item()))
mx = k("max_stand").max(0).values
print("max_stand_frames distribution:", np.percentile(mx.numpy(), [0, 25, 50, 75, 90, 100]).round(1))
print("success latch count:", int(k("success").any(0).sum().item()), "just_succeeded events:", int(k("just").sum().item()))
foot_sum = k("foot").sum(-1)
print("foot force sum / BW in STAND_FINAL: mean", float(foot_sum[final].mean()) if bool(final.any()) else 0.0,
      "p5", float(foot_sum[final].quantile(0.05)) if bool(final.any()) else 0.0,
      "p95", float(foot_sum[final].quantile(0.95)) if bool(final.any()) else 0.0)
env.close()
