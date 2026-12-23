"""Q7 pre-run assertions (实验结论 2026-12-23 00:23, item 1).

Hard asserts before rise11 training starts:
  A1. after sync_reward_weights: all-joint bias == 0 (bias_enabled=False)
  A2. all-joint STAND_FINAL ref inside soft limits (with margin report)
  A3. functional: anchor offset 0.12 m -> stand_drift == -4.5 (not capped,
      not zero); deadzone 0.02 m -> ~0
  A4. joint_soft_margin single joint at soft limit: raw 1.0 -> weighted -5.0
      (already >= 记录的 -1.5..-2.0/step spec; report, no runtime needed)
  A5. termination_penalty_flag fires 1.0 on a real failure-termination step
      (weight -250.0 registered)
"""
import sys, os
REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)
import torch
import sit_stand
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from sit_stand.mdp.state import get_state, PHASE_STAND_FINAL, _stand_bias_vec
from sit_stand.mdp import rewards as smdp

device = "cuda:0"
cfg = make_sit_stand_env_cfg("rise_a", play=False)
cfg.scene.num_envs = 8
cfg.sim.nconmax = 100
cfg.sim.njmax = 200
cfg.auto_reset = False
cfg.seed = 42
cfg.arm_action_scale = 0.10
cfg.pitch_ema_tau_s = 4.0
cfg.soft_limit_terminate = True
cfg.stand_final_bias_enabled = False  # <-- must survive sync_reward_weights now
sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
cfg.events["reset_sit_stand"].params["stand_snapshot_frac"] = 1.0

ok = True

# A1: bias zero after syncs
bias_map = getattr(cfg, "stand_final_ref_bias", None)
a1 = (not bias_map)
print("A1 bias_map after syncs:", bias_map, "-> PASS" if a1 else "-> FAIL")
ok &= a1

env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
st = get_state(env)
robot = env.scene["robot"]
names = list(robot.joint_names)
bv = _stand_bias_vec(env, len(names), env.device)
a1b = bool((bv == 0).all())
print(f"A1b bias_vec max abs = {float(bv.abs().max()):.6f} -> PASS" if a1b else "A1b FAIL")
ok &= a1b
print("registered stand_drift weight:", env.cfg.rewards["stand_drift"].weight,
      "| termination_penalty weight:", env.cfg.rewards["termination_penalty"].weight)

adim = env.single_action_space.shape[0]
zero = torch.zeros(env.num_envs, adim, device=device)
env.reset()

# step once, read ref within limits (A2)
obs, rew, terminated, truncated, extras = env.step(zero)
env.step(zero)
ref = st.ref_joint_pos
lo = robot.data.soft_joint_pos_limits[..., 0]
hi = robot.data.soft_joint_pos_limits[..., 1]
viol_lo = (ref < lo).sum().item()
viol_hi = (ref > hi).sum().item()
a2 = (viol_lo == 0 and viol_hi == 0)
print(f"A2 ref outside soft limits: lo {viol_lo}, hi {viol_hi} -> PASS" if a2 else f"A2 FAIL (lo {viol_lo}, hi {viol_hi})")
ok &= a2
knee = [i for i, n in enumerate(names) if "knee" in n]
print(f"    knee ref = {float(ref[0, knee[0]]):.4f} (soft_lo {float(lo[0, knee[0]]):.4f}, margin {float(ref[0, knee[0]]) - float(lo[0, knee[0]]):.4f})")

# A3: stand_drift functional
in_final = (st.phase == PHASE_STAND_FINAL)
print("A3 phases in STAND_FINAL:", int(in_final.sum()), "/", env.num_envs)
pelvis_xy = robot.data.root_link_pos_w[:, :2].clone()
st.stand_anchor_xy[0] = pelvis_xy[0] + torch.tensor([0.12, 0.0], device=device)
st.stand_anchor_xy[1] = pelvis_xy[1] + torch.tensor([0.02, 0.0], device=device)
vals = smdp.stand_drift_penalty(env)
v0, v1, v2 = float(vals[0]), float(vals[1]), float(vals[2])
a3 = in_final[0] and abs(v0 - (-4.5)) < 0.05 and abs(v1) < 0.05
print(f"A3 drift d=0.12 -> {v0:.4f} (expect -4.5) | d=0.02 deadzone -> {v1:.4f} (expect ~0) | untouched -> {v2:.4f} -> PASS" if a3 else f"A3 FAIL: {v0:.4f} / {v1:.4f} / {v2:.4f}")
ok &= a3

# A4: analytic (weight x max_penalty already exceeds 记录 spec)
w_jsm = float(env.cfg.rewards["joint_soft_margin"].weight)
mp = float(env.cfg.rewards["joint_soft_margin"].params["max_penalty"])
a4 = w_jsm <= -1.5
print(f"A4 joint_soft_margin weight {w_jsm} x single-joint-at-limit raw 1.0 -> {w_jsm:.1f}/step (spec >=1.5) -> PASS" if a4 else f"A4 FAIL weight {w_jsm}")
ok &= a4

# A5: real termination fires the flag
fired = None
for step in range(150):
    obs, rew, terminated, truncated, extras = env.step(zero)
    if bool(terminated.any() or truncated.any()):
        val = smdp.termination_penalty_flag(env)
        n_fail = int((val > 0).sum())
        fired = (n_fail > 0)
        print(f"A5 step {step}: terminated {int(terminated.sum())}, flag fired on {n_fail} envs, weight {env.cfg.rewards['termination_penalty'].weight} -> PASS" if fired else "A5 FAIL: no flag despite termination")
        break
if fired is None:
    print("A5 INCONCLUSIVE: no termination within 150 steps")
    ok = False
else:
    ok &= fired

env.close()
print("\n==== ALL ASSERTIONS", "PASS ====" if ok else "FAILED ====")
sys.exit(0 if ok else 1)
