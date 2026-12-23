"""Q6 probe: print STAND_FINAL ref knee values with/without canonical bias.

记录 (2026-12-22 23:47): verify the two evals really used ref knee -0.09
(with bias) and +0.26 (without), given the env.yaml fallback trap. Also shows
the 0.25 s blend ramp behaviour.
"""
import sys, os
REPO = "/root/q1-training/q1-sit-stand-stool"
sys.path.insert(0, "/root/q1-training/qyro_rl_mjlab/src")
sys.path.insert(0, REPO)
os.chdir(REPO)
import tyro
import torch
from sit_stand.config import make_sit_stand_env_cfg, sync_action_scale, sync_obs_extras, sync_randomization, sync_reward_weights
from mjlab.envs import ManagerBasedRlEnv
from sit_stand.mdp.state import get_state, PHASE_STAND_FINAL


def main(no_bias: bool = False):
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
  if no_bias:
    cfg.stand_final_ref_bias = {}
  sync_reward_weights(cfg); sync_randomization(cfg); sync_action_scale(cfg); sync_obs_extras(cfg)
  cfg.events["reset_sit_stand"].params["stand_snapshot_frac"] = 1.0
  cfg.auto_reset = True
  my_id = id(cfg)
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  st = get_state(env)
  robot = env.scene["robot"]
  names = list(robot.joint_names)
  knee_ids = [i for i, nm in enumerate(names) if "knee" in nm]
  ankle_ids = [i for i, nm in enumerate(names) if "ankle_pitch" in nm]
  print("no_bias_flag:", no_bias)
  print("cfg_obj_is_env_cfg:", id(env.cfg) == my_id)
  print("env.cfg.stand_final_ref_bias:", getattr(env.cfg, "stand_final_ref_bias", "MISSING"))
  from sit_stand.mdp.state import _stand_bias_vec
  bv = _stand_bias_vec(env, len(names), env.device)
  print("bias_vec knee L/R:", float(bv[knee_ids[0]]), float(bv[knee_ids[1]]))
  zero = None
  try:
    adim = env.single_action_space.shape[0]
  except Exception:
    adim = 22
  zero = torch.zeros(env.num_envs, adim, device=env.device)
  env.reset()
  print("bias_config:", dict(cfg.stand_final_ref_bias) if getattr(cfg, "stand_final_ref_bias", None) else "{}")
  print("phases after reset:", st.phase.tolist())
  dt = float(env.step_dt)
  for step in range(21):
    if step in (0, 4, 8, 13, 20):
      ref = st.ref_joint_pos
      lo = robot.data.soft_joint_pos_limits[:, knee_ids, 0]
      kr = ref[:, knee_ids]
      ar = ref[:, ankle_ids]
      print(f"t={step*dt:.2f}s knee_ref L={kr[0,0]:.4f} R={kr[0,1]:.4f} (soft_lo={lo[0,0]:.4f}) | ankle_ref L={ar[0,0]:.4f} R={ar[0,1]:.4f} | knee_ref mean={kr.mean():.4f}")
    env.step(zero)
  env.close()


if __name__ == "__main__":
  tyro.cli(main)
