#!/bin/bash
# rise11: 实验结论 2026-12-23 00:23 — full fix package, hot-start 1147.
#  1. stand_drift penalty (deadzone 3cm, -50/m, cap -5, STAND_FINAL only) w=1.0
#  2. termination_penalty -250 on any non-timeout termination (kills
#     die-and-re-earn-208)
#  3. NO ref bias at all (--env.stand-final-bias-enabled=False), hot-start 1147
#  4. target cap back to 0.012 (default, no override)
# joint_soft_margin stays -5.0 (already >= spec).
# 50 iters, save every 5 for iter15 early-stop / iter30 gate.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
/root/miniconda3/envs/q1-train/bin/python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=rise_a --env.scene.num-envs=3072 --env.sim.nconmax=60 --env.sim.njmax=120 \
  --env.episode-length-s=15.0 --agent.max-iterations=50 --agent.save-interval=5 \
  --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
  --agent.resume=True --agent.load-run=.*s1a_rise6 --agent.load-checkpoint=model_1147.pt \
  --agent.run-name=s1a_rise11 \
  --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
  --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
  --agent.algorithm.learning_rate=0.0003 \
  --env.soft_limit_terminate=True \
  --env.stand-final-bias-enabled=False \
  --std_floor_enabled=True --actor_freeze_iters=0 \
  > logs/stage1a/train_rise11.log 2>&1
echo "EXIT=$?" >> logs/stage1a/train_rise11.log
tail -2 logs/stage1a/train_rise11.log
