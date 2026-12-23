#!/bin/bash
# rise7: 实验结论 2026-12-22 — Stage A episodes extended to 15 s,
# ref_tracking restored to full weight in STAND_FINAL, stand_hold gains the
# Gaussian position-hold term exp(-(dx^2+dy^2)/0.05^2). 50 iters from model_1147.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
/root/miniconda3/envs/q1-train/bin/python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=rise_a --env.scene.num-envs=3072 --env.sim.nconmax=60 --env.sim.njmax=120 \
  --env.episode-length-s=15.0 --agent.max-iterations=50 --agent.save-interval=10 \
  --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
  --agent.resume=True --agent.load-run=.*s1a_rise6 --agent.load-checkpoint=model_1147.pt \
  --agent.run-name=s1a_rise7 \
  --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
  --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
  --agent.algorithm.learning_rate=0.0003 \
  --env.soft_limit_terminate=True \
  --std_floor_enabled=True --actor_freeze_iters=0 \
  > logs/stage1a/train_rise7.log 2>&1
echo "EXIT=$?" >> logs/stage1a/train_rise7.log
tail -2 logs/stage1a/train_rise7.log
