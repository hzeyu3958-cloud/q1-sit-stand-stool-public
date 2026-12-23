#!/bin/bash
# rise12: freeze success obs feature (behavior-switch fix confirmed by isolation
# test: strict_pass 0 -> 47/64, sweep deaths 49 -> 2 on model_1196 zero-shot).
# Continue from rise11 model_1196 with the frozen-obs code so train == eval.
# Same fix package as rise11 (no bias, drift penalty, -250 term penalty, cap 0.012).
# 50 iters, save every 5.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
/root/miniconda3/envs/q1-train/bin/python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=rise_a --env.scene.num-envs=3072 --env.sim.nconmax=60 --env.sim.njmax=120 \
  --env.episode-length-s=15.0 --agent.max-iterations=50 --agent.save-interval=5 \
  --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
  --agent.resume=True --agent.load-run=.*s1a_rise11 --agent.load-checkpoint=model_1196.pt \
  --agent.run-name=s1a_rise12 \
  --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
  --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
  --agent.algorithm.learning_rate=0.0003 \
  --env.soft_limit_terminate=True \
  --env.stand-final-bias-enabled=False \
  --std_floor_enabled=True --actor_freeze_iters=0 \
  > logs/stage1a/train_rise12.log 2>&1
echo "EXIT=$?" >> logs/stage1a/train_rise12.log
tail -2 logs/stage1a/train_rise12.log
