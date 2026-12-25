#!/bin/bash
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
/root/miniconda3/envs/q1-train/bin/python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=rise_a --env.scene.num-envs=64 --env.sim.nconmax=60 --env.sim.njmax=120 \
  --env.episode-length-s=30.0 --agent.max-iterations=10 --agent.save-interval=5 \
  --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
  --agent.resume=True --agent.load-run=".*s1a_rise12" --agent.load-checkpoint=model_1245_go.pt \
  --agent.run-name=s1a_DP_smoke \
  --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
  --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
  --agent.algorithm.learning_rate=0.00005 --agent.algorithm.schedule=fixed \
  --lr_force=0.00005 \
  --env.soft_limit_terminate=True \
  --env.stand-final-bias-enabled=False \
  --env.wait-go-enabled=True \
  --std_floor_enabled=True --actor_freeze_iters=0 \
  --dual_prefix=True --dual_go_min_s=0.6 --dual_go_max_s=1.2 --dual_post_go_s=0.4 \
  > logs/stage1a/train_DP_smoke.log 2>&1
echo EXIT=$? >> logs/stage1a/train_DP_smoke.log
