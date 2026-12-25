#!/bin/bash
# DP1: rise-only training with m399 live prefix (实验结论 2026-12-25).
# m399 drives every env before go; go = continuous filtered sit_ok reaches
# U(2,18) s; trained policy (warm start m1245_go) acts after go for 10 s;
# pre-go transitions masked out of PPO; LR fixed 5e-5; critic-only 10 iters.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
/root/miniconda3/envs/q1-train/bin/python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=rise_a --env.scene.num-envs=3072 --env.sim.nconmax=60 --env.sim.njmax=120 \
  --env.episode-length-s=30.0 --agent.max-iterations=100 --agent.save-interval=10 \
  --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
  --agent.resume=True --agent.load-run=".*s1a_rise12" --agent.load-checkpoint=model_1245_go.pt \
  --agent.run-name=s1a_DP1 \
  --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
  --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
  --agent.algorithm.learning_rate=0.00005 --agent.algorithm.schedule=fixed \
  --lr_force=0.00005 \
  --env.soft_limit_terminate=True \
  --env.stand-final-bias-enabled=False \
  --env.wait-go-enabled=True \
  --std_floor_enabled=True --actor_freeze_iters=10 \
  --dual_prefix=True --dual_go_min_s=2.0 --dual_go_max_s=18.0 --dual_post_go_s=10.0 \
  > logs/stage1a/train_DP1.log 2>&1
echo "EXIT=$?" >> logs/stage1a/train_DP1.log
