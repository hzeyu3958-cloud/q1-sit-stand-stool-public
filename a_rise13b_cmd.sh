#!/bin/bash
# rise13: wait-for-go training (实验结论 2026-12-23, plan 2 main line).
# - go signal obs (+-1, last column, actor+critic); checkpoint expanded
#   zero-pad hot start (model_1245_go.pt).
# - per-env release U(1,18)s; ref clock frozen at the seated frame until go
#   (smoke test caught the ref clock playing the rise animation during the
#   wait -- that was the true cause of the "1 s self-rise").
# - early_seat_leave penalty -2.0/step while waiting.
# - 30 s episodes to cover wait+rise+stand. Same fix package as rise11/12.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
/root/miniconda3/envs/q1-train/bin/python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=rise_a --env.scene.num-envs=3072 --env.sim.nconmax=60 --env.sim.njmax=120 \
  --env.episode-length-s=30.0 --agent.max-iterations=50 --agent.save-interval=5 \
  --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
  --agent.resume=True --agent.load-run=.*s1a_rise12 --agent.load-checkpoint=model_1245_go.pt \
  --agent.run-name=s1a_rise13b \
  --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
  --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
  --agent.algorithm.learning_rate=0.0003 \
  --env.soft_limit_terminate=True \
  --env.stand-final-bias-enabled=False \
  --env.wait-go-enabled=True \
  --std_floor_enabled=True --actor_freeze_iters=0 \
  > logs/stage1a/train_rise13b.log 2>&1
echo "EXIT=$?" >> logs/stage1a/train_rise13b.log
tail -2 logs/stage1a/train_rise13b.log
