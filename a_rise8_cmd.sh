#!/bin/bash
# rise8: continuation of rise7 (150 iters) — the 50-iter probe showed a clear
# improving trend (stand_hold 0->132, forbidden_leg_contact 1.3 -> 0.2-0.6/ep)
# but the left-ankle clamp-riding collapse is not yet resolved.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
/root/miniconda3/envs/q1-train/bin/python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=rise_a --env.scene.num-envs=3072 --env.sim.nconmax=60 --env.sim.njmax=120 \
  --env.episode-length-s=15.0 --agent.max-iterations=150 --agent.save-interval=25 \
  --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
  --agent.resume=True --agent.load-run=.*s1a_rise7 --agent.load-checkpoint=model_1196.pt \
  --agent.run-name=s1a_rise8 \
  --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
  --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
  --agent.algorithm.learning_rate=0.0003 \
  --env.soft_limit_terminate=True \
  --std_floor_enabled=True --actor_freeze_iters=0 \
  > logs/stage1a/train_rise8.log 2>&1
echo "EXIT=$?" >> logs/stage1a/train_rise8.log
tail -2 logs/stage1a/train_rise8.log
