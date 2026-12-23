#!/bin/bash
# E training smoke test: 2 iters, 128 envs, target 1s, pre-rise 30%, sit-rewards-on-go.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
/root/miniconda3/envs/q1-train/bin/python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=rise_a --env.scene.num-envs=128 --env.sim.nconmax=60 --env.sim.njmax=120 \
  --env.episode-length-s=30.0 --agent.max-iterations=2 --agent.save-interval=1 \
  --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
  --agent.resume=True --agent.load-run=.*s1a_rise12 --agent.load-checkpoint=model_1245_go.pt \
  --agent.run-name=s1a_E_smoke \
  --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
  --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
  --agent.algorithm.learning_rate=0.00005 --agent.algorithm.schedule=fixed \
  --lr_force=0.00005 \
  --env.soft_limit_terminate=True \
  --env.stand-final-bias-enabled=False \
  --env.wait-go-enabled=True --env.wait-go-fixed-s=1.0 \
  --env.wait-go-pre-rise-frac=0.3 \
  --env.sit-rewards-stop-on-go=True \
  --env.seated_snapshot_file=logs/stage1a/seated_snapshots_sit030_v2.npz \
  --env.reward_weights.seat_support=2.0 --env.reward_weights.sit_progress=4.0 \
  --env.reward_weights.long_sit_progress=6.0 --env.reward_weights.load_dense=2.0 \
  --env.reward_weights.load_deficit=-1.0 \
  --std_floor_enabled=True --actor_freeze_iters=10 \
  > logs/stage1a/train_E_smoke.log 2>&1
echo "EXIT=$?" >> logs/stage1a/train_E_smoke.log
tail -3 logs/stage1a/train_E_smoke.log
