#!/usr/bin/env bash
set -uo pipefail
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
source /root/miniconda3/etc/profile.d/conda.sh
conda activate q1-train
SRC=logs/rsl_rl/q1_sit_stand_stool/2026-12-16_19-44-35_r4_A_100
D=logs/rsl_rl/q1_sit_stand_stool/r7_E_start
rm -rf "$D"; mkdir -p "$D/params"
cp -p "$SRC/model_546.pt" "$D/model_546.pt"
cp -p "$SRC/params/env.yaml" "$SRC/params/agent.yaml" "$D/params/"
mkdir -p logs/train logs/r7
timeout 1800 python -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=sit --env.scene.num_envs=64 \
  --agent.max-iterations=20 --agent.save-interval=10 \
  --agent.num-steps-per-env=48 --agent.seed=42 \
  --agent.resume=True --agent.load-run=r7_E_start \
  --agent.load-checkpoint=model_546.pt \
  --std-override=0.08 \
  --agent.algorithm.learning_rate=0.0002 \
  --agent.algorithm.entropy_coef=0.0 \
  --agent.algorithm.desired_kl=0.005 \
  --agent.algorithm.num_learning_epochs=3 \
  --env.reward_weights.load_dense=2.0 \
  --env.reward_weights.sit_progress=4.0 \
  --env.reward_weights.load_deficit=-1.0 \
  --env.reward_weights.foot_lift=-0.1 \
  --env.reward_weights.action_rate_l2=-0.02 \
  --env.ankle_cap.enabled=True \
  --agent.logger=tensorboard --agent.run-name=r7_E_smallstd20 \
  > logs/train/r7_E_smallstd20.console.log 2>&1
echo "EXIT=$?" >> logs/train/r7_E_smallstd20.console.log
tail -3 logs/train/r7_E_smallstd20.console.log
