#!/bin/bash
# E curriculum driver (记录 E spec 2026-12-23).
# From model_1245_go.pt (96-dim zero-padded), new 0.30 pool restored,
# wait-go target 1s, +2s when the 64-ep eval wait-rate > 0.70, cap 15s.
# sat-reward on go (stop_on_go), 30% pre-rise slots, LR fixed 5e-5 forced.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
PY=/root/miniconda3/envs/q1-train/bin/python
T=1.0
PREV_RUN='.*s1a_rise12'
PREV_CK='model_1245_go.pt'
FREEZE=10
for ROUND in 1 2 3 4 5 6 7 8 9 10; do
  NAME="s1a_E_r${ROUND}"
  echo "=== ROUND $ROUND target=${T}s freeze=$FREEZE from $PREV_RUN/$PREV_CK ==="
  $PY -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
    --env.stage=rise_a --env.scene.num-envs=3072 --env.sim.nconmax=60 --env.sim.njmax=120 \
    --env.episode-length-s=30.0 --agent.max-iterations=20 --agent.save-interval=5 \
    --agent.num-steps-per-env=24 --agent.seed=42 --agent.logger=tensorboard \
    --agent.resume=True --agent.load-run="$PREV_RUN" --agent.load-checkpoint="$PREV_CK" \
    --agent.run-name="$NAME" \
    --env.arm_action_scale=0.10 --env.pitch_ema_tau_s=4.0 \
    --agent.algorithm.gamma=0.995 --agent.algorithm.lam=0.95 \
    --agent.algorithm.learning_rate=0.00005 --agent.algorithm.schedule=fixed \
    --lr_force=0.00005 \
    --env.soft_limit_terminate=True \
    --env.stand-final-bias-enabled=False \
    --env.wait-go-enabled=True --env.wait-go-fixed-s=$T \
    --env.wait-go-pre-rise-frac=0.3 \
    --env.sit-rewards-stop-on-go=True \
    --env.seated_snapshot_file=logs/stage1a/seated_snapshots_sit030_v2.npz \
    --env.reward_weights.seat_support=2.0 --env.reward_weights.sit_progress=4.0 \
    --env.reward_weights.long_sit_progress=6.0 --env.reward_weights.load_dense=2.0 \
    --env.reward_weights.load_deficit=-1.0 \
    --std_floor_enabled=True --actor_freeze_iters=$FREEZE \
    > logs/stage1a/train_E_r${ROUND}.log 2>&1
  echo "TRAIN_EXIT=$?"
  D=$(ls -dt logs/rsl_rl/q1_sit_stand_stool/*_${NAME} 2>/dev/null | head -1)
  CK=$(ls $D/model_*.pt 2>/dev/null | sort -t_ -k2 -n | tail -1)
  echo "ROUND $ROUND ckpt=$CK"
  $PY experiments/tools/q13_e_eval.py --checkpoint "$CK" --wait-s $T --episodes 64 --seed 5 \
      --out eval_outputs/q13_E_eval_r${ROUND}_w${T}_s5.json 2>&1 | grep '\[E_eval\]' | tail -1
  WR=$($PY -c "import json;print(json.load(open('eval_outputs/q13_E_eval_r${ROUND}_w${T}_s5.json'))['wait_rate'])" 2>/dev/null)
  echo "ROUND $ROUND wait_rate=$WR at T=$T"
  OK=$($PY -c "print(1 if float('$WR')>0.70 else 0)" 2>/dev/null)
  if [ "$OK" = "1" ]; then T=$($PY -c "print(min(15.0, $T+2.0))"); fi
  if [ "$T" = "15.0" ] && [ "$OK" = "1" ]; then
    echo "=== reached 15s target after round $ROUND; doing one more 20-iter polish ==="
  fi
  PREV_RUN=".*${NAME}"; PREV_CK=$(basename "$CK"); FREEZE=0
done
echo "CURRICULUM_DONE"
