#!/bin/bash
# E fine-tune f: from R4 (T=3s, wait 84%, rise 34%), leg-seat clearance penalty
# -1.5 -> -4.0 to suppress rise-phase leg-stool collisions (forbidden_leg_contact).
# 20 iters per segment, eval wait=3s after each; stop segment loop if rise stagnates.
cd /root/q1-training/q1-sit-stand-stool
export HOME=/root CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled MUJOCO_GL=egl
PY=/root/miniconda3/envs/q1-train/bin/python
T=3.0
PREV_RUN='.*s1a_E_r4'; PREV_CK='model_1321.pt'
BEST_RISE=0.0
for ROUND in 1 2 3 4 5 6; do
  NAME="s1a_Ef_r${ROUND}"
  echo "=== EF ROUND $ROUND T=${T}s legw=-4.0 from $PREV_RUN/$PREV_CK ==="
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
    --env.reward_weights.leg_seat_clearance=-4.0 \
    --std_floor_enabled=True --actor_freeze_iters=0 \
    > logs/stage1a/train_Ef_r${ROUND}.log 2>&1
  echo "TRAIN_EXIT=$?"
  D=$(ls -dt logs/rsl_rl/q1_sit_stand_stool/*_${NAME} 2>/dev/null | head -1)
  CK=$(ls $D/model_*.pt 2>/dev/null | sort -t_ -k2 -n | tail -1)
  echo "EF ROUND $ROUND ckpt=$CK"
  $PY experiments/tools/q13_e_eval.py --checkpoint "$CK" --wait-s $T --episodes 64 --seed 5 \
      --out eval_outputs/q13_Ef_eval_r${ROUND}_w${T}_s5.json 2>&1 | grep '\[E_eval\]' | tail -1
  $PY - <<PYEOF
import json
d=json.load(open('eval_outputs/q13_Ef_eval_r${ROUND}_w${T}_s5.json'))
print('EF_R%d wait_rate=%s rise_rate=%s both=%s terms=%s' % (${ROUND}, d['wait_rate'], d['rise_rate'], d['both_rate'], d['term_reasons']))
PYEOF
  PREV_RUN=".*${NAME}"; PREV_CK=$(basename "$CK")
done
echo "EF_DONE"
