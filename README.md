# Q1 坐凳站起 · 阶段一「长时间坐稳」（Q1-SitStand-Stool）

基于 **mjlab（MuJoCo Warp）+ RSL-RL PPO** 的 Q1 人形机器人坐凳任务训练工程。
本仓库聚焦**阶段一验收**：**20 秒回合内连续坐稳 ≥ 15 秒、跑满回合、末帧仍坐稳、全程无失败终止**。

> 当前状态（2026-12-21）
> - 最佳水平：独立复评（20 回合，seed 123）约 **50% 通过**（R1 `model_2280` 10/20；旧参考 P2 `model_2160` 9/20），
>   中位最长连续坐稳 ≈ 17.3 s，最长 ≈ 18.5 s。**阶段一验收尚未稳定达成**。
> - 6 回合快速筛选（seed 42）噪声很大（同一检查点不同进程测出 5/6、3/6、4/6），只能筛选用，不能作为结论。
> - 2026-12-21 起改走**从零训练线**（`experiments/optimizers/stage1t_scratch.py`）：
>   γ=0.995、30 s 训练回合、实测对称参考、扩展观测（`obs_extras`）、腕-凳间距稠密惩罚。
>   首段 150 轮闸门未过（0/6，0.76 s 左肩 roll 软限位，已停下排查）。进展见 `docs/EXPERIMENTS.md` 与 `logs/stage1t/progress.log`。

## 验收判据（固定，不随实验修改）

| 项 | 要求 |
|---|---|
| 评测设置 | 20 s 回合（50 Hz 控制，decimation 10 × 0.002 s 物理步）、名义布局、无观测噪声 |
| 连续坐稳 | `sit_ok` 连续 ≥ 15 s（3000 帧附近边界有单测） |
| `sit_ok` 定义 | 座面有效承重 `support_frac ≥ 0.20`、双脚着地、躯干倾角 < 0.45 rad、骨盆水平偏差 `dxy < 0.10 m`、无禁止接触、座面穿透 ≤ 0.06 m |
| 回合 | 跑满 20 s |
| 末帧 | 末帧仍满足 `sit_ok` |
| 终止 | 全程无失败终止（tilt / forbidden / soft limit / penetration / non-finite） |

验收判据定义在 `sit_stand/config.py` 的 `ThresholdsCfg` 与 `sit_stand/mdp/state.py` 的 `episode_passed_long`，**不要通过改判据来“通过”**。

## 目录结构

```
sit_stand/              环境实现（任务本体）
  config.py             全部配置：阈值/参考姿态/奖励权重/观测/事件/终止/PPO 配置
  reference.py          坐姿参考姿态（矢状面 IK 值 + 侧向/手臂覆盖）与平滑插值
  robot.py, stool.py    机器人/凳子模型与占位体模修正
  actions.py            参考关节位置 + 残差动作、肘/踝软限位
  mdp/
    state.py            物理指标计算（每步缓存）、阶段状态机、重置与验收辅助
    rewards.py          奖励/惩罚项
    observations.py     观测项
    terminations.py     终止项
scripts/                训练、评估、回放、导出等入口
tests/                  静态配置 + 相位机回归测试（`python tests/test_task_and_config.py`，41 项）
configs/                体模修正 / 凳子尺寸参数 yaml
experiments/            各轮自动优化驱动脚本、分析工具、计划任务包装脚本（见 experiments/README.md）
docs/
  EXPERIMENTS.md        轮次总表：每轮改了什么、从哪出发、得到什么结论
  CHECKPOINTS.md        关键检查点清单与已确认指标（训练机路径）
  task_books/           各阶段任务书 / 复核清单
  handoff/              交接说明
pip_freeze.txt          训练环境依赖快照
```

## 环境

- WSL2（发行版 `Q1-Train`），conda 环境 `q1-train`，Python 入口 `/root/miniconda3/envs/q1-train/bin/python`
- GPU：RTX 5060（单卡；训练与评测不要并行跑）
- 代码权威目录（训练机）：`/root/q1-training/q1-sit-stand-stool`（本仓库）
- 训练日志 / 检查点 / 评测输出**不入库**：`logs/rsl_rl/q1_sit_stand_stool/<时间>_<run-name>/`、`logs/stage1*/`、`eval_outputs/`

## 常用命令（在仓库根目录、WSL 内执行）

```bash
PY=/root/miniconda3/envs/q1-train/bin/python

# 单元测试（无需 GPU）
$PY tests/test_task_and_config.py

# 训练：续训（从某个检查点出发；max-iterations 是“再训多少轮”）
$PY -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=sit --env.scene.num_envs=64 --env.episode-length-s=20.0 \
  --agent.max-iterations=150 --agent.save-interval=30 --agent.seed=42 \
  --agent.resume=True --agent.load-run='.*start' --agent.load-checkpoint=model_base.pt \
  [--env.reward_weights.xxx=... ...]

# 从零训练
$PY -u scripts/train_sit_stand.py Q1-SitStand-Stool-v0 \
  --env.stage=sit --env.scene.num_envs=64 --env.episode-length-s=30.0 \
  --env.obs_extras=True --agent.algorithm.gamma=0.995 \
  --agent.max-iterations=150 --agent.save-interval=50 --agent.seed=42

# 评测（验收口径：20 s 回合 / 15 s 目标）
$PY -u scripts/evaluate_sit_stand.py \
  --checkpoint logs/rsl_rl/q1_sit_stand_stool/<run>/model_xxxx.pt \
  --stage sit --episodes 20 --seed 123 --episode-length-s 20.0 --long-target-s 15.0 \
  --render false --no-frame-log --out-dir eval_outputs/<tag>
```

## 评测约定（踩过的坑，务必遵守）

1. **必须用检查点的原始路径评测**。评测脚本从 `<checkpoint 同级>/params/env.yaml` 读回训练时的参考/阈值/caps/`obs_extras`；
   单独拷贝 `.pt` 会丢训练配置（脚本现在会直接报错，`--allow-missing-train-config` 慎用）。
2. **评测不是逐位可复现**（同检查点同种子两次结果可差 1–2 个回合），6 回合筛选只做筛选；
   结论至少看 20 回合、最好换独立种子（如 123）并在新进程里跑。
3. 杀优化器/训练进程时：先用 `ps` 找 PID 再 `kill`（别用 `pkill -f`，会误杀自身命令）；同时停掉对应的 Windows 计划任务，否则 15 分钟后会被自动拉起抢 GPU。

## 关键实现要点（读代码前先知道）

- **观测**：默认 90 维（actor）/ 93 维（critic）。`--env.obs_extras=True` 时 actor 94 维 / critic 98 维：
  追加 `torso_pitch_margin`（有符号躯干俯仰裕度 `(pitch−0.13)/0.10`）、`pitch_ema_trend`（4 s EMA 趋势 `/0.04`）、
  `left/right_foot_load`（足底法向力/体重）；critic 再加 `time_since_seated`。旧检查点保持 90/93 维可评。
- **动作**：22 关节位置残差，`target = reference(t) + 0.25 · a`；肘有软上限 cap，踝可选 cap。
- **足底力**：必须用 `left/right_foot_support`（netforce 传感器）；旧的 `*_foot_contact` 是 `reduce=none, num_slots=1`，只能给接触布尔/计数。
- **参考姿态**：坐姿骨盆 z=0.267 m、x=0.03 m，矢状面实测对称值 `hip −1.3290 / knee 1.2791 / ankle −0.2400`，
  手臂 `arm_forward_rad = −0.30`（避免手腕碰凳）。旧 IK 值（按 z=0.33 算）只保留在配置默认值里作追溯。
- **奖励**：`reward_weights` 集中在 `config.py`，通过 `sync_reward_weights` 下发到各 term；
  训练专用惩罚项（`seated_drift` / `torso_pitch_floor` / `foot_slip` / `pelvis_yaw` / `foot_drift` /
  `seat_load_band` / `foot_lr_imbalance` / `wrist_seat_clearance` 等）默认权重 0，由命令行开启。

## 已知不确定与下一步

- 阶段一瓶颈：保持 17–18 s 后末段失稳（旧参考：俯仰慢漂→倾角崩；新参考：脚离地 + 右手腕碰凳面）。
- 正在验证的路线：从零训练线（见 `docs/EXPERIMENTS.md` 的 T 轮与 `experiments/optimizers/stage1t_scratch.py` 头注释）。
- 自然度 / 手放膝 / 手臂慢调制属于**阶段一通过之后**的工作，不在当前验收内。
