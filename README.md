# Q1 坐凳站起 · 完整链路与阶段一验收（Q1-SitStand-Stool）

基于 **mjlab（MuJoCo Warp）+ RSL-RL PPO** 的 Q1 人形机器人坐凳站起工程。
固定验收流程：**坐稳 15 s → 起身 → 站稳 0.8 s**（30 s 回合口径，双 seed 42 / 123 各 20 局，≥ 16/20；
官方脚本 `scripts/evaluate_sit_stand.py`）。阶段一（仅坐稳）的判据与配置见 [`docs/开发说明.md`](docs/开发说明.md)。

> **结果必须连同口径一起引用。** 因果 5 帧多数滤波判定口径**尚未签字**（签字单：
> [`docs/acceptance_signoff_filtered_gate.md`](docs/acceptance_signoff_filtered_gate.md)），
> 因此下面同时列出滤波口径与原始口径的数字及已知局限，不得只留 100%。

## 当前最佳归档（2026-12-25）

| 角色 | 权重 | 说明 |
|---|---|---|
| 起身策略 | [`archive/DP1b_iter70_2026-12-25/model_1314.pt`](archive/DP1b_iter70_2026-12-25/model_1314.pt) | DP1b iter70，冻结 actor obs normalizer；同级 `params/env.yaml`、`model_1314.sha256` 与 7 份评测 JSON 齐全 |
| 坐姿策略（完整链路前半段） | [`archive/m399_sit_2026-12-21/model_399.pt`](archive/m399_sit_2026-12-21/model_399.pt) | Y 轮从零训练 400 iter；同级 `params/env.yaml`、`params/agent.yaml`、`model_399.sha256` |

两个权重均以 `.gitignore` 的 `!archive/**/*.pt` 白名单显式入库，SHA256 与训练机一致。
**评测必须用检查点的原始目录（同级要有 `params/env.yaml`）**；单独拷贝 `.pt` 会丢训练配置并产生假的 0/20。

## 验收结果（含口径与局限）

### 1. 滤波口径（因果 5 帧多数滤波，**待签字**）

`support_ok` / `sit_ok` / 状态机 / `long_sit_frames` 使用当前帧及之前 4 帧共 5 帧中 ≥3 帧
`support_frac >= threshold` 判定；仅改变判定，不改变物理动力学、动作输出与奖励物理量。
在线滤波与离线重算逐帧一致率 **1.000000**（90051 帧）。

- `model_1314` 完整链路（到站立保持 0.8 s）：seed42 **20/20**、seed123 **20/20**；
  扩展评测 seed7 128/128、seed5 64/64（均 ≥16/20）。
- 成功复核（`model_1314`，seed5 64 局）：末帧 `stand_ok` **62/64 = 96.9%**、
  末帧已离座 **64/64 = 100%**；go 后最长连续 `stand_ok` 最小 1.22 s / 中位 1.87 s / 最大 6.96 s（门槛 0.8 s）。
  全部局均以 `time_out` 终止，但并非“只靠没终止”：均实际起身、离座并达到 0.8 s 站立保持。

### 2. 原始口径（无 5 帧滤波，`--no-support-filter`，与滤波口径并列留档）

- `model_1314`：seed42 **18/20 = 90%**（2 局失败均为 go 后站不稳，最长连续 `stand_ok` 仅 0.48 / 0.56 s < 0.8 s；
  到达仍为 20/20，交接时间 16.80–27.28 s）、seed123 **20/20 = 100%**（到达 20/20，交接 16.80–24.26 s）。
- 基线（m399 实时坐 → `model_1245_go`）：原口径到达 **18/64**，滤波口径 **64/64**。
- 两粒验收种子在原口径下也都 ≥16/20，但 seed42 从 100% 降到 90%，且失败来自起身后站不稳而非等待判定；
  **签字方需知悉“通过”对滤波口径有依赖**。原始 JSON 见
  [`archive/DP1b_iter70_2026-12-25/results/*_UNFILTERED.json`](archive/DP1b_iter70_2026-12-25/results/)。

### 3. 已知局限（必须与上述数字一起引用）

1. **100% 是标称 / 准标称条件**：凳子位置、高度、机器人初态、观测噪声固定为零；座面摩擦仍每局随机 0.5–0.8、
   执行器延迟仍随机，不代表抗扰动能力。
2. **交接时刻高度集中**：seed5 64 局 16.82–16.98 s、seed7 128 局 16.82–18.46 s，128 局接近同一局重复多次。
3. **训练曲线方差大**：iter10..100 为 47, 23, 56, 51, 47, 64, 64, 54, 47, 17（/64），单档成绩余量可能很薄。
4. **不可写成“起身后长期站稳”**：STAND_FINAL 内 `stand_ok` 断因 **99.9%（1494/1495）为 `foot_load_only`**
   （脚承重低于 30% 体重阈值反复闪断，中位 1 帧），姿态上没有倾角超限、抬脚、离座的真晃动；
   go 后最长连续 `stand_ok` 中位仅 1.8 s。
5. **凳子摆放容差是实机最大风险**：`stool_dx = -0.02 m` 与 `stool_z = +0.01 m` 两档 arrival **0/20**，
   原因是 m399 坐姿段的 `dxy` 几何判据（0.10 m）越线，物理上仍坐得住（视频复核确认）；
   高延迟 `lag9` 17/20、`lag10` 4/20 为遗留风险。扰动扫描选型见签字单第 6 条。
6. **实机感知与机械负载未验证**：`foot_load`、`seat_support`、`seat_rel_pos` 不是编码器 / IMU 直接可得；
   坐姿 `support_frac` 中位 0.42、P10 0.31，腿仍承担约六成体重，上实机前须补测膝 / 髋持续力矩与温升。
7. **滤波口径待正式签字**：签字单第 11 条明确需任务下达人 / 项目负责人签字，审阅方不得代签。

完整判据对照、扰动扫描、凳子容差分解与实机可得性核对见
[`docs/acceptance_signoff_filtered_gate.md`](docs/acceptance_signoff_filtered_gate.md)。

## 复现（WSL 训练机）

```bash
PY=/root/miniconda3/envs/q1-train/bin/python
cd /root/q1-training/q1-sit-stand-stool

# 单元测试（无需 GPU）
$PY tests/test_task_and_config.py

# 阶段一坐稳验收（20 s 回合 / 15 s 目标；权重与 params/env.yaml 必须同级）
$PY -u scripts/evaluate_sit_stand.py \
  --checkpoint archive/m399_sit_2026-12-21/model_399.pt \
  --stage sit --episodes 20 --seed 123 --episode-length-s 20.0 --long-target-s 15.0 \
  --render false --no-frame-log --out-dir eval_outputs/m399_s123

# 完整链路（m399 实时坐 → model_1314 起身；脚本内 CK399 需指向 archive/m399_sit_2026-12-21/model_399.pt）
$PY -u experiments/tools/q13_fullchain_baseline.py \
  --seed 42 --episodes 20 \
  --rise-ckpt archive/DP1b_iter70_2026-12-25/model_1314.pt
# 原始口径对照：在命令行追加 --support-filter=False
```

训练与评测不要并行跑（单卡 RTX 5060）。评测不是逐位可复现（同检查点同种子可差 1–2 个回合），
6 回合筛选只做筛选，结论至少 20 回合并换独立种子在新进程里跑。

## 目录结构

```
sit_stand/              环境实现（任务本体）：config.py / reference.py / robot.py / stool.py / actions.py / mdp/
scripts/                训练、评估、回放、导出等入口（evaluate_sit_stand.py 为官方验收脚本）
tests/                  静态配置 + 相位机回归测试
configs/                体模修正 / 凳子尺寸参数 yaml
archive/                复现归档结果所需权重 + params/env.yaml + 评测 JSON（唯一入库的 .pt 目录）
  DP1b_iter70_2026-12-25/   model_1314.pt（起身）+ 7 份结果 JSON
  m399_sit_2026-12-21/      model_399.pt（坐姿）+ 训练参数
experiments/            各轮自动优化驱动脚本、分析工具、计划任务包装脚本（见 experiments/README.md）
docs/
  开发说明.md                     阶段一（坐稳）时期配置、验收判据、命令与踩坑约定
  acceptance_signoff_filtered_gate.md  滤波口径签字单（含原始口径对照与全部已知局限）
  EXPERIMENTS.md                 轮次总表：每轮改了什么、从哪出发、得到什么结论
  CHECKPOINTS.md                 关键检查点清单与已确认指标（训练机路径）
  task_books/                    各阶段任务书 / 复核清单
  handoff/                       交接说明
pip_freeze.txt          训练环境依赖快照
```

## 环境

- WSL2（发行版 `Q1-Train`），conda 环境 `q1-train`，Python 入口 `/root/miniconda3/envs/q1-train/bin/python`
- GPU：RTX 5060（单卡；训练与评测不要并行跑）
- 代码权威目录（训练机）：`/root/q1-training/q1-sit-stand-stool`
- 训练日志 / 中间检查点 / 评测输出**不入库**：`logs/rsl_rl/q1_sit_stand_stool/<时间>_<run-name>/`、
  `logs/stage1*/`、`eval_outputs/`；仅 `archive/**/*.pt` 通过 `.gitignore` 白名单例外入库。
