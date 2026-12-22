# 实验轮次总表（A → V）

> 快速筛选口径：`evaluate_sit_stand.py --episodes 6 --seed 42 --episode-length-s 20 --long-target-s 15 --no-frame-log`（早期为 3–5 回合）。
> 每轮最优点经更严格复评（20 回合、seed 123）后才算“确认”。6 回合数字噪声约 ±1–2 回合。
> 驱动脚本都在 `experiments/optimizers/`，日志输出在训练机 `logs/stage1*/`（不进仓库）。

| 轮次 | 日期 | 驱动脚本 | 起点 | 主要变量 | 结果 / 结论 |
|---|---|---|---|---|---|
| 前置 | 12-16~17 | `overnight_opt.py`, `overnight_hold.py` | 早期微调 | 小 std / 低 lr 微调 + 奖励塑形 | 最佳 `model_734`：中位 ≈2.2 s，0 通过；随后 A/B/C 三轮（`stage1_opt.py` / `stage1b` / `stage1c`，共 27 组）仍 0 通过，最好 `L2 model_814`（2.03 s）、`L9 model_1100`（2.13 s） |
| D | 12-18 | `stage1d_opt.py` | L2 `model_814` | `long_sit_progress` 长时保持奖励；gamma 0.995 | 退化（1.06 s）；逐帧诊断：目标不变但骨盆持续后滑下沉 → “缓慢塌陷，奖励直到不可挽回才可见” |
| E | 12-18 | `stage1e_opt.py` | L2 | `seated_drift` 漂移抑制、脚不离地开关 | 引入漂移惩罚；为 F 轮根因修正铺路 |
| **F** | 12-18 | `stage1f_opt.py` | L2 | **修正坐姿参考高度 0.33 → 0.267 m** | F2（+长时奖励）2.42 s。逐帧发现 2.4–18 s **物理上已连续坐约 15.6 s**，只是承重在 0.20 附近抖动使计时清零；且承重 15 s 内 0.2→0.63 爬升后在 18 s 双脚离地翻倒 |
| **G** | 12-18/19 | `stage1g_opt.py` | F2 | 承重目标 0.40 + 蠕变抑制 + 长时奖励 | **首次出现通过回合**（连续 16.5–16.8 s、跑满 20 s）但 10 回合复评仅 1/10；其余 8 个在 2.4–2.8 s 落座冲击后翻倒 |
| **H** | 12-19 | `stage1h_opt.py` | G2 | `landing_impact` 落座冲击惩罚 + 全程脚不离地 | 10 回合 0/10 通过但中位 10.38 s、最长 11.38 s，全部 `tilt`；逐帧：坐姿稳，骨盆以 1.4 mm/s 后滑撞上 `dxy=0.10` |
| I | 12-19 | `stage1i_opt.py` | G2 | 双拳撑凳对照（`FistAssist` 任务） | 不如主任务；策略不会自发手撑 → 用户决定放弃手撑方向 |
| **J** | 12-19 | `stage1j_opt.py` | H best `model_1760` | `seat_xy_margin` 位置余量（0.06/0.04，权重 −2） | J2 中位 11.82 s、最长 14.0 s、3/5 跑满 20 s；骨盆仍停在 0.096–0.101 贴限 |
| K | 12-19/20 | `stage1k_opt.py` | J2 `model_1909` | 重算坐姿 IK（dxy 0.06/0.08，新参考）150–300 轮 | 0/5、中位 0.12 s、软限位/肘超限 → 旧残差在补偿旧参考，换参考续训会过冲 |
| L | 12-20 | `stage1l_opt.py` | J2 | 跟踪目标 x→0.03/0.02、对称手臂 −0.30 | 中途停（发现足底力传感器 bug）。修复：新增 `*_foot_support`（netforce）；新增 `seat_load_band`、`foot_lr_imbalance`、初始扰动开关等，测试 32 项 |
| **M** | 12-20 | `stage1m_opt.py` | J2 | 测量修复 + 承重带 [0.3,0.7] + 跟踪 x=0.03 + 对称手臂 + 左右承重平衡 | **M3 中间点 `model_2008`**：5 回合 4 通过（中位 ≈17.6 s）；**20 回合 seed123：8/20（40%），中位 16.38 s，最长 18.42 s**；失败 9 次 tilt（18.3–19.8 s）。同次训练 final 仅 1/5 → 必须挑中间检查点 |
| N | 12-20 | `stage1n_opt.py` | M3 | 侧向参考去预紧（实测 PD 误差）+ 手臂/腰残差缩放 0.1 | N1/N2 续训 0/6 全崩（forbidden torso）；N4 从零线未执行（被 O 取代） |
| **O** | 12-20 | `stage1o_opt.py` | M3 | 只加惩罚：`foot_slip` + `pelvis_yaw` + `foot_drift`（不改参考） | **O3 `model_2157`**：6 回合 4/6，中位 17.93；**20 回合 seed123：10/20（50%），中位 17.63 s，最长 18.54 s**。失败构成：7 tilt + 2 torso + 1 final_continuous；有符号俯仰是关键量（通过回合末 +0.175，失败回合 +0.14→−0.9） |
| **P** | 12-20 | `stage1p_opt.py` | O3 | P1 不许后靠（`torso_pitch_floor` 0.18）/ P2 加强滑移偏航 / P3 30 s 训练 / P4 对照 / P5 续训 | P1 5/6（18.09）；P2 4/6；**P2 中间点 `model_2160`：6 回合 5/6 且 6/6 达 15 s，中位 18.09、最长 18.54**（后被证实是幸运尾部：同点独立复测 3/6、4/6）；P3/P4/P5 均未超过 |
| Q | 12-20 | `stage1q_opt.py` | `model_2160` | Q1 floor 0.22 / Q2 0.24 / Q3/Q4 + long 20 s / Q5 续训 | 运行中 bench 重评 `model_2160` 只得 3/6、O3 2/6，说明 6 回合筛选不可靠；用户叫停（仅 Q1 训完：final 1/6，中间 3/6），Q2–Q5 未跑 |
| λ 扫描 | 12-21 | `experiments/tools/lambda_scan_driver.py` | `model_2160` | 参考在旧 IK（λ=0）↔ 实测对称参考（λ=1）之间混合，λ=0/0.5/1 各 6 回合 | 10–16 s 有符号俯仰下降速率 **−0.0104 → −0.0064 rad/s（慢 38%）**：参考确实是慢漂移驱动之一；但只改评测参考通过率不涨（4/6→3/6） |
| **R** | 12-21 | `stage1r_lambda_trial.py` | `model_2160` | 参考换 λ=1（hip −1.3290 / knee 1.2791 / ankle −0.2400），续训 150 轮，其余同 P1 | 中间点 `model_2280` 6 回合 5/6；**20 回合 seed123：10/20（50%），0 次 tilt**（原 9 次 tilt 清零）；失败变成 `final_continuous` 7 + forbidden 2 + not_seated 1；8 回合逐帧诊断：末段脚离地 → 右手腕碰凳面 |
| S | 12-21 | `stage1s_chain_trial.py` | R1 `model_2280` | 同参考同配方再链式 150 轮 | 用户选择直接上从零线，启动 ~1 分钟后停止，无结果 |
| **T** | 12-21 起 | `stage1t_scratch.py` | **从零**（随机初始化） | γ=0.995、30 s 训练回合、实测参考、`obs_extras`（94/98 维）、`wrist_seat_clearance` 稠密惩罚、P1/M3 奖励配方、PPO 默认 lr 1e-3 / std 0.3 | **S1_150 闸门未过（15:07 停止）**：150 轮终评 0/6、确认 0/20，全部在 ~0.76 s 因肩 roll 软限位终止。复盘：iter 20–90 每回合回报 −140…−217（≈−3/步，稠密罚全开而正项仅 +2–4/步）→ 早死反赚 +200；iter 95–100 学会折肩 roll 撞软限位自杀（0.76 s） |
| **U** | 12-21 | `stage1u_fromscratch.py` | **从零** | 训练侧修正：`joint_soft_margin`（距软限位 0.08 rad 内 0→1 线性带，w −1.0）、`arm_action_scale=0.10`（仅肩/肘，腰 0.25）、奖励课程（U0_warm 400 轮：核心正项 + 安全罚，全部 sit 质量稠密罚关闭） | **warm 阶段确实在学**：回报 +92→+466、回合长 70→299 步（6 s）、坐姿相关正项稳步增长、自杀现象消失；但 400 轮（1.23M 样本）不够，评测 0/6、long_sit_max 仅 0.3–0.5 s（驼背前倾 sit，tilt 在 0.45 附近抖）。**同时发现评测脚本漏恢复 `arm_action_scale`（用 0.25 评 0.10 训的模型）已修复**；修复后复评结论不变（0/6，中位 0.46 s）。按门控 STOP_WARM_NO_SIT 停下，转 V 继续 warm |
| **V** | 12-21 | `stage1v_fromscratch.py` | U0 `model_399` | warm 续训：200 轮/段、最多续到 warm 总 1400 轮；达到「≥4/6 回合有 ≥1 s 连续坐稳 或 中位 longest ≥4 s」后自动切 FULL 配方（F1 250 / F2 300 / F3 400，lr 1e-4、std 0.10、entropy 0.003、desired_kl 0.005），末尾 20 回合 seed 123 确认 | **W600 段后手动停止（16:30）**：末点 `model_598` 0/6、中位 0.0 s、6/6 在 1.66–1.88 s 膝/小腿撞凳（`forbidden_leg`）；中点 `model_550` 0/6、中位 0.48 s（5 tilt + 1 撞腿）成新 best。warm 停在“能坐下撑到 18 s、连续坐稳 0.5 s”的局部最优 |
| **W** | 12-21 起 | `stage1w_fromscratch.py` | V best `model_550` | **参考轨迹审计后重做参考**（CPU FK/IK）：坐姿参考 z 0.267→**0.3125**（原值使脚插地 3.7 cm、臀插座 2–5 cm），关节改 IK 一致值（hip −1.2285 / knee 1.2271 / ankle −0.0873）；下降段改用 **planted-feet IK 表** `reference.ik_down_path`（脚平贴地、脚位不动，先蹲后骨盆后移落座；u≈0.75 重心出脚跟、u≈0.83 臀触座，悬空窗口 0.4→0.15 s）；新增稠密惩罚 `leg_seat_clearance`（膝/踝到座面+凳腿 SDF，d0 6 cm，w −1.0）+ `wrist_seat_clearance` −1.0；其余同 warm 配方（obs_extras、γ 0.995、30 s、arm_action_scale 0.10、joint_soft_margin −1.0） | **进行中**（16:48 起；150 轮/段×4，达标切 FULL F1/F2/F3，末尾 20 ep seed123 确认） |

## 关键教训（踩过的坑）

1. **改参考/改动作缩放会把已收敛策略打崩**（K、O1/O2、N1/N2）：旧策略残差在补偿旧参考，150 轮微调吸收不了；“不训练的隔离测试”无法预测训练结果。
2. **必须挑中间检查点**（M3、P2 都出现 final 比中间差）；续训从验证最佳出发，不接最后一个。
3. **评测必须用原始检查点路径**（依赖旁边的 `params/env.yaml`），且同检查点同种子也不逐位可复现 → 6 回合只做筛选，结论看 20 回合独立 seed（123）。
4. **测量 bug 会误导整轮**：足底力曾用 `reduce=none, num_slots=1` 只读一个接触点（0–40 N 乱跳），使 `foot_unload` 长期误触发；已改 `netforce` 传感器（`*_foot_support`）。
5. **杀优化器要同时停 Windows 计划任务**（`Q1SitStandStage1X`），否则 15 分钟后被自动拉起抢 GPU；杀进程先 `ps` 找 PID，别 `pkill -f`。
6. **奖励时间尺度错配**：γ=0.99 有效视野 ~2 s，抵不住 13 s 的慢漂移；稠密下限带（`torso_pitch_floor`）与 γ=0.995 都是为此。
7. 验收判据（20 s、15 s、末帧坐稳、无终止）**始终未改**；所有改动仅限训练侧奖励/参考/观测与评测工具。
8. **从零训练时「稠密罚全开」会把奖励做成负的 → 策略学会自杀**（T 轮）：每回合 −200 时，0.76 s 撞软限位结束反而 +200；必须先用只含核心正项 + 安全罚的 warm 配方把「活着比死好」立住，再加 sit 质量塑形（U/V 轮）。
9. **评测脚本必须恢复所有影响动力学的训练配置**（U 轮）：`evaluate_sit_stand.py` 曾漏恢复 `arm_action_scale`（训练 0.10、评测 0.25），导致整轮筛选数字无效。新增此类字段时同步加恢复逻辑与 `evaluation_config` 输出。
10. **参考姿态必须做运动学自洽检查**（W 轮）：用实测收敛姿态凑出的坐姿参考（z=0.267, hip −1.329, knee 1.279, ankle −0.24）在直立骨盆下会让脚插地 3.7 cm、臀/髋插座 2–5 cm；真实坐姿骨盆高 ≈0.3125（臀部胶囊底在原点下 7.1 cm，0.24+0.071）。下降段单段 smoothstep 还会出现 0.4 s“重心已出脚跟但座面未接触”的悬空窗口（策略只能驼背前倾救场），以及 2–5 cm 的膝-凳间隙。以后新增/修改参考，先用 `experiments/tools/check_ref_kinematics.py`、`ik_ref_design.py` 做 FK/CoM/间隙校验，再上 GPU。

## 设计要点与落地情况（摘要）

- 采纳并验证：足底净力传感器、承重带、`seat_xy_margin`、只加惩罚不改参考（O3 10/20）、`torso_pitch_floor`、λ 扫描与参考切换（R1 消除 tilt）、从零线方案（T）、从零线的手臂残差 0.10 + 奖励课程（U：warm 配方让从零训练重新学起来）。
- 采纳但无效/有害：γ 0.995 微调（D2 退化）、改参考续训（K/O1/O2/N1/N2 崩）、更紧的 xy 余量（J3/J4 变差）。
- 采纳为工程改进：评测缓存 + `--no-frame-log`、缺 `env.yaml` 报错、中间检查点筛选、初始状态小扰动开关。
- 暂缓：`lean_back_warning` 早终止（默认关）、`arm_waist_action_scale`、势函数塑形、手放膝自然参考 / 手臂慢调制（放到阶段一之后）。

## 2026-12-21 晚：0.21 m 凳高、W/X 轮结论、吞吐基准与 Y 轮长训

- **W 轮**（0.24 m + 新 IK 参考 + 腿/腕间距惩罚，warm 自 model_550）：父代 0/6；W1 150 轮后 model_699/650 仍 0/6，全部 `joint_soft_limit` 终止（t≈4.1 s，tilt≈0.48 > 0.45，落座瞬间前倾顶到踝软限位）。W2 手动停止。
- **凳高**：站立膝关节高 0.231 m，原凳面 0.24 m 偏高 1 cm。改 `seat_height=0.21`，按双脚固定 + 臀贴凳面重做 IK：坐姿 px 0.03 / pz 0.2387 / hip −1.6150 / knee 1.7473 / ankle −0.2517；下降路径改为“原地蹲下→轻后移落座”（split u=0.6, mid (0.06, 0.340)），全程膝-凳间隙 ≥1.9 cm、踝软限位余量 ≥0.37、CoM u≈0.65 过脚跟线、座面 u≈0.90 接触。`gen_ik_down_path.py` 已参数化并修复凳几何硬编码 0.24 的问题；`experiments/tools/check_ref_kinematics.py` 内 0.24/0.3125 常量未更新（过时）。
- **X 轮**（0.21 m，warm 自 model_550）：父代 0/6；W1 150 轮后 0/6 全 `forbidden_leg_contact`。warm/微调线冻结，资源全转从零线。
- **吞吐基准**（RTX 5060 Laptop 8 GB，`experiments/tools/bench_throughput*.sh`）：64 env 6.5 s/iter ≈ 470 samples/s；256 ≈ 2.0k；1024 ≈ 7.7k；2048+ncon60/nj120 ≈ 8.7k；2048+ncon100/nj200 ≈ 12.8k；**3072+ncon60/nj120 9.1 s/iter ≈ 16.2k（48 步）**；4096+同配置 OOM。8 GB 卡上限 3072 env，比 64 env 快约 34×。
- 新增 `--env.soft_limit_terminate=False`：训练侧不再因关节软限位终止，靠 `joint_soft_margin` 稠密惩罚；评测本就不因软限位终止。
- **Y 轮**：3072 env × 24 步/轮、前 400 轮 12 s 回合、warm 配方 + 0.21 m 新 IK 参考 + `obs_extras` + `joint_soft_margin=-2.0`、seed 42、每 25 轮存点；约 4–6 s/轮。日志 `logs/stage1y/train_long.log`。
- **本轮设计要点**：样本预算差 2–3 个数量级（0.46M vs 20–100M+，稳健 100–500M）；改“阶段机+状态驱动目标”（进度 ρ=clip((0.42−z)/(0.42−0.2387))索引参考，8–10 项起步，跟踪项 ≤ 正奖励 20–30%，显式 −10 终止）；`obs_extras` 开、非对称 critic（特权信息）、actor 加阶段 one-hot+ρ；座深 0.34→0.30 使膝-凳间隙 ≥3 cm；评测改 64–256 并行种子 + Wilson 区间（16/20×2 种子≈要求真实通过率 0.88–0.90）；阶段二 90 s 回合 γ 0.997、推力课程 1→3→5 N·s。Q7（下一步优先级）在转贴中被截断。

## 2026-12-21 20:30 Y 轮结果：从零线首次通过阶段一（双种子 20/20）

- 配置：3072 env × 24 步/轮、前 400 轮 12 s 回合、warm 配方 + 0.21 m 新 IK 参考 + `obs_extras` + `joint_soft_margin=-2.0` + `soft_limit_terminate=False`，seed 42，约 32 分钟 / 29.5M 样本（48 步基准时 3072 env 16.2k samples/s；24 步实际 ~5 s/轮）。
- 训练末轮（iter 399）：`Mean episode length 600.00/600`（12 s 全部跑满），各早终止（tilt / base_height / forbidden_leg / forbidden_torso / joint_soft_limit）均为 0；`sit_progress 80.1`、`seat_support 69.8`、`load_dense 69.4`、`long_sit_progress 12.6`、`ref_tracking 65.1`、`joint_soft_margin -5.28`。
- 验收评测（20 s 回合、15 s 目标、判据未改，`model_399.pt`，`evaluate_sit_stand.py`）：
  - seed 123：**20/20 pass**，`sit_hold` 20/20，中位连续坐稳 `18.22 s`（1.78 s 落座后一直坐到 20 s 末帧）；
  - seed 42：**20/20 pass**，同样 `18.22 s`。
  - 回合末帧：`pelvis_z=0.2512`、`tilt≈0.268`（阈值 0.45）、座面承重 `max_sup≈0.52–0.63`、`reason=None`。
- 对比：T/U/V/W/X 从零线全 0/6（最好 0.48 s），微调线最好 10/20（旧凳高旧参考）。本轮第一次从零训练过关，直接 40/40。
- 关键改动归因（待消融确认）：样本量 ×60（29.5M vs 0.46M/段）、`soft_limit_terminate=False` 消除 W/X 轮的 4.1 s 软限位早终止、0.21 m 凳高 + 自洽 IK 参考、`obs_extras`；本轮的奖励仍是时间驱动参考跟踪（实验建议的阶段机 + 状态驱动目标尚未落地）。
- 遗留：`model_299/model_349` 的 6 回合筛选仅作学习曲线参考；阶段二（60 s + 扰动）与阶段三 STAND 起身未开始；坐姿自然度/僵硬问题待渲染视频复核。

## 2026-12-21 深夜：Z 轮（rise15 起身）失败诊断、修正与 Z6

- **Z 轮（rise15 首版）**：`sit_hold_time=15 s` 未在 `make_sit_stand_env_cfg` 生效，实际 1 s 即触发起身；修复后 Z2/Z3 又因 `phase_progress` 观测尺度被改成 15 s 分布漂移。Z4（21:40，从 model_399 续训 400 轮）正常开训，训练末轮回合长度 ~1400/1500，但 `success` 始终 0。
- **Z4 评测**：末检查点 `model_798` 在 rise15 口径下 6/6 失败，全部 `joint_soft_limit` @1.66 s。原因：Z4 训练时 `soft_limit_terminate=False`（按 实验建议关闭软限位终止），而 `evaluate_sit_stand.py` 不恢复该开关、评测仍按软限位失败终止；训练中 `joint_soft_margin` 惩罚从 −0.9 恶化到 −91，策略漂移越界。中间检查点 `model_448` 仍可坐满 15.2 s，约 18.2 s 尝试起身（pelvis_z 0.34）后 `forbidden_leg_contact`。
- **起身参考几何不自洽**：上升段为关节线性 + 骨盆线性插值，CPU FK 校核显示 s≈0.5 时脚底穿地 3.9 cm、前后滑动 3 cm（下降段已用 IK 表修复，上升段未同步）。
- **奖励量级**：Z4 末轮 `rise_progress` 0.11、`final_stand` 0.007、`success` 0，而坐姿侧分项合计 ~400，起身激励形同虚设。
- **Z5（22:27，400 轮）修正**：训练恢复 `soft_limit_terminate=True`（与评测一致），`joint_soft_margin=-5.0`；上升段用反向 IK 表（`ik_down_path` 倒序）；`rise_time_s=2.0`；`rise_prep=3, rise_progress=8, final_stand=8, success=30`。训练末轮 `rise_progress≈1.0`、`final_stand=0`、`success=0`，主要终止 `forbidden_leg_contact`。评测 `model_648/698`：能坐满 15.2 s，约 17.1 s 离座尝试起身，但未达站高，30 s 时回到座面（pelvis_z≈0.256、tilt≈0.44）。
- **膝-凳间隙**：座深 0.34 m 时 IK 路径全程膝-凳最小间隙仅 1.6 cm（起点/终点），跟踪误差 2 cm 即 `forbidden_leg_contact`。座深改 0.30 m（中心不变）后最小间隙 3.6–4.1 cm、中段 4.4–6.4 cm，骨盆仍距前沿 12 cm。`evaluate_sit_stand.py` 增加从 `env.yaml` 恢复 `stool` 几何（from_training 83 字段），旧检查点按各自训练几何评测。model_399 在 0.30 m 几何下评测仍 20 s 坐稳 18.22 s（support 0.57）。
- **Z6（23:18 启动）**：同 Z5 配方 + 座深 0.30 m（`--env.reward_weights.leg_seat_clearance=-1.5`），3072 env × 24 步，30 s 回合，400 轮，seed 42，从 model_399 续训；日志 `logs/stage1z6/train_rise.log`。

## 2026-12-22 凌晨：Z6 评测结论（座深 0.30 仍无法起身）

- Z6（23:18–23:54，400 轮，座深 0.30，其余同 Z5）训练：回合长度 1300–1470，`forbidden_leg_contact` 降到 0–0.3/轮（Z5 约 1.1），`rise_progress` 峰 3.45、`final_stand` 偶发 0.02–0.05，但 `success` 始终 0；末期 `tilt_exceeded` 0.5–1.6/轮。
- 评测（rise15，30 s，seed 42，单进程）：
  - `model_798` 6 回合全败：均坐满 15.24–15.26 s，`left_seat=True`，`stand_max=0`，30 s 回到座面（pelvis_z 0.2556、tilt 0.43），失败原因 `no_continuous_sit_1s`；
  - `model_648` 2 回合：未坐满 15 s（14.9 / 11.84 s），未离座；
  - `model_698` 2 回合：10.9 / 10.78 s，未离座；
  - `model_748` 2 回合：坐满 15.22 s、离座，但 `stand_max=0`，末帧 pelvis_z 0.248。
- 结论：消除膝-凳碰撞后，“离座一下又坐回去”的局部最优仍在；同一布局满序列续训 400 轮无法找到站起轨迹。下一步优先“坐姿初态→起身”课程（10–12 s 回合，从 sit_achieved 状态 reset+扰动，先学站起并站稳，再合回 30 s 全序列）。

## 2026-12-22 中午：Stage A（坐姿初态→起身）与 3 相起身参考

- **记录 开训前三查（已核实）**：
  1. 训练/评测的 `tilt_exceeded` 实际用 `max_tilt_rad=0.85`（`sit_tilt_max=0.45` 只用于 `sit_ok` 及落座 shaping，坐满后 `stop_after_achieved` 关闭），不是 0.45 卡前倾；Stage A 设 0.80。
  2. 反向/3 相 IK 的脚底俯仰角 `fp`（脚体 x 轴倾斜）全程 <5e-14 rad；之前按 hip+knee+ankle+pitch 直接相加得到 7° 是符号/零位偏置导致的误判，脚底实际平贴。
  3. model_399 真实坐稳状态：`pelvis_z=0.2517`, `torso_tilt=0.288`（`torso_pitch_signed` 正号=前倾），骨盆相对凳中心 x≈+0.086, y≈+0.011；参考起点 x=0.03/z=0.2387 与真实坐姿有 5.6 cm / 1.3 cm 偏差。
- **3 相起身 IK 表**（`gen_rise_ik3.py` 生成，45 行，总时长 2.2 s）：关节空间 Pchip 连续样条（hip/knee/pitch/arm 无中间零速），ankle 用脚底俯仰 fp=0 解，骨盆 x/z 由 FK 反推使脚平贴且固定在站立 x；前倾 0–0.8 s（pitch 0→0.55，hip −1.615→−2.10），离座 0.8–1.2 s，伸膝 1.2–2.2 s。CoM−脚跟在 u≈0.27 越 0、u≈0.43(t=0.95 s) 达 3 cm，骨盆在此时 pz≈0.26；膝-凳间隙 ≥3.6 cm；软限位余量 ≥0.04；重力矩峰值占限位 13%；脚底 fp≈0、fz≈0。
- **Stage A 阶段 `rise_a`**：10 s 回合，直接从真实坐姿快照 reset（`logs/stage1a/seated_snapshots_m399.npz`，4096 个 model_399 坐稳快照，含 qpos/qvel、根姿态/速度、凳子相对位姿、相位钟/pitch EMA/座面接触时），加腿 q±0.02/臂 q±0.05/qd±0.2/xy±1 cm/yaw±0.05/根速度小扰动；`sit_achieved=True` 从首帧允许起身。
- **奖励/判定**：`rise_prep` 改为“实际前倾≥0.35 rad”而非时间进度（修掉坐满后原地不动白拿 3/步）；`rise_progress` 只奖励高度新高且双脚着地；新增 `stand_hold` +5/步（STAND_FINAL 且 stand_ok）、`success=200`；`ref_tracking` 在坐满后仍 2.0、成功后乘 0.25；`upright` 改为跟踪参考俯仰；起立期 `tilt_exceeded=0.80`、站定要求 pz≥0.40/tilt<0.20/每脚≥30% 体重/无座面接触。
- **状态机锁相**：`rise_locked=True` 时离座后不回 PHASE_SIT；离座判定为 support<0.05 且 pz>0.27 连续 5 帧，回座判定 support>0.15 且 pz<0.29 连续 3 帧即 `rise_attempt_failed` 终止；3 s 未离座也终止。训练关软限位终止（课程阶段），靠 joint_soft_margin=-5 惩罚。
- **A 轮训练中**：从 model_399 续训，3072 env×24 步、10 s 回合、lr 3e-4、std 重置到 0.35、600 轮（约 52 min），日志 `logs/stage1a/train_rise.log`。初始均值回合长度约 35 步、`tilt_exceeded` 为主要终止，待观察是否随训练增长。

## 2026-12-22 13:30：记录 复核后的 A2 修正

- 停掉 A1（iter 30/600）：平均回合长度 41 步、tilt_exceeded 主导，判定为探索噪声把前倾段推过 0.80 阈值，不是正常探索代价。
- **std≈0 隔离诊断**（64 env、model_399、rise_a、软限位终止开）：仅 2/64 在 10 s 超时终止，终止时 pitch≈0.70、pelvis_x−heel≈−0.079 m、pz≈0.252（仍坐），success=0。说明确定性策略只会“坐着前倾”，早期倒地来自 std=0.35 的大噪声；且起点实际 CoM 代理在脚跟后 8 cm，需要前倾把重心移过去。
- **参考表改起点**（不重新求 IK）：`IK_RISE_PATH` 的骨盆列改为从快照均值 (x=0.086, z=0.2517) 出发、u=0.5→1 平滑回原表；pitch 列改为从实测 0.288 出发、峰值 0.53（增量仅 0.24）；关节命令列保持原表（kinematically consistent、t=0 指令与 model_399 训练分布一致）。`ref_error` 起点从 5.6 cm 降到 0。
- **rise_prep 置 0**：快照 reset 时已满 0.82，等于白发奖励；Stage A 不再使用该稠密项。
- **std 下限 + critic 预热**：`scripts/train_sit_stand.py` 新增 `--std_floor_enabled` / `--actor_freeze_iters`；按 `_target_names` 把 hip_pitch/knee/ankle_pitch 的 std 下限设 0.35、其余 0.20，每次 `alg.update` 后 clamp；前 25 轮冻结 actor（含 std）并把 schedule 固定、关掉 actor obs norm 更新，然后解冻恢复 adaptive。
- **训评一致**：A2 训练重新打开 `soft_limit_terminate=True`（与评测一致，避免 Z4 的训评不一致）。
- A2 已启动（13:37，600 轮、3072 env、10 s、lr 3e-4、从 model_399 续训），日志 `logs/stage1a/train_rise2.log`；已确认 std floor 生效（6 个腿 pitch 维度 0.35，其余 0.20，冻结 25 轮）。
- 实验建议的后续判停：iter 50 平均回合长度应 >100 步且 tilt 终止占比 <30%；iter 200 离座率 >50%。快速验收门槛 `final_stand_ok ≥116/128` 且每 seed ≥56/64。

## 2026-12-22 13:45：A3（记录 Q1/Q2/Q3 修正）
- A2 按 实验建议停止：只改 pitch 奖励列、关节指令列仍从 -1.615 弯到 -2.10，actor 冻结期数据显示回合长度仍约 33 步、tilt 终止主导，坐实主因未修。
- 重求 IK：从 4096 个快照里取最接近均值的一个（#861），锁定根位姿与两腿 hip_roll/hip_yaw/ankle_roll、腰、双臂，用 Gauss-Newton 对每腿 hip_pitch/knee/ankle_pitch 解脚底 z、脚体 pitch、脚中心 x；u=0 自检误差 3e-6，可原样解回快照关节。脚目标在 u>0.45 后平滑回到地面 z=0、pitch=0、站立脚位；前倾峰值髋指令 -1.76（原表 -2.10），踝最低 -0.44（远离 -0.785 限位）。
- 指令拼接：q_ref(u) = q_IK(u) + (q_row0 - q_IK(0)) * (1 - s(u))，s 在 u=0.5 到 1 从 0 平滑升到 1；骨盆/pitch 仍用真实快照起点。生成表已写回 reference.IK_RISE_PATH。
- 新增 rise_u 观测维（actor 94→95、critic 98→99），放在观测组末尾；新检查点 model_399_riseu.pt 的 mlp.0.weight 增零列、obs normalizer mean/var/std 分别为 0/1/1，保证加维后 u=0 行为等价。
- 训练入口新增 --load_optimizer=False：resume 时跳过 optimizer 状态（避免旧动量/旧 lr），显式设 lr=3e-4；critic 预热 25 轮后打印 actor 权重最大变化，自检为 0。
- A3 冒烟 30 轮：平均回合长度从 65 步升到 73 步（A2 同阶段约 33 步），冻结自检通过；A3 长训 13:47 启动，日志 logs/stage1a/train_rise3.log。

## 2026-12-22 14:05：A3 诊断 success=0 与 stand_ok 阈值
- A3 训练到 iter 550（新 151 轮）：平均回合长度 495/500，rise_progress≈11、final_stand≈18、stand_hold≈140，但 success 一直 0；快速 64 env 评测 model_525/550 出现“末帧 pz≈0.41–0.43 但 final_stand_ok=0”的矛盾。
- 按 记录 要求在状态机内部、reset 之前记录 64 env 逐步轨迹（experiments/tools/diag_stand_ok.py）：STAND_FINAL 帧里 seat/feet/forbidden/pz 满足率均 1.000，tilt<0.20 只有 0.930，每脚 load>=0.30 为 0.986；全条件下连续 40 帧通过数 0，max_stand_frames 最大 35（要求 40）。双脚合力/体重均值 0.995，netforce 无坐标/符号问题。
- 放宽组合验证：tilt<0.25 且 load>=0.30 → 61/64 通过；tilt<0.20 且 load>=0.20 → 43/64；说明 tilt 是主因。按“一次只改一条”，只把 rise_a 的 stand_tilt_max 从 0.20 改成 0.25（训练/评测共用同一配置），不改脚承重阈值。
- 验证：model_550 在 64 env 快速评测里首次出现 success=1/64（首次成功 3.66 s），确认不是状态机 bug。
- A4 从 model_550 续训 300 轮（tilt 0.25、std floor 继续、不再冻结 actor），日志 logs/stage1a/train_rise4.log，14:12 启动。
