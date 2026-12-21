# experiments/ — 优化驱动、分析工具与计划任务包装

这些脚本都是**在各轮实验过程中直接写死在 `D:\WSL\` 下的驱动脚本**，原样归档（路径常量仍指向 `/root/q1-training/q1-sit-stand-stool` 与 `/mnt/d/WSL/...`）。
它们记录了“每一轮训练的是什么配方、从哪个检查点出发、筛选口径是什么”。轮次总表与结论见 `../docs/EXPERIMENTS.md`。

## optimizers/ — 各轮自动优化驱动

| 文件 | 轮次 | 说明 |
|---|---|---|
| `overnight_opt.py`, `overnight_hold.py` | 前置（12-16~17） | 最早的夜间自动微调驱动（小 std / 低 lr + 奖励塑形） |
| `stage1_opt.py`, `stage1b_opt.py`, `stage1c_opt.py` | A / B / C（12-17） | 后仰与卸载惩罚、γ 扫描、长训练 200–300 轮 |
| `stage1d_opt.py` … `stage1g_opt.py` | D / E / F / G（12-18） | 长时保持奖励 → 漂移抑制 → 参考高度 0.33→0.267 → 承重目标 0.40（首次通过回合） |
| `stage1h_opt.py`, `stage1i_opt.py` | H / I（12-19） | 落座冲击修复；双拳撑凳对照（放弃） |
| `stage1j_opt.py` … `stage1m_opt.py` | J / K / L / M（12-19~20） | 位置余量 → 重算 IK（崩）→ 传感器修复 → M3（40%） |
| `stage1n_opt.py`, `stage1o_opt.py` | N / O（12-20） | 侧向参考（崩）→ 仅加惩罚 O3（50%） |
| `stage1p_opt.py`, `stage1q_opt.py` | P / Q（12-20） | floor 0.18 等（P 轮）；floor 0.22/0.24 + long 20（Q 轮中途停） |
| `stage1r_lambda_trial.py` | R（12-21） | λ=1 新参考续训 150 轮（tilt 清零，50% 打平） |
| `stage1s_chain_trial.py` | S（12-21） | 从 R1 续训；启动 1 分钟后因转从零线而停止 |
| `stage1t_scratch.py` | **T（12-21，当前）** | **从零训练线**驱动：分段 150/400/1000/2000 轮 + 里程碑筛选 + 停止线 + 终评 seed123 |
| `stage1x_explore.py` | 辅助 | 12-19 早上的低噪声探索脚本 |

> 注意：i–q 的脚本由 p 脚本复制改名而来，文件头 docstring 可能还是旧文案；**真实配方以脚本末尾的 trial 字典/overrides 为准**。

## tools/ — 诊断、评测与探针

| 文件 | 用途 |
|---|---|
| `bench_eval.py` | 同口径批量评测（bench 当前最佳 / 多个检查点对比） |
| `confirm_r1_vs_p.py` | 20 回合 seed123 独立确认对比（P2 vs R1） |
| `lambda_scan_driver.py` | λ 扫描：参考在旧 IK↔实测对称之间混合（λ=0/0.5/1）各 6 回合，测 10–16 s 俯仰下降速率 |
| `analyze_q_diag.py` | 读取带 `frame_logs` 的评估，分析失败回合末段（被动崩溃 vs 主动泄力） |
| `analyze_tip.py` | 后仰/倾倒阶段逐帧分析 |
| `inspect_frames.py`, `inspect_cfg.py`, `inspect_env_keys.py` | 帧日志 / 配置 / env.yaml 字段查看 |
| `scan_seated_pose.py` | 坐姿 IK 扫描（生成坐姿参考候选） |
| `calib_probe.py`, `probe_force.py`, `probe_q1.py`, `probe_q1_geoms.py`, `geom_probe.txt` | 模型几何 / 足底力 / 接触探针 |
| `show_stage1b.py`, `verify_outputs.py`, `check_gpu.py` | 小工具 |

## schedulers/ — Windows 计划任务包装（历史存档）

`run_stage1*.sh` / `run_stage1*_task.bat` / `run_*.bat` 是各轮挂在 Windows 计划任务上的拉活脚本
（每 15 分钟检查一次、PID 判重、到点跳过）。**它们是 `D:\WSL\` 路径下的历史产物，仅作溯源参考**；
2026-12-21 起计划任务 `Q1SitStandStage1p/q` 等均已停用，当前训练由前台/后台任务直接驱动（`stage1t_scratch.py`）。
