# 关键检查点与已确认指标

> 中间检查点、原始日志、逐帧 CSV/JSON **不在 git 里**，保存在训练机
> `/root/q1-training/q1-sit-stand-stool/`（下表中路径相对该目录）。
> **例外**：完整链路复现所需的 `model_1314.pt`（起身）与 `model_399.pt`（坐姿 `s1y_long`）
> 已连同 `params/env.yaml` 入库到 `archive/`，详见首页 README。
> 评测请用原始路径（同级必须有 `params/env.yaml`）；表中“20 回合确认”均为 seed 123、20 s 回合 / 15 s 目标、`--no-frame-log`。
> 6 回合快速筛选为 seed 42，存在 ±1–2 回合噪声，仅用于筛选。

| 版本 | 检查点（相对 `logs/rsl_rl/q1_sit_stand_stool/`） | 阶段 | 已确认指标 |
|---|---|---|---|
| L2 | `2026-12-17_14-49-41_s1c_t05_L2_e1_commit06_BC_250/model_814.pt` | 15 s 回合早期基线 | 中位 ≈2.0 s，0 通过 |
| F2 | `2026-12-18_21-16-33_s1f_t04_F2_l2_refz267_long15_w6_/model_1113.pt` | 参考高度修正 0.267 后 | 3 回合中位 2.42 s、最长 2.54 s；物理已连续坐 ~15.6 s |
| G2 | `2026-12-18_22-48-41_s1g_t04_G2_f2_def04_w3_long_drif/model_1412.pt` | 首次出现通过回合 | 有回合 16.5–16.8 s 通过；10 回合复评 1/10（其余落座冲击） |
| H best | `2026-12-19_06-40-26_s1h_t09_L1_best_ft_feet/model_1760.pt` | 落座冲击修复 | 10 回合 0/10 通过，但 10/10 坐稳 ≥1 s，中位 10.38 s、最长 11.38 s（全 tilt，骨盆后滑撞 dxy 0.10） |
| J2 | `2026-12-19_22-21-23_s1j_t04_J2_hbest_xymargin_w2_150/model_1909.pt` | `seat_xy_margin` | 5 回合：3/5 跑满 20 s，中位 11.82 s、最长 14.0 s |
| **M3** | `2026-12-20_03-17-07_s1m_t05_M3_j2_x03_band_arms_lr_1/model_2008.pt` | 承重带 + 对称手臂 + 测量修复（中间点） | 5 回合 4 通过；**20 回合 seed123：8/20（40%），中位 16.38 s、最长 18.42 s**；失败 9×tilt(18.3–19.8 s) + 2 末段 + 1 末帧。同次 final 仅 1/5 |
| **O3** | `2026-12-20_14-50-25_s1o_t05_O3_m3_slipyaw_footkeep_1/model_2157.pt` | 滑移/偏航/脚位置惩罚（不改参考） | 6 回合 4/6；**20 回合 seed123：10/20（50%），中位 17.63 s、最长 18.54 s**；7 tilt + 2 torso + 1 final_continuous |
| **P2 mid** | `2026-12-20_16-41-22_s1p_t04_P2_o3_slipyaw_strong_150/model_2160.pt` | P1 配方 + 更强滑移偏航（中间点） | 6 回合：5/6 通过、6/6 达 15 s，中位 18.09、最长 18.54（同点复测 3/6、4/6，说明是幸运尾部）；**20 回合 seed123：9/20（45%），中位 17.22、最长 18.10** |
| **R1 mid** | `2026-12-21_13-11-49_s1r_t01_lam100ref_150/model_2280.pt` | 实测对称参考（λ=1）续训 150 轮（中间点） | 6 回合 5/6，中位 17.63、最长 17.78；**20 回合 seed123：10/20（50%），中位 17.32、最长 17.82**；**0 次 tilt**；失败：`final_continuous` 7 + forbidden 2 + not_seated 1。8 回合逐帧：末段脚离地 → 右手腕碰凳面（`forbidden_torso`） |
| T | 见 `logs/stage1t/best.json`、`logs/stage1t/progress.log` | 从零线（γ 0.995 / 30 s / obs_extras / wrist clearance） | **S1_150 闸门未过（15:07 停止）**：150 轮终评 0/6、确认 0/20（seed123），全部 ~0.76 s 左肩 roll 软限位终止（home 0.180 / 软下限 0.057）；分段计划 150→400→1000→2000 未继续 |
| **U warm** | `2026-12-21_15-21-13_s1u_U0_warm/model_399.pt` | 从零 warm 配方 400 轮（核心正项+安全罚，`joint_soft_margin` −1.0，`arm_action_scale` 0.10） | 6 回合（修复后评测）0/6，`long_sit_max` 中位 0.46 s、最长 0.5 s（4×tilt、1×forbidden_leg、1×no_continuous_sit_1s）；训练侧回报 +92→+466、回合长 6 s，已在学但未稳 |
| **V** | `2026-12-21_16-07-31_s1v_W600_warm/model_550.pt`（best）、`model_598.pt`（末点） | warm 续训 200 轮（旧参考 z=0.267） | `model_598` 0/6、中位 0.0 s（6/6 撞腿，1.66–1.88 s）；`model_550` 0/6、中位 0.48 s（5 tilt + 1 撞腿）→ 停在 0.5 s 局部最优，W800 手动停 |
| **W** | 见 `logs/stage1w/best.json`、`logs/stage1w/progress.log` | warm + IK 一致坐姿参考（z 0.3125 / hip −1.2285 / knee 1.2271 / ankle −0.0873）+ `ik_down_path` 下降表 + `leg_seat_clearance`/`wrist_seat_clearance` −1.0 | **进行中**（16:48 起；150 轮/段×4 → FULL F1/F2/F3 → 20 ep seed123） |

## 复评命令模板

```bash
PY=/root/miniconda3/envs/q1-train/bin/python
cd /root/q1-training/q1-sit-stand-stool
$PY -u scripts/evaluate_sit_stand.py \
  --checkpoint logs/rsl_rl/q1_sit_stand_stool/<run_dir>/model_xxxx.pt \
  --stage sit --episodes 20 --seed 123 \
  --episode-length-s 20.0 --long-target-s 15.0 \
  --render false --no-frame-log --out-dir eval_outputs/<tag>_s123
```

- 需要逐帧分析时去掉 `--no-frame-log`（输出 `frame_logs/epXX.jsonl` 与 `failures/*.npz`）。
- 渲染视频：`--episodes 1 --seed 42 --render true`（320×240，50 fps）。
- 结果汇总在 `<out-dir>/eval_results.json`（含 `evaluation_config` 实际生效参数、`episodes_detail` 每回合明细）。
- Wilson 95% 区间参考：8/20 = [22%, 61%]，10/20 = [30%, 70%]；要在统计上证明 ≥90% 约需 30 回合，≥95% 约 59 回合。
