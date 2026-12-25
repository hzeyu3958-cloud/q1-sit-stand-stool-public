# Archive: m399 (`model_399`) — 坐稳半链路 / 完整链路坐姿段

坐姿策略，负责完整链路的「从站立起步 → 实时坐稳 → `sit_ok` 连续 ≥15 s → go=1 交接」前半段。
完整链的起身段由 `../DP1b_iter70_2026-12-25/model_1314.pt` 接管；交接脚本见
`experiments/tools/q13_fullchain_baseline.py`（`CK399` 指向本检查点的训练机原始路径）。

## Files

- `model_399.pt` — actor/critic checkpoint（sha256 见 `model_399.sha256`）。
- `params/env.yaml`, `params/agent.yaml` — **评测时必须与权重同级保留**，否则评测脚本读不回
  训练时的参考/阈值/caps/`obs_extras`，会产生假的 0/20。
- 训练机原始路径：`logs/rsl_rl/q1_sit_stand_stool/2026-12-21_19-00-50_s1y_long/model_399.pt`
  （Y 轮从零训练，400 iter）。

## Confirmed metrics

- 阶段一坐稳验收（20 s 回合 / 15 s 目标，`scripts/evaluate_sit_stand.py`，判据未改）：
  seed 42 **20/20**、seed 123 **20/20**，中位连续坐稳 18.22 s；见 `docs/EXPERIMENTS.md`
  的「Y 轮结果」小节。
- 完整链路（m399 实时坐 → `model_1245_go` 起身，滤波口径）：到达 64/64；
  **原口径（无 5 帧滤波，`--no-support-filter`）到达仅 18/64**。
  该对比说明 go 判定对滤波口径的依赖，签字前不得只报 64/64；见 `docs/acceptance_signoff_filtered_gate.md`。
- 扰动扫描中 `stool_dx=-0.02 m`、`stool_z=+0.01 m` 两档 arrival 0/20，
  原因在 m399 坐姿段的 `dxy` 几何判据越线，而非起身策略失败（详见签字单第 8 条）。

## Notes

- 本目录权重以 `git add -f` / `.gitignore` 白名单方式入库，用于复现归档结果；
  其它训练中间检查点仍只保留在训练机，不入库。
