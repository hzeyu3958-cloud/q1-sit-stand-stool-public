# Archive: DP1b iter70 (`model_1314`) — 2026-12-25

Selected rise policy after filtered-gate + disturbance sweep.

## Files

- `model_1314.pt` — actor/critic checkpoint (sha256 in `model_1314.sha256`,
  `04508191755a7d96b7669dd3edc439e784a6e7db27dd7c9f9f4985cd56cf02ae`, verified against
  the training machine archive; versioned via the `!archive/**/*.pt` whitelist in `.gitignore`).
- `params/env.yaml` — **required** alongside the checkpoint (single-`.pt` copies
  previously produced invalid 0/20 results because the env/reward/threshold
  config was missing).
- `params/agent.yaml`, `params/std_floor.json`, `params/restore_info.json` —
  training algorithm, std floor / actor normalizer freeze record, resume provenance.
- `results/` — evaluation JSONs:
  - `q13_DP1b_iter70_s7_n128.json`: seed7, 128 episodes, filtered gate → 128/128.
  - `q13_DP1b_iter70_s42_n20.json` / `..._s123_n20.json`: acceptance seeds → 20/20 each.
  - `..._UNFILTERED.json`: original (no 5-frame filter) gate → seed42 18/20, seed123 20/20.
    **The causal 5-frame majority filter is NOT signed off yet; quote 18/20 (seed42, raw gate)
    together with the 20/20 filtered numbers and the limitations in the signoff doc.**
  - `q13_DP1b_iter70_s5_n64_succverify.json`: success verification
    (final stand_ok 62/64, left seat 64/64, post-go longest stand_ok min 1.22 s /
    median 1.87 s / max 6.96 s; hold requirement 0.8 s).
  - `q13_disturb_sweep.json`: disturbance sweep iter60 vs iter70 (20 eps/row, seed5).

## Selection rationale

- DP1b trained from `model_1245_go.pt` with actor obs normalizer permanently
  frozen (`--freeze_actor_obs_normalizer=True`); actor normalizer mean/std/count
  stayed bitwise identical to `model_1245_go` through iter100.
- Disturbance sweep (filtered seq15 full-chain, 20 eps/row):
  - Both models: `stool_dx=-0.02 m` and `stool_z=+0.01 m` give arrival 0/20
    (m399 sitting phase fails before handoff, not a rise-policy failure).
  - Valid (arrival>0) rows: iter70 mean pass rate 95.4% vs iter60 94.6%;
    rows below 16/20: iter70 1 (lag10 4/20), iter60 2 (stool_z-1cm 8/20, lag10 11/20).
  - Residual risk: iter70 is weaker at high fixed lag (lag9 17/20, lag10 4/20).

## Notes

- Nominal evaluation in `q13_fullchain_baseline.py` zeroes stool offsets,
  robot initial offsets and seated/stand noise, but seat friction remains
  randomized 0.5–0.8 and actuator lag remains stochastic unless fixed; 100%
  means nominal/准标称 only, not disturbance robustness.
- Loading: use the full run directory or this archive directory with both
  `model_1314.pt` and `params/env.yaml` present (e.g.
  `experiments/tools/q13_fullchain_baseline.py --rise-ckpt <path>/model_1314.pt`).
  The full chain also needs the sitting policy in `../m399_sit_2026-12-21/`;
  full criteria, raw-vs-filtered comparison and limitations are in
  `docs/acceptance_signoff_filtered_gate.md`.
