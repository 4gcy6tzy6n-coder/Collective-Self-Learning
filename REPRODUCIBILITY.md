# Reproducibility Guide for MetaPhase ("Self-learning can do better")

## 1. Core Architecture & Operator Substrate
- `metaphase/operators.py`: Unified primitive implementations (`GeometricLocalKernel`, `GatedDiagonalSSM`, `OnlineFastWeightTTT`, `GlobalAttentionOp`, `IdentityOp`, optional `MultiScaleSpatialOp` via `include_multiscale=True`, `CompilableActivation`, `CompilableNorm`, and `UniversalOperatorBank`).
- `metaphase/models.py`: `MetaPhaseLayer`, `LearnableCrossLayerRouter`, `MetaPhaseNet`, two-timescale discrete sampling, and `compile_full()` hard structural crystallization.

## 2. Experimental Suites & Seeds
- `metaphase/science_p0_suite.py`: Main phase diagrams (`E1`), combinatorial enumeration (`E2`), NAS equal-budget comparison (`E3`), timescale interventions (`E4`), RTX 4090 NVML energy calibration (`E5`), and finite-temperature/hysteresis sweeps (`E6`).
- `metaphase/science_p1_suite.py`: Multi-resolution 2D Gray-Scott PDE (`E7`), long-context Python code LM (`E8A`), capacity-scaling MQAR (`E8B`), and exact Theorem 3 autograd verification (`verify_theorem3_and_e5.py`).
- `metaphase/science_r2_suite.py`: Round-2 RTX 4080 SUPER suites (`R2-2` length extrapolation, `R2-3` TheoryFairNAS, `R2-4` 60-step probe, `R2-5` 32x32 PDE Pareto, `R2-6` multi-scale thermodynamics & RTX 4090 -> RTX 4080 SUPER cross-hardware transfer).
- `metaphase/science_r3_suite.py` & `metaphase/science_r3_fast_finish.py`:
  - `E9` (`e9_traj`): 8 regimes x 2 seeds `{42, 101}` = 16 trials (`8` local/penalized, `6` non-local induction, `2` cost-balanced wave) against finite-budget $H=480$ reference horizon; strictly frozen `Raw`, `CurveExtrap`, `CurveGradJoint`, `AdaptiveConv`.
  - `E10` (`e10_cache` + `e10_search`): 3 seeds `{42, 101, 202}` across `2L (16)`, `3L (64)`, `4L (256)` on idle RTX 4080 SUPER with explicit search vs. calibration energy/time tracking.
  - `E11` (`e11_control` + `e11_pde`): 6-op expanded bank (`include_multiscale=True`) vs. same-round `UNet2D` / `FNO2D` on 32x32 Gray-Scott PDE (seeds `{42, 101}`) plus non-spatial MQAR $N=48$ selectivity control (`{42, 101}`).
  - `E12` (`e12_fresh_r22` + `e12_fresh_nas`): Independent unseen seeds `{777, 888, 999}` using exact frozen calibrations from original runs without refitting.

## 3. Archived Raw JSON Logs (`results_gpu/`)
- `results_gpu/gpu_results.json`, `results_gpu/science_p0_results.json`, `results_gpu/science_p1_results.json`
- `results_gpu/science_r2_results.json`, `results_gpu/r2_1_theory_and_e5_audit.json`
- `results_gpu/science_r3_results.json` (`0` NaN/Inf across all five Round-3 modules), alongside per-experiment outputs `r3_e9_traj.json`, `r3_e10_search.json`, `r3_e11_pde.json`, `e11_control.json`, `r3_e12_r22.json`, `r3_e12_nas.json`.

## 4. Figure & Manuscript Regeneration
```bash
# Quick CPU/MPS verification (smoke mode)
python3 -u metaphase/science_r3_suite.py --mode all --smoke-test

# Full Round-3 GPU suite & zero-NaN merge
python3 -u metaphase/science_r3_suite.py --mode all

# Regenerate vector PDF figures into figures/ (override via METAPHASE_FIG_DIR)
python3 -u metaphase/plots_science_pdf.py --fig4-only --r3 results_gpu/science_r3_results.json
python3 -u metaphase/plots_r2_pdf.py
python3 -u metaphase/plots_r3_pdf.py results_gpu/science_r3_results.json figures/figS19.pdf
```

## 5. MetaPhase 2.0 and 3.0 evidence (2026-12-17)

Use the following archived outputs for the current conclusions. Local manuscripts and PNG figures are ignored by Git.

| Test | Files and comparison |
|---|---|
| H1–H5 | `results_v2_r2/*_controls8.json` and `*_summary.json`. H1 compares multi_timescale with independent, H4 uses counterfactual, H5 uses global_reward and net utility. H3 uses R2 enum64 except `results_v2/burgers_enum64.json`. |
| H6 | `results_v2_h6/h6_mqar_full64_merged.json` supersedes the restricted search. Use `--full-64` for new runs. Width 64 has aggregate entries with per-seed runs in `results_v2_r2/mqar_enum64.json`. Test-selected maxima describe the search space. |
| H7 and H9 | `results_v3/phase_diagram_h7.json` and `lifelong_arena_h9.json`. Compare fixed-rule winners per grid cell separately from whole-trajectory utility. Costs are proxies. |
| H8 | `results_v3/h8_ei_gating_merged.json` matches the three rebuttal files. Five seeds per width (42, 101, 202, 303, 404), 260 steps. The earlier untagged per-width runs use a different protocol. |
| H8 extension | `results_v3/h8_highpower_15seeds.json` already includes those five seeds plus ten more at widths 64 and 128 for 010100 and 111111 only. Do not append the original five again. |
| H10 | `results_v3/h10_bio_alignment.json` contains paired simulated profiles. The five-point reference, cost gradient and distance kernels are defined in `metaphase_v3/exp_h10_bio_alignment.py`. |

For H8 compute each seed's interaction as U(010100) − U(010000) − U(000100) + U(000000). Compare MP3 minus MP2 within seed. Width 64 has small discrepancies in the three inactive controls. Use two-sided paired t tests and 95% t intervals, with Holm adjustments separately across three interactions and six utility comparisons. Recompute two-sided Wilcoxon tests from paired values. The extension JSON stores one-sided Wilcoxon results. These analyses are exploratory because expansion followed initial inspection.

Regenerate the figures from the repository root without retraining.

```bash
python3 metaphase_v2/plot_h6_scaling.py --input results_v2_h6/h6_mqar_full64_merged.json
python3 metaphase_v3/plot_v3.py
python3 metaphase_v3/plot_h8.py --input results_v3/h8_ei_gating_merged.json --extension results_v3/h8_highpower_15seeds.json
python3 metaphase_v3/plot_h10.py
```

## 6. December 18 experiments

Run from the repository root with the existing NumPy, SciPy and plotting environment. These commands read archived results and regenerate figures without training.

```bash
python3 metaphase_v3/check_dec18_results.py
python3 -m metaphase_v3.plot_h8_factorial
python3 -m metaphase_v2.plot_crossdomain_scaling
python3 -m metaphase_v3.plot_delayed_control_bridge
python3 -m metaphase_v3.plot_h10_priorfree
```

- B1 uses `results_v3/h8_factorial_prereg.json`. The three shared controls cancel in within-seed interaction differences. Test F11 minus F00, F11 relative to zero and F11 minus F10 minus F01 plus F00 separately. The structural gradient threshold requires a separate optimizer. The file name alone cannot establish preregistration.
- B2 uses `results_v2/crossdomain_scaling_5scales_merged.json`. Each task and width has five seeds and 240 steps. Only the validation-selected single-module winner is retained. Keep B1 (260 steps) separate.
- For `delayed_control_bridge.json` and `delayed_control_expanded.json` in `results_v3/`, average delay points within seed. Holm correction covers five silicon-utility contrasts per primary environment. T2 and separate RMSE comparisons are unadjusted. The plotted steering trace is an illustrative simulation.
- In `results_v3/h10_priorfree.json` and `h10_taskdriven_priorfree.json`, nonnegative slopes score zero and both wiring and activity penalties vary. The MPS run in `silicon_hw_calibration.json` times 80 steps after 10 warmups per rule and width. Relative latency divides by the matching frozen step time.
