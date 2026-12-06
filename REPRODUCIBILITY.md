# Reproducibility Guide for MetaPhase ("Selflearning can do better")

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
