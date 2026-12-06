# MetaPhase: A Metabolically-Constrained Multi-Timescale Self-Organizing AI Framework

**MetaPhase** unifies Convolutional Networks (CNN), State-Space Models (SSM), Test-Time Training fast weights (TTT / Delta-Rule), Transformers (Attention), Graph Neural Networks (GNN), and Reward-Modulated Reinforcement Learning (RL) as **thermodynamic phases of a single metabolically-constrained, multi-timescale self-organizing dynamical system**.

---

## Core Theoretical Framework (Four Laws)

1. **Law 1 — Primal–Dual Operator Unification (`metaphase/operators.py`)**:
   Every major neural sequence/spatial mixer is spanned by a single 5-primitive operator bank:
   - `GeometricLocalKernel`: localized spatial/temporal/graph mixing ($O(N)$ — CNN / 1D Conv / GNN).
   - `GatedDiagonalSSM`: chunked exponential-decay state-space recurrence ($O(N)$ — Mamba/LRU-style).
   - `OnlineFastWeightTTT`: primal Delta-Rule test-time self-learning fast weights ($O(N)$).
   - `GlobalAttentionOp`: dual RKHS non-parametric content attention ($O(N^2)$).
   - `IdentityOp`: metabolic depth-pruning bypass ($O(1)$).
2. **Law 2 — Architecture Phase Transition Law**:
   Minimizing the variational free energy $\mathcal{F}(\text{op}; \rho, \lambda) = \mathcal{L}(\text{op}; \rho) + \lambda\,\mathcal{C}(\text{op})$ under non-local associative demand $\rho$ and metabolic cost $\lambda$ produces sharp, analytically predictable phase boundaries between Local Kernel, SSM, Fast-Weight TTT, and Global Attention.
3. **Law 3 — Plasticity-to-Crystallization Law**:
   Stage-1 fluid exploration discovers optimal operators, activations (`GELU/SiLU/ReLU/Tanh/Identity`), normalizations (`RMSNorm/LayerNorm/DynamicTanh/Identity`), and cross-layer routing; `compile_full()` physically prunes all losing branches to Top-1 discrete structures, eliminating meta-flexibility latency tax.
4. **Law 4 — Adiabatic Timescale Separation & Anti-Hijacking**:
   `focal_anti_hijack_ce` and `adiabatic_schedule` prevent fast-converging local patterns from hijacking structural gradients and prematurely pruning slow-emerging long-range circuits (e.g., induction heads).

---

## Repository Structure

- [`metaphase/`](metaphase/): Unified production package
  - [`operators.py`](metaphase/operators.py): 5-primitive operator bank (+ optional `MultiScaleSpatialOp`), `CompilableActivation`, `CompilableNorm`, `LearnableCrossLayerRouter`
  - [`models.py`](metaphase/models.py): `MetaPhaseNet`, `FixedCNN2D`, `MLPMixer`, `MetaPhaseRLAgent`, `StaticPolicyRL`, `RecurrentRL_GRU`, `RecurrentRL_LSTM`
  - [`trainer.py`](metaphase/trainer.py): `focal_anti_hijack_ce`, `adiabatic_schedule`, synchronized latency profiler, multi-seed statistics
  - [`datasets.py`](metaphase/datasets.py): 7-benchmark multi-domain suite (FashionMNIST, Python stdlib Code LM, Hybrid MQAR, 1D Burgers PDE, NetworkX Scale-Free/Small-World Graphs, Non-Stationary Contextual & Gymnasium CartPole RL)
  - [`run_suite.py`](metaphase/run_suite.py): Master multi-seed experiment runner
  - Science experiment & audit suites: `science_p0_suite.py`, `science_p1_suite.py`, `science_r2_suite.py`, `science_r3_suite.py`, `science_r3_fast_finish.py`, `verify_theorem3_and_e5.py`, `compute_rigorous_stats.py`
  - [`plots.py`](metaphase/plots.py) & PDF figure builders (`plots_science_pdf.py`, `plots_supp_pdf.py`, `plots_r2_pdf.py`, `plots_r3_pdf.py`): Publication-grade figures
- [`tests/test_metaphase.py`](tests/test_metaphase.py): Causality, gradient flow, compilation pruning, and dataset unit tests
- [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md): End-to-end experiment suites, seeds, and figure regeneration commands

---

## Quickstart

```bash
# 1. Verify strict causality, compilation pruning, and all 7 domain loaders
python3 tests/test_metaphase.py

# 2. Run the full 7-benchmark multi-seed suite (saves incremental JSON to results_metaphase/)
python3 -u metaphase/run_suite.py

# 3. Generate all 6 Science-grade figures
python3 metaphase/plots.py
```
