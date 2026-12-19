# Collective Self-Learning (MetaPhase)

Core codebase and audited experimental archives for:

> **Biological and Artificial Neural Networks Are Not Alone: Collective Self-Learning Does Better**

## Overview

This repository implements **Collective Self-Learning** (`MetaPhase 1.0–3.0`), an entropy-regularized variational free-energy framework unifying biological synaptic plasticity and artificial gradient-based learning across physical delay ($\tau$) and wiring/metabolic cost ($\lambda$) substrates.

The theoretical and empirical pipeline covers:
1. **Representational Capacity & Orthogonal Gating (Theorems 1–2)**: Fixed-parameter ($3.89\,\text{M}$) effective-rank intervention ($r_{\text{eff}}: 7.0 \to 147.8$, $R^2=0.945$) and symmetric $2\times 2$ C1/C2 causal double-dissociation (optimizer decoupling vs. conflict-triggered E/I gating, TOST $P=0.0145$).
2. **Physical Substrate Phase Boundary & Super-Envelope Synergy (Theorems 3–4)**: 1D bio–silicon continuum (440 runs, $-68.6\%$ physical cost vs. BP), decoupled 6-point pure-delay/pure-cost monotonicity ($\rho=1.000$, $P=0.00278$), and 2D $(\tau\times\lambda)$ super-envelope gains over the pointwise pure-paradigm oracle ($11/16$ cells, $+0.0181$, $P=0.000519$; zero-refit cross-grid transfer $15/16$, $R^2=0.9777$).
3. **Counterfactual Virtual-Spine Allocation (Proposition 6)**: Cooldown-free dynamic Transformer adapters with exact coupled-initialization trajectory identity ($\max|\Delta\text{logit}|=0.0$, $24/24$ streams, $-82.1\%$ routing evaluations) and structural creation costs ($\beta=0.25$) outperforming `Fixed-12` on strictly disjoint unknown-$K$ partitions ($+0.42\,$pp, $P=0.0282$) at $-60.1\%$ routing evaluations, $-29.1\%$ live PyTorch persistent memory, and $-25.2\%$ latency.
4. **Deterministic Capacity Ceiling, Hardware Bifurcation & Filopodia Pruning (Theorems 7–8)**: Zero-cap 600-segment homeostasis ($M^*=9$, $3.25$ active slots), real Apple CPU vs. Apple MPS GPU dispatch bifurcation ($9.09\times$ slope), and selective filopodia pruning halving functional-complexity MAE ($-57.9\%$, $P=0.0093$) while increasing cumulative exploration ($P=0.0199$) at zero accuracy loss ($\Delta=-0.0012\,$pp).
5. **Cross-Species Connectomes & Living Mouse Cortex (Corollary 5)**: Macaque $29\times 29$ cortical connectome reciprocity decay ($P=0.0002$), 277-neuron *C. elegans* chemical connectome ($P=7.0\times 10^{-5}$), and 39 living mouse Neuropixels sessions (10 mice, 33,958 neurons: zero-leakage utility $10/10$ vs. BP, post-error suppression DiD $P=0.0125$, covariate-adjusted 10-ms cortical coupling $P=0.0156$).

## Repository Structure

```text
├── metaphase/          # MetaPhase 1.0 core modules, multi-module self-learning & baselines
├── metaphase_v2/       # MetaPhase 2.0 orthogonal interference & factorial interventions
├── metaphase_v3/       # MetaPhase 3.0 bio-silicon phase boundary, virtual-spine Transformers,
│                       #   hardware timing, filopodia pruning & biological connectome/cortex audits
├── results_v3/         # Audited JSON archives for all primary and control experiments
├── tests/              # Unit & regression tests (including permanent slot-ID pruning checks)
└── REPRODUCIBILITY.md  # Detailed experiment reproduction guide
```

## Quick Start

```bash
# Run regression & unit tests
pytest tests/

# Verify permanent slot-ID lifecycle audit (Theorem 8 + filopodia pruning)
python3 metaphase_v3/audit_lifecycle_ids.py
```

## Public Biological Datasets

Biological validation uses publicly available datasets (not redistributed in this repository; see `REPRODUCIBILITY.md`):
- **Macaque $29\times 29$ cortical connectome**: Markov et al., *Cerebral Cortex* **24**, 17–36 (2014).
- ***C. elegans* 277-neuron connectome**: Cook et al., *Nature* **571**, 63–71 (2019).
- **Living mouse Neuropixels (39 sessions, 10 mice)**: Steinmetz et al., *Nature* **576**, 266–273 (2019).

## License

Released for academic and research reproducibility.
