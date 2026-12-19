# Collective Self-Learning (MetaPhase)

Unified core codebase and audited experimental archives for:

> **Biological and Artificial Neural Networks Are Not Alone: Collective Self-Learning Does Better**

## Overview

This repository implements **Collective Self-Learning**, an entropy-regularized variational free-energy framework unifying biological synaptic plasticity and artificial gradient-based learning across physical delay ($\tau$) and wiring/metabolic cost ($\lambda$) substrates.

## Repository Structure

```text
├── src/
│   ├── core/            # Unified framework (modules, coordinator, substrates, plasticity, environments, models)
│   ├── experiments/     # Canonical experiments backing Results 1–5 (Theorems 1–8, Proposition 6, Corollary 5)
│   └── audits/          # Independent statistical & permanent slot-ID lifecycle verification scripts
├── results_v3/          # Audited JSON experimental archives
├── tests/               # Unit and regression tests
└── REPRODUCIBILITY.md   # Detailed reproduction guide
```

## Quick Start

```bash
# Run unit & regression tests
pytest tests/

# Verify permanent slot-ID lifecycle audit (Theorem 8 + filopodia pruning)
python3 -m src.audits.audit_lifecycle_ids
```

## Public Biological Datasets

Biological validation uses publicly available datasets (not redistributed in this repository; see `REPRODUCIBILITY.md`):
- **Macaque $29\times 29$ cortical connectome**: Markov et al., *Cerebral Cortex* **24**, 17–36 (2014).
- ***C. elegans* 277-neuron connectome**: Cook et al., *Nature* **571**, 63–71 (2019).
- **Living mouse Neuropixels (39 sessions, 10 mice)**: Steinmetz et al., *Nature* **576**, 266–273 (2019).

## License

Released for academic and research reproducibility.
