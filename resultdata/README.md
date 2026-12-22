# Audited Raw JSON Result Data (`resultdata`)

This directory archives all 143 raw audited JSON result files underlying *Neural Networks Are Not Isolated: Unifying Biological and Artificial Dynamic Self-Learning* (main Figs. 1–6 and Supplementary Materials Figs. S1–S13, Tables S1–S13).

## Directory Structure
- Root (`resultdata/*.json`): Bio-silicon continuum, 2D $(\tau \times \lambda)$ phase surface, dynamic continual Transformer, bounded MDL homeostasis, filopodia pruning, C1/C2 orthogonal dissociation, and cross-domain control audits.
- `llm_scale/`: Multi-scale open-weights LLM scaling (`GPT-2 124M`, `Qwen2.5-0.5B`, `Qwen2.5-1.5B`) on Apple MPS GPU.
- `wetlab_causal/`: In vivo inhibitory optogenetics (`Guo et al., Nature 2017`, 105 sessions, 20 mice) and longitudinal two-photon dendritic spine remodeling (`Zhou et al., Nature Communications 2020`).
- `cs_to_bio/`: Leak-free double-disjoint cortical interference, finite-dimensional spherical Gamma moment law ($q = 1, 2, 4$), online BCI compression, and external replications (`Stringer 2019` 2P V1, `Kay 2008` human fMRI).
- `p0_reviewer2/`: Anatomical specificity & dynamic task-state rank coupling, strict equal-wall-clock (`0.14 s`) real hardware phase transition, Axiom 1 Shore–Johnson uniqueness falsification, and SHA-256-frozen blind prospective critical-rank prediction (`SHA-256 = 4a10efabe787203b8bfedc90d7e0b72b71727ff4e4bdec07a74ef63921a29c83`).
- `science_reviewer_defense/`: Cross-species connectome null models, 4,000-draw tract dropout controls, and living mouse cortex 10-ms RS–FS feedback timing.

## Integrity Verification
Run `shasum -a 256 -c MANIFEST_SHA256.txt` inside `resultdata/` to verify all 143 JSON files.
