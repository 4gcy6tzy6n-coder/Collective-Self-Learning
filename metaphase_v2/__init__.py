"""MetaPhase 2.0: Everything Can Self-Learn — Collective Multi-Timescale Self-Learning System."""

from metaphase_v2.protocol import (
    MODULE_NAMES,
    AdaptiveModuleBase,
    ModuleSnapshot,
    SystemUtilitySpec,
    compute_pairwise_synergy,
    compute_shapley_values,
    compute_system_utility,
)

__all__ = [
    "MODULE_NAMES",
    "AdaptiveModuleBase",
    "ModuleSnapshot",
    "SystemUtilitySpec",
    "compute_pairwise_synergy",
    "compute_shapley_values",
    "compute_system_utility",
]
