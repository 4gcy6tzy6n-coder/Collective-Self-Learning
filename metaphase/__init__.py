"""MetaPhase: Unified Metabolically-Constrained Multi-Timescale Self-Organizing AI Framework."""

from metaphase.operators import (
    CompilableActivation,
    CompilableNorm,
    GatedDiagonalSSM,
    GeometricLocalKernel,
    GlobalAttentionOp,
    IdentityOp,
    LearnableCrossLayerRouter,
    OnlineFastWeightTTT,
    RMSNorm,
    UniversalOperatorBank,
)
from metaphase.models import (
    FixedCNN2D,
    MLPMixer,
    MetaPhaseNet,
    MetaPhaseRLAgent,
    RecurrentRL_GRU,
    RecurrentRL_LSTM,
    StaticPolicyRL,
)
from metaphase.trainer import adiabatic_schedule, focal_anti_hijack_ce

__all__ = [
    "RMSNorm",
    "CompilableActivation",
    "CompilableNorm",
    "LearnableCrossLayerRouter",
    "GeometricLocalKernel",
    "GatedDiagonalSSM",
    "OnlineFastWeightTTT",
    "GlobalAttentionOp",
    "IdentityOp",
    "UniversalOperatorBank",
    "MetaPhaseNet",
    "FixedCNN2D",
    "MLPMixer",
    "MetaPhaseRLAgent",
    "StaticPolicyRL",
    "RecurrentRL_GRU",
    "RecurrentRL_LSTM",
    "focal_anti_hijack_ce",
    "adiabatic_schedule",
]
