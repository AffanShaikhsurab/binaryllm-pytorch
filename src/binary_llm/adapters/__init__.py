"""Explicit model adapters; no remote code execution is permitted."""

from .contracts import (
    BINARY_BODY_ROLES,
    ActiveRepresentation,
    BinaryLinearFactory,
    BinaryScope,
    ModelAdapter,
    NamedActiveRepresentation,
    TensorDescriptor,
    TensorRole,
    TensorScope,
    extract_causal_logits,
)
from .linear import (
    BinaryLinear,
    BinaryLinearConfig,
    ConfiguredBinaryLinearFactory,
    Stage1GradientEstimator,
    TrainingActivationMode,
)
from .small_models import (
    PYTHIA_70M,
    SMOLLM_135M,
    LoadedSmallModel,
    LocalSmallModelRequest,
    Pythia70MAdapter,
    SmallModelRegistration,
    SmallModelUse,
    SmolLM135MAdapter,
)

__all__ = [
    "BINARY_BODY_ROLES",
    "PYTHIA_70M",
    "SMOLLM_135M",
    "ActiveRepresentation",
    "BinaryLinear",
    "BinaryLinearConfig",
    "BinaryLinearFactory",
    "BinaryScope",
    "ConfiguredBinaryLinearFactory",
    "LoadedSmallModel",
    "LocalSmallModelRequest",
    "ModelAdapter",
    "NamedActiveRepresentation",
    "Pythia70MAdapter",
    "SmallModelRegistration",
    "SmallModelUse",
    "SmolLM135MAdapter",
    "Stage1GradientEstimator",
    "TensorDescriptor",
    "TensorRole",
    "TensorScope",
    "TrainingActivationMode",
    "extract_causal_logits",
]
