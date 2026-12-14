"""Frozen verifier, ROAR restoration, and reliability-gated fusion."""

from .arcface import ArcMarginProduct, FinetuneModel
from .edgeface import (
    DEFAULT_EDGEFACE_VARIANT,
    EdgeFaceVerifier,
    load_edgeface_backbone,
)
from .roar import (
    MaskGuidedRestorer,
    MaskPredictor,
    PairOutput,
    PatchDiscriminator,
    ReliabilityHead,
    RestorationOutput,
    ROARConfig,
    ROARPipeline,
)

__all__ = [
    "DEFAULT_EDGEFACE_VARIANT",
    "ArcMarginProduct",
    "EdgeFaceVerifier",
    "FinetuneModel",
    "MaskGuidedRestorer",
    "MaskPredictor",
    "PairOutput",
    "PatchDiscriminator",
    "ROARConfig",
    "ROARPipeline",
    "ReliabilityHead",
    "RestorationOutput",
    "load_edgeface_backbone",
]
