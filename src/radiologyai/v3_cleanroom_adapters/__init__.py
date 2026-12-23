"""RadiologyAI v3.0 Clean-Room Backbones, MoE-LoRA & Global Taxonomy (PR #5).

Research-only interim lock (`research_only = True`) until formal regulatory clearance
per wave/module (ANVISA RDC 657/2022, FDA 510(k)/PCCP, EU MDR + AI Act).
"""

from .cleanroom_backbone_registry import (
    BackboneEntry,
    BackboneStatus,
    CleanRoomBackboneRegistry,
    build_default_v3_backbone_registry,
)
from .moe_lora_adapter_router import (
    AdapterRouteDecision,
    IsolatedLoRAAdapterSpec,
    MoELoRAAdapterRouter,
    PhysicalFamily,
)
from .multidiagnosis_taxonomy import (
    ModalityTaxonomySpec,
    RegulatoryWave,
    build_global_v3_taxonomy,
    summarize_global_taxonomy,
)
from .us_burned_in_masker import (
    BurnedInMaskReport,
    UltrasoundSectorConfig,
    mask_burned_in_regions,
)

__all__ = [
    "AdapterRouteDecision",
    "BackboneEntry",
    "BackboneStatus",
    "BurnedInMaskReport",
    "CleanRoomBackboneRegistry",
    "IsolatedLoRAAdapterSpec",
    "MoELoRAAdapterRouter",
    "ModalityTaxonomySpec",
    "PhysicalFamily",
    "RegulatoryWave",
    "UltrasoundSectorConfig",
    "build_default_v3_backbone_registry",
    "build_global_v3_taxonomy",
    "mask_burned_in_regions",
    "summarize_global_taxonomy",
]
