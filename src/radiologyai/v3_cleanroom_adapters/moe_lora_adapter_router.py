"""Foundation-First + Isolated LoRA / MoE-LoRA adapter router (Roadmap v3.0 §3.1).

Prevents catastrophic forgetting across diagnostic waves by keeping shared physical
foundation encoders strictly frozen (`freeze_backbone=True`) and isolating per-task
LoRA weights under strict offline load semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class PhysicalFamily(StrEnum):
    """Physical imaging family sharing a single frozen foundation encoder."""

    FAMILY_2D = "2D"
    FAMILY_3D = "3D"
    FAMILY_2D_TEMPORAL = "2D+T"
    FAMILY_HYBRID_PET_CT = "PET+CT"


@dataclass(frozen=True)
class IsolatedLoRAAdapterSpec:
    """Configuration for a task-isolated LoRA adapter over a frozen backbone."""

    adapter_id: str
    backbone_id: str
    physical_family: PhysicalFamily
    modality: str
    target_conditions: tuple[str, ...]
    lora_rank: int
    lora_alpha: int
    freeze_backbone: bool = True
    offline_weights_sha256: str = ""
    research_only: bool = True

    def __post_init__(self) -> None:
        if not self.freeze_backbone:
            msg = (
                f"Adapter {self.adapter_id} violates anti-catastrophic-forgetting "
                "invariant: freeze_backbone must be True."
            )
            raise ValueError(msg)
        if self.lora_rank <= 0 or self.lora_alpha <= 0:
            msg = "lora_rank and lora_alpha must be positive integers."
            raise ValueError(msg)
        if not self.target_conditions:
            msg = "Adapter must declare at least one target condition."
            raise ValueError(msg)


@dataclass(frozen=True)
class AdapterRouteDecision:
    """Deterministic MoE-LoRA routing result for an incoming study."""

    modality: str
    physical_family: PhysicalFamily
    backbone_id: str
    selected_adapter_ids: tuple[str, ...]
    shared_encode_passes: int
    offline_only: bool
    research_only: bool


class MoELoRAAdapterRouter:
    """Deterministic router amortizing one frozen encode pass across task LoRAs."""

    def __init__(self, allow_network_download: bool = False) -> None:
        if allow_network_download:
            msg = "RadiologyAI strict offline invariant forbids network downloads in load()."
            raise ValueError(msg)
        self._adapters: dict[str, IsolatedLoRAAdapterSpec] = {}
        self.offline_only: bool = True
        self.research_only: bool = True

    def register(self, spec: IsolatedLoRAAdapterSpec) -> None:
        """Register an isolated LoRA adapter after validating invariants."""
        self._adapters[spec.adapter_id] = spec

    def route(
        self,
        modality: str,
        physical_family: PhysicalFamily,
        requested_conditions: list[str] | None = None,
    ) -> AdapterRouteDecision:
        """Route a study to all matching isolated LoRA adapters on a single backbone."""
        candidates = [
            a
            for a in self._adapters.values()
            if a.modality == modality and a.physical_family is physical_family
        ]
        if requested_conditions:
            req_set = set(requested_conditions)
            candidates = [
                a for a in candidates if req_set.intersection(a.target_conditions)
            ]
        if not candidates:
            msg = f"No isolated LoRA adapters registered for {modality}/{physical_family.value}."
            raise LookupError(msg)

        backbones = {a.backbone_id for a in candidates}
        if len(backbones) != 1:
            msg = (
                f"Ambiguous backbone routing for {modality}/{physical_family.value}: "
                f"{sorted(backbones)}"
            )
            raise ValueError(msg)

        backbone_id = next(iter(backbones))
        selected_ids = tuple(sorted(a.adapter_id for a in candidates))
        return AdapterRouteDecision(
            modality=modality,
            physical_family=physical_family,
            backbone_id=backbone_id,
            selected_adapter_ids=selected_ids,
            shared_encode_passes=1,
            offline_only=self.offline_only,
            research_only=self.research_only,
        )
