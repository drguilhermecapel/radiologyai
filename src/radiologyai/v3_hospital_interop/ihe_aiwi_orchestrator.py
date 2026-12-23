"""IHE RAD AIW-I (DICOM UPS-RS) Worklist Orchestrator & Frozen-Backbone Adapter Router."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

VALID_UPS_STATES = frozenset({"SCHEDULED", "IN PROGRESS", "COMPLETED", "CANCELED"})


@dataclass(frozen=True)
class AdapterSpec:
    adapter_id: str
    modality: str
    backbone_family: str  # "2D", "3D", "2D+T"
    frozen_backbone: bool
    adapter_type: str  # "linear_head", "lora", "moe_lora"
    clean_room_verified: bool


@dataclass(frozen=True)
class UPSWorkitem:
    workitem_uid: str
    state: str
    modality: str
    study_instance_uid: str


def route_ups_workitem_to_adapter(
    workitem: UPSWorkitem,
    registry: Sequence[AdapterSpec],
    require_clean_room: bool = True,
) -> AdapterSpec:
    """Claim a SCHEDULED DICOM UPS-RS workitem and route to a frozen-backbone adapter."""
    if workitem.state not in VALID_UPS_STATES:
        raise ValueError(f"Invalid DICOM UPS-RS state: '{workitem.state}'")
    if workitem.state != "SCHEDULED":
        raise ValueError(f"Workitem '{workitem.workitem_uid}' is '{workitem.state}', not SCHEDULED")

    target_mod = workitem.modality.strip().upper()
    for spec in registry:
        if spec.modality.strip().upper() != target_mod:
            continue
        if not spec.frozen_backbone:
            raise ValueError(
                f"Catastrophic-forgetting guard: adapter '{spec.adapter_id}' mutates backbone"
            )
        if require_clean_room and not spec.clean_room_verified:
            continue
        return spec

    raise LookupError(f"No eligible clean-room adapter found for modality '{target_mod}'")
