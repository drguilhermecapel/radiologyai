"""Clean-room commercial-safe backbone registry for RadiologyAI v3.0.

Enforces Roadmap v3.0 Section 2 license audit: commercial-safe encoders are allowed
for Wave 2/3 SaMD development; non-commercial models (e.g. PanEcho CC-BY-NC-SA 4.0)
are hard-blocked for commercial weights/distillation with mandatory pre-G5 replacements.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class BackboneStatus(StrEnum):
    """Commercial clean-room clearance state for a foundation backbone."""

    COMMERCIAL_SAFE = "commercial_safe"
    CONDITIONAL_LEGAL_AUDIT = "conditional_legal_audit"
    BLOCKED_NON_COMMERCIAL = "blocked_non_commercial"
    PROPRIETARY_PRETRAIN_REQUIRED = "proprietary_pretrain_required"


@dataclass(frozen=True)
class BackboneEntry:
    """Verified foundation model entry with license and pre-G5 action."""

    model_id: str
    modality: str
    spdx_license: str
    status: BackboneStatus
    offline_load_supported: bool
    pre_g5_action: str
    research_only: bool = True

    @property
    def allows_commercial_weights(self) -> bool:
        """Return True only when weights are cleared for commercial SaMD."""
        return self.status is BackboneStatus.COMMERCIAL_SAFE


class CleanRoomBackboneRegistry:
    """Registry auditing commercial clean-room compliance across modalities."""

    def __init__(self, entries: tuple[BackboneEntry, ...]) -> None:
        self._entries: dict[str, BackboneEntry] = {e.model_id: e for e in entries}
        self.research_only: bool = True

    def get(self, model_id: str) -> BackboneEntry:
        """Return a registered backbone entry or raise KeyError."""
        return self._entries[model_id]

    def commercial_safe_for_modality(self, modality: str) -> list[BackboneEntry]:
        """List commercial-safe backbones for a given radiological modality."""
        return [
            entry
            for entry in self._entries.values()
            if entry.modality == modality and entry.allows_commercial_weights
        ]

    def blocked_models(self) -> list[BackboneEntry]:
        """List all models blocked from commercial SaMD weights or distillation."""
        return [
            entry
            for entry in self._entries.values()
            if entry.status is BackboneStatus.BLOCKED_NON_COMMERCIAL
        ]

    def validate_commercial_bundle(self, model_ids: list[str]) -> tuple[bool, list[str]]:
        """Validate that every model_id in a release bundle is commercial-safe."""
        violations: list[str] = []
        if not model_ids:
            violations.append("empty_bundle")
        for mid in model_ids:
            entry = self._entries.get(mid)
            if entry is None:
                violations.append(f"unregistered_backbone:{mid}")
            elif not entry.allows_commercial_weights:
                violations.append(
                    f"blocked_or_unverified:{mid}:{entry.spdx_license}:{entry.status.value}"
                )
        return (len(violations) == 0, violations)


def build_default_v3_backbone_registry() -> CleanRoomBackboneRegistry:
    """Build the Roadmap v3.0 verified clean-room backbone registry."""
    entries = (
        BackboneEntry(
            model_id="pillar-0-abdomen-ct",
            modality="CT",
            spdx_license="ECL-2.0",
            status=BackboneStatus.COMMERCIAL_SAFE,
            offline_load_supported=True,
            pre_g5_action="Approved clean-room 3D CT foundation backbone",
        ),
        BackboneEntry(
            model_id="pillar-0-breast-mri",
            modality="MR",
            spdx_license="ECL-2.0",
            status=BackboneStatus.COMMERCIAL_SAFE,
            offline_load_supported=True,
            pre_g5_action="Approved clean-room 3D Breast MRI backbone",
        ),
        BackboneEntry(
            model_id="merlin-3d-ct",
            modality="CT",
            spdx_license="MIT",
            status=BackboneStatus.COMMERCIAL_SAFE,
            offline_load_supported=True,
            pre_g5_action="Approved clean-room 3D CT backbone (Nature 2026)",
        ),
        BackboneEntry(
            model_id="ct-fm-77m",
            modality="CT",
            spdx_license="MIT",
            status=BackboneStatus.COMMERCIAL_SAFE,
            offline_load_supported=True,
            pre_g5_action="Approved lightweight clean-room 3D CT encoder",
        ),
        BackboneEntry(
            model_id="totalsegmentator-v2-total",
            modality="CT",
            spdx_license="Apache-2.0",
            status=BackboneStatus.COMMERCIAL_SAFE,
            offline_load_supported=True,
            pre_g5_action="Restrict strictly to base 'total' task (117 classes)",
        ),
        BackboneEntry(
            model_id="nnunet-v2",
            modality="MULTI",
            spdx_license="Apache-2.0",
            status=BackboneStatus.COMMERCIAL_SAFE,
            offline_load_supported=True,
            pre_g5_action="Approved clean-room 3D dense segmentation framework",
        ),
        BackboneEntry(
            model_id="mri-core-2d",
            modality="MR",
            spdx_license="Apache-2.0",
            status=BackboneStatus.COMMERCIAL_SAFE,
            offline_load_supported=True,
            pre_g5_action="Approved clean-room 2D-sliced MRI foundation encoder",
        ),
        BackboneEntry(
            model_id="mirai-ffdm",
            modality="MG",
            spdx_license="MIT",
            status=BackboneStatus.COMMERCIAL_SAFE,
            offline_load_supported=True,
            pre_g5_action="Requires 4-view For Presentation + cross-vendor recalibration",
        ),
        BackboneEntry(
            model_id="rad-dino",
            modality="XR",
            spdx_license="MIT",
            status=BackboneStatus.CONDITIONAL_LEGAL_AUDIT,
            offline_load_supported=True,
            pre_g5_action="Audit model-card clinical clause or replace with clean-room pretrain",
        ),
        BackboneEntry(
            model_id="medsiglip-haidef",
            modality="XR",
            spdx_license="HAI-DEF-Terms",
            status=BackboneStatus.CONDITIONAL_LEGAL_AUDIT,
            offline_load_supported=True,
            pre_g5_action="Verify commercial clinical decision clauses prior to G5",
        ),
        BackboneEntry(
            model_id="echo-cleanroom-convnext-transformer",
            modality="ECHO",
            spdx_license="Proprietary-CleanRoom",
            status=BackboneStatus.PROPRIETARY_PRETRAIN_REQUIRED,
            offline_load_supported=True,
            pre_g5_action="Mandatory pre-G5 clean-room replacement for PanEcho (dynamic FPS)",
        ),
        BackboneEntry(
            model_id="us-cleanroom-ssl-2dt",
            modality="US",
            spdx_license="Proprietary-CleanRoom",
            status=BackboneStatus.PROPRIETARY_PRETRAIN_REQUIRED,
            offline_load_supported=True,
            pre_g5_action="Mandatory clean-room SSL pretraining with burned-in masking",
        ),
        BackboneEntry(
            model_id="panecho-yale",
            modality="ECHO",
            spdx_license="CC-BY-NC-SA-4.0",
            status=BackboneStatus.BLOCKED_NON_COMMERCIAL,
            offline_load_supported=True,
            pre_g5_action="Wave 1 research-only; MUST replace before G5 commercial SaMD",
        ),
        BackboneEntry(
            model_id="echoprime-cedars",
            modality="ECHO",
            spdx_license="Academic-NonCommercial",
            status=BackboneStatus.BLOCKED_NON_COMMERCIAL,
            offline_load_supported=True,
            pre_g5_action="Blocked for commercial SaMD weights/distillation",
        ),
        BackboneEntry(
            model_id="usfm-openmedlab",
            modality="US",
            spdx_license="CC-BY-NC-4.0",
            status=BackboneStatus.BLOCKED_NON_COMMERCIAL,
            offline_load_supported=True,
            pre_g5_action="Blocked for commercial SaMD weights/distillation",
        ),
        BackboneEntry(
            model_id="maira-2",
            modality="XR",
            spdx_license="MSRLA-NonCommercial",
            status=BackboneStatus.BLOCKED_NON_COMMERCIAL,
            offline_load_supported=True,
            pre_g5_action="Blocked for commercial SaMD weights/distillation",
        ),
        BackboneEntry(
            model_id="ct-clip",
            modality="CT",
            spdx_license="Academic-NonCommercial",
            status=BackboneStatus.BLOCKED_NON_COMMERCIAL,
            offline_load_supported=True,
            pre_g5_action="Blocked for commercial SaMD weights/distillation",
        ),
        BackboneEntry(
            model_id="chexagent-2-3b",
            modality="XR",
            spdx_license="CC-BY-NC-4.0",
            status=BackboneStatus.BLOCKED_NON_COMMERCIAL,
            offline_load_supported=True,
            pre_g5_action="Blocked for commercial SaMD weights/distillation",
        ),
    )
    return CleanRoomBackboneRegistry(entries=entries)
