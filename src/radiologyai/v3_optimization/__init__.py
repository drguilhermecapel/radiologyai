"""RadiologyAI v3.0 Optimization, Safety & Regulatory Envelope Modules (PR #2).

Covers Roadmap Master v3.0 Sections 3.2, 3.3, 3.4, and 5.2:
- Checks supplied INT8 benchmark results and latency.
- SHORTKIT-ML shortcut audit & Ultrasound burned-in text masking.
- Post-hoc OOD pre-inference safety gate (MONOCHROME1, pediatric, embedding OOD).
- FDA PCCP (Predetermined Change Control Plan) modification envelope validator.
"""

from .fda_pccp_manifest import (
    PCCPModificationProposal,
    PCCPValidationResult,
    validate_pccp_modification,
)
from .medptq_int8_pipeline import (
    QuantizationBenchmark,
    QuantizationGateResult,
    validate_medptq_int8_release,
)
from .ood_normalizing_flow_gate import (
    EmbeddingOODDetector,
    OODGateDecision,
    evaluate_dicom_pre_inference_qc,
)
from .shortkit_shortcut_audit import (
    ShortcutAuditReport,
    audit_spurious_shortcut_risk,
    mask_ultrasound_burned_in_borders,
)

__all__ = [
    "EmbeddingOODDetector",
    "OODGateDecision",
    "PCCPModificationProposal",
    "PCCPValidationResult",
    "QuantizationBenchmark",
    "QuantizationGateResult",
    "ShortcutAuditReport",
    "audit_spurious_shortcut_risk",
    "evaluate_dicom_pre_inference_qc",
    "mask_ultrasound_burned_in_borders",
    "validate_medptq_int8_release",
    "validate_pccp_modification",
]
