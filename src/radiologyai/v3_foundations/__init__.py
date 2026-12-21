"""RadiologyAI v3.0 Clinical & Commercial SaMD Foundation Modules.

Research-only interim lock (`research_only = True`) until formal regulatory clearance
per wave/module (ANVISA RDC 657/2022, FDA 510(k)/PCCP, EU MDR/AI Act).
"""

from .clean_room_license_gate import (
    LicenseAuditResult,
    ModelAsset,
    audit_clean_room_manifest,
    DEFAULT_KNOWN_MODEL_LICENSES,
)
from .mondrian_conformal_triage import (
    MondrianConformalCalibrator,
    TriageDecision,
    compute_ece,
    confidence_stratified_ui_policy,
)
from .drift_spc_monitor import (
    DriftReport,
    compute_bbsd_mmd,
    evaluate_acquisition_spc,
)
from .ihe_air_cfm_emitter import (
    build_ihe_air_tid1500_payload,
    validate_zero_phi_and_invariants,
)

__all__ = [
    "LicenseAuditResult",
    "ModelAsset",
    "audit_clean_room_manifest",
    "DEFAULT_KNOWN_MODEL_LICENSES",
    "MondrianConformalCalibrator",
    "TriageDecision",
    "compute_ece",
    "confidence_stratified_ui_policy",
    "DriftReport",
    "compute_bbsd_mmd",
    "evaluate_acquisition_spc",
    "build_ihe_air_tid1500_payload",
    "validate_zero_phi_and_invariants",
]
