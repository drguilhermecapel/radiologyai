"""RadiologyAI v3.0 Clinical & Commercial SaMD Foundation Modules.

Research-only interim lock (`research_only = True`) until formal regulatory clearance
per wave/module (ANVISA RDC 657/2022, FDA 510(k)/PCCP, EU MDR/AI Act).
"""

from .clean_room_license_gate import (
    DEFAULT_KNOWN_MODEL_LICENSES,
    LicenseAuditResult,
    ModelAsset,
    audit_clean_room_manifest,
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
from .mondrian_conformal_triage import (
    MondrianConformalCalibrator,
    TriageDecision,
    compute_ece,
    confidence_stratified_ui_policy,
)

__all__ = [
    "DEFAULT_KNOWN_MODEL_LICENSES",
    "DriftReport",
    "LicenseAuditResult",
    "ModelAsset",
    "MondrianConformalCalibrator",
    "TriageDecision",
    "audit_clean_room_manifest",
    "build_ihe_air_tid1500_payload",
    "compute_bbsd_mmd",
    "compute_ece",
    "confidence_stratified_ui_policy",
    "evaluate_acquisition_spc",
    "validate_zero_phi_and_invariants",
]
