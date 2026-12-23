"""RadiologyAI v3.0 Gate Exit Validators (G2-G6) — research_only = True."""

from __future__ import annotations

from .check_g2_cohort import (
    G2CohortAuditResult,
    G2CohortRecord,
    audit_g2_cohort,
    freeze_g2_manifest,
)
from .check_g4_shadow_export import (
    G4ShadowAuditResult,
    G4ShadowExportRecord,
    check_g4_shadow_export,
)
from .check_g5_dossier import (
    G5DossierAuditResult,
    G5RegulatoryDossier,
    check_g5_dossier,
)
from .check_g6_pms_log import (
    G6PmsAuditResult,
    G6PmsLogRecord,
    check_g6_pms_log,
)
from .homologate_mrmc_g3 import (
    G3MrmcAuditResult,
    G3MrmcStudyRecord,
    homologate_mrmc_g3,
)

__all__ = [
    "G2CohortAuditResult",
    "G2CohortRecord",
    "G3MrmcAuditResult",
    "G3MrmcStudyRecord",
    "G4ShadowAuditResult",
    "G4ShadowExportRecord",
    "G5DossierAuditResult",
    "G5RegulatoryDossier",
    "G6PmsAuditResult",
    "G6PmsLogRecord",
    "audit_g2_cohort",
    "check_g4_shadow_export",
    "check_g5_dossier",
    "check_g6_pms_log",
    "freeze_g2_manifest",
    "homologate_mrmc_g3",
]
