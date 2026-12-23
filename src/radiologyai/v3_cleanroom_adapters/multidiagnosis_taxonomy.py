"""Global multi-diagnosis taxonomy (Wave 1 -> Wave 2/3, 63 -> 232+ conditions).

Maps all 7 radiological modality families from Roadmap v3.0 Section 2 & Section 7
to incremental G5 regulatory waves (Waves A-E) and target DICOM outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RegulatoryWave(StrEnum):
    """Incremental G5 SaMD regulatory clearance waves (Roadmap v3.0 §7)."""

    WAVE_A_XR_CADT = "wave_a_xr_cadt"
    WAVE_B_CT_EMERGENCY_CADT = "wave_b_ct_emergency_cadt"
    WAVE_C_MG_ECHO = "wave_c_mg_echo"
    WAVE_D_MR_US = "wave_d_mr_us"
    WAVE_E_PETCT_ANGIO = "wave_e_petct_angio"


@dataclass(frozen=True)
class ModalityTaxonomySpec:
    """Target diagnostic expansion and regulatory mapping for one modality family."""

    modality_code: str
    modality_name: str
    wave1_conditions: int
    wave23_target_conditions: int
    regulatory_wave: RegulatoryWave
    target_dicom_outputs: tuple[str, ...]
    cleanroom_ready_now: bool
    research_only: bool = True


def build_global_v3_taxonomy() -> tuple[ModalityTaxonomySpec, ...]:
    """Return the verified Roadmap v3.0 global taxonomy across 7 modality families."""
    return (
        ModalityTaxonomySpec(
            modality_code="XR",
            modality_name="Radiografia",
            wave1_conditions=23,
            wave23_target_conditions=50,
            regulatory_wave=RegulatoryWave.WAVE_A_XR_CADT,
            target_dicom_outputs=("DICOM_SR_TID1500", "DICOM_SC", "DICOM_PR"),
            cleanroom_ready_now=True,
        ),
        ModalityTaxonomySpec(
            modality_code="CT",
            modality_name="Tomografia Computadorizada",
            wave1_conditions=15,
            wave23_target_conditions=65,
            regulatory_wave=RegulatoryWave.WAVE_B_CT_EMERGENCY_CADT,
            target_dicom_outputs=("DICOM_SEG", "DICOM_SR_TID1500"),
            cleanroom_ready_now=True,
        ),
        ModalityTaxonomySpec(
            modality_code="MR",
            modality_name="Ressonancia Magnetica",
            wave1_conditions=3,
            wave23_target_conditions=35,
            regulatory_wave=RegulatoryWave.WAVE_D_MR_US,
            target_dicom_outputs=("DICOM_SEG", "DICOM_PARAMETRIC_MAP", "DICOM_SR_TID1500"),
            cleanroom_ready_now=True,
        ),
        ModalityTaxonomySpec(
            modality_code="US",
            modality_name="Ultrassonografia",
            wave1_conditions=3,
            wave23_target_conditions=25,
            regulatory_wave=RegulatoryWave.WAVE_D_MR_US,
            target_dicom_outputs=("DICOM_SR_TID1500", "DICOM_SC_MASKED_SECTOR"),
            cleanroom_ready_now=False,
        ),
        ModalityTaxonomySpec(
            modality_code="MG",
            modality_name="Mamografia / DBT",
            wave1_conditions=2,
            wave23_target_conditions=12,
            regulatory_wave=RegulatoryWave.WAVE_C_MG_ECHO,
            target_dicom_outputs=("DICOM_SR_BIRADS", "DICOM_CAD_MARKERS"),
            cleanroom_ready_now=True,
        ),
        ModalityTaxonomySpec(
            modality_code="ECHO",
            modality_name="Ecocardiografia",
            wave1_conditions=17,
            wave23_target_conditions=30,
            regulatory_wave=RegulatoryWave.WAVE_C_MG_ECHO,
            target_dicom_outputs=("DICOM_SR_HEMODYNAMIC",),
            cleanroom_ready_now=False,
        ),
        ModalityTaxonomySpec(
            modality_code="PET_ANGIO",
            modality_name="PET-CT & Angiografia",
            wave1_conditions=0,
            wave23_target_conditions=15,
            regulatory_wave=RegulatoryWave.WAVE_E_PETCT_ANGIO,
            target_dicom_outputs=("DICOM_SEG", "DICOM_SR_ONCOLOGY"),
            cleanroom_ready_now=True,
        ),
    )


def summarize_global_taxonomy(
    specs: tuple[ModalityTaxonomySpec, ...],
) -> dict[str, int | float | list[str]]:
    """Compute exact expansion totals and flag modalities needing clean-room pretraining."""
    wave1_total = sum(s.wave1_conditions for s in specs)
    wave23_total = sum(s.wave23_target_conditions for s in specs)
    expansion_factor = round(wave23_total / wave1_total, 2) if wave1_total > 0 else 0.0
    pretrain_required = [s.modality_code for s in specs if not s.cleanroom_ready_now]
    return {
        "modality_families": len(specs),
        "wave1_conditions": wave1_total,
        "wave23_target_conditions": wave23_total,
        "expansion_factor": expansion_factor,
        "cleanroom_pretrain_required": pretrain_required,
    }
