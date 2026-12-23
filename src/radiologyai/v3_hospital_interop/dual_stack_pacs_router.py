"""Dual-Stack DICOMweb + DIMSE & HL7 v2 / FHIR R4 Correlation Validator (Gate G7)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PACSEndpointConfig:
    supports_dicomweb: bool
    supports_dimse: bool
    ae_title: str
    tls_enabled: bool
    dicomweb_base_url: str = ""


@dataclass(frozen=True)
class HL7FHIRCorrelationCheck:
    passed: bool
    violations: list[str]


def validate_dual_stack_and_hl7_fhir(
    pacs: PACSEndpointConfig,
    hl7_orm_accession: str,
    dicom_header_accession: str,
    fhir_imaging_study_accession: str,
    hl7_patient_hash: str,
    fhir_patient_hash: str,
) -> HL7FHIRCorrelationCheck:
    """Validate hospital PACS dual-stack transport and HL7/DICOM/FHIR identifier invariants."""
    violations: list[str] = []

    identifiers = (
        hl7_orm_accession,
        dicom_header_accession,
        fhir_imaging_study_accession,
        hl7_patient_hash,
        fhir_patient_hash,
    )
    if not all(value.strip() for value in identifiers):
        violations.append("Missing correlation identifiers")
    if not (pacs.supports_dicomweb or pacs.supports_dimse):
        violations.append("TRANSPORT_MISSING: Must support DICOMweb and/or legacy DIMSE")
    if pacs.supports_dimse and not (1 <= len(pacs.ae_title.strip()) <= 16):
        violations.append("INVALID_AE_TITLE: DICOM AE Title must be 1..16 characters")
    if pacs.supports_dicomweb and not pacs.dicomweb_base_url.startswith("https://"):
        violations.append("INSECURE_DICOMWEB: DICOMweb endpoint must use https://")
    if not pacs.tls_enabled:
        violations.append("IEC_81001_5_1_TLS: TLS encryption in transit is mandatory")

    accessions = {hl7_orm_accession, dicom_header_accession, fhir_imaging_study_accession}
    if len(accessions) != 1 or "" in accessions:
        violations.append(
            "ACCESSION_MISMATCH: AccessionNumber must stay identical across HL7/DICOM/FHIR"
        )
    if hl7_patient_hash != fhir_patient_hash or not hl7_patient_hash:
        violations.append("PATIENT_ID_MISMATCH: Pseudonymized PatientID differs across HL7/FHIR")

    return HL7FHIRCorrelationCheck(passed=(len(violations) == 0), violations=violations)
