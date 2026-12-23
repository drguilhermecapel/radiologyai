"""Post-Hoc OOD Pre-Inference Safety Gate (Section 3.3).

Blocks out-of-distribution inputs without modifying frozen SaMD weights:
- Photometric inversion (MONOCHROME1 vs MONOCHROME2).
- Pediatric age exclusion on adult-validated pipelines.
- Post-hoc Gaussian/Mahalanobis density OOD score over frozen backbone embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OODGateDecision:
    accepted: bool
    rejection_reasons: list[str]
    ood_distance: float | None = None


def evaluate_dicom_pre_inference_qc(
    metadata: dict[str, object],
    adult_only: bool = True,
    min_adult_age_years: int = 18,
    expected_modality: str | None = None,
) -> OODGateDecision:
    """Run deterministic DICOM pre-inference QC checks before model execution."""
    reasons: list[str] = []
    photometric = str(metadata.get("PhotometricInterpretation", "MONOCHROME2")).upper()
    if photometric == "MONOCHROME1":
        reasons.append("QC_PHOTOMETRIC_INVERSION: MONOCHROME1 requires inversion before inference")

    modality = str(metadata.get("Modality", "")).upper()
    if expected_modality and modality != expected_modality.upper():
        reasons.append(f"QC_MODALITY_MISMATCH: expected '{expected_modality}', got '{modality}'")

    age_val = metadata.get("PatientAgeYears")
    try:
        age = float(str(age_val))
    except ValueError:
        age = float("nan")
    if adult_only and (not np.isfinite(age) or age < min_adult_age_years):
        reasons.append("QC_PEDIATRIC_EXCLUSION: adult eligibility not established")

    return OODGateDecision(accepted=(len(reasons) == 0), rejection_reasons=reasons)


class EmbeddingOODDetector:
    """Post-hoc regularized Mahalanobis OOD detector over frozen foundation embeddings."""

    def __init__(self, reg_eps: float = 1e-4, quantile_threshold: float = 0.99) -> None:
        self.reg_eps = reg_eps
        self.quantile_threshold = quantile_threshold
        self.mean_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.threshold_: float | None = None

    def fit(self, embeddings: np.ndarray) -> EmbeddingOODDetector:
        x = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))
        if x.ndim != 2 or not x.size or not np.isfinite(x).all() or x.shape[0] < 5:
            raise ValueError("Need at least 5 in-distribution embeddings to fit OOD detector")
        self.mean_ = np.mean(x, axis=0)
        centered = x - self.mean_
        cov = np.cov(centered, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        cov_reg = cov + self.reg_eps * np.eye(cov.shape[0])
        self.inv_cov_ = np.linalg.inv(cov_reg)
        dists = self._distances(x)
        self.threshold_ = float(np.quantile(dists, self.quantile_threshold))
        return self

    def _distances(self, embeddings: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None
        assert self.inv_cov_ is not None
        diff = np.atleast_2d(np.asarray(embeddings, dtype=np.float64)) - self.mean_
        left = np.dot(diff, self.inv_cov_)
        return np.asarray(np.sqrt(np.maximum(0.0, np.sum(left * diff, axis=1))))

    def score_and_gate(self, embedding: np.ndarray) -> OODGateDecision:
        if self.threshold_ is None:
            raise RuntimeError("EmbeddingOODDetector must be fitted before scoring")
        dist = float(self._distances(np.atleast_2d(embedding))[0])
        if not np.isfinite(dist) or dist > self.threshold_:
            return OODGateDecision(
                accepted=False,
                rejection_reasons=[
                    f"OOD_EMBEDDING_REJECT: distance {dist:.3f} > threshold {self.threshold_:.3f}"
                ],
                ood_distance=dist,
            )
        return OODGateDecision(accepted=True, rejection_reasons=[], ood_distance=dist)
