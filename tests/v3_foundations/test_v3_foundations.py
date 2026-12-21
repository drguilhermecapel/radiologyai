"""Unit tests for RadiologyAI v3.0 Foundation Modules (compatible with pytest and unittest)."""

import unittest
import numpy as np

from radiologyai.v3_foundations import (
    ModelAsset,
    MondrianConformalCalibrator,
    audit_clean_room_manifest,
    build_ihe_air_tid1500_payload,
    compute_bbsd_mmd,
    compute_ece,
    evaluate_acquisition_spc,
    validate_zero_phi_and_invariants,
)


class TestRadiologyAIv3Foundations(unittest.TestCase):
    def test_clean_room_gate_blocks_panecho_and_transitive_maira2(self):
        assets = [
            ModelAsset("pillar-0-ct", "TC", "ECL-2.0", track="commercial_samd"),
            ModelAsset("panecho-v1", "Echo", "CC-BY-NC-SA-4.0", track="commercial_samd"),
            ModelAsset(
                "custom-cxr-student",
                "RX",
                "Apache-2.0",
                track="commercial_samd",
                upstream_parents=("maira-2",),
            ),
            ModelAsset("rad-dino-cxr", "RX", "MIT-WITH-RESEARCH-DISCLAIMER", track="commercial_samd"),
        ]
        res = audit_clean_room_manifest(assets)
        self.assertFalse(res.passed)
        blocked_names = {b["asset"] for b in res.blocked_assets}
        self.assertEqual(blocked_names, {"panecho-v1", "custom-cxr-student"})
        self.assertEqual(res.approved_assets, ["pillar-0-ct"])
        self.assertEqual(len(res.legal_review_assets), 1)

    def test_clean_room_gate_passes_all_permissive_and_research_track(self):
        assets = [
            ModelAsset("pillar-0-ct", "TC", "ECL-2.0", track="commercial_samd"),
            ModelAsset("merlin-abd", "TC", "MIT", track="commercial_samd"),
            ModelAsset("echo-clean-room-own", "Echo", "Proprietary-Clean-Room", track="commercial_samd"),
            ModelAsset("panecho-research", "Echo", "CC-BY-NC-SA-4.0", track="research_only"),
        ]
        res = audit_clean_room_manifest(assets)
        self.assertTrue(res.passed)
        self.assertEqual(len(res.blocked_assets), 0)

    def test_mondrian_conformal_and_anti_automation_bias_ui(self):
        rng = np.random.default_rng(42)
        probs = np.concatenate([rng.uniform(0.85, 0.98, 40), rng.uniform(0.02, 0.15, 40)])
        labels = np.concatenate([np.ones(40, dtype=int), np.zeros(40, dtype=int)])
        groups = ["group_A"] * 40 + ["group_B"] * 40

        cal = MondrianConformalCalibrator(alpha=0.10, min_group_size=20).fit(probs, labels, groups)
        self.assertIn("group_A", cal.group_quantiles_)
        self.assertIn("group_B", cal.group_quantiles_)

        high_dec = cal.predict_triage(0.95, "group_A", audit_rng_draw=0.50)
        self.assertEqual(high_dec.regime, "high_confidence")
        self.assertEqual(high_dec.ui_action, "show_localized_overlay_and_calibrated_score")

        audit_dec = cal.predict_triage(0.95, "group_A", audit_rng_draw=0.01)
        self.assertTrue(audit_dec.requires_blinded_audit)
        self.assertEqual(audit_dec.ui_action, "random_blinded_audit_withhold_overlay")

        abstain_dec = cal.predict_triage(0.50, "group_A", abstain_threshold=0.45)
        self.assertEqual(abstain_dec.regime, "abstain_defer")
        self.assertEqual(abstain_dec.ui_action, "withhold_until_initial_impression_and_defer")

        ece = compute_ece(probs, labels)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_label_free_bbsd_mmd_and_mayo_fast_spc_alerts(self):
        rng = np.random.default_rng(7)
        base = rng.uniform(0.05, 0.20, size=(60, 2))
        base = base / base.sum(axis=1, keepdims=True)
        shifted = rng.uniform(0.75, 0.95, size=(60, 2))
        shifted[:, 1] = 1.0 - shifted[:, 0]

        mmd_same = compute_bbsd_mmd(base, base)
        mmd_shift = compute_bbsd_mmd(base, shifted)
        self.assertLess(mmd_same, 1e-6)
        self.assertGreater(mmd_shift, 0.05)

        report = evaluate_acquisition_spc(
            baseline_probs=base,
            current_probs=shifted,
            known_scanners={"SIEMENS_SOMATOM"},
            known_series_descriptions={"CHEST_STD"},
            observed_studies=[
                {
                    "ManufacturerModelName": "NAEOTOM_ALPHA_PCCT",
                    "SeriesDescription": "CHEST_UHR_NEW",
                    "Rows": 1024,
                    "Columns": 1024,
                    "SliceThickness": 0.2,
                }
            ],
        )
        self.assertTrue(report.drift_alert)
        self.assertTrue(any("SPC_NEW_SCANNER" in a for a in report.acquisition_alerts))
        self.assertTrue(any("SPC_HIGH_MATRIX" in a for a in report.acquisition_alerts))
        self.assertTrue(any("SPC_THIN_SLICE" in a for a in report.acquisition_alerts))

    def test_ihe_air_tid1500_and_cfm_2454_2026_invariants(self):
        payload = build_ihe_air_tid1500_payload(
            study_instance_uid="1.2.840.10008.5.1.4.1.1.2.12345",
            accession_number_hash="sha256:abc123",
            model_name="radiologyai-rx-triage",
            model_version="3.0.0-research",
            findings=[{"finding": "pneumothorax", "calibrated_score": 0.12}],
            research_only=True,
        )
        self.assertEqual(payload["dicom_sr_tid1500"]["CompletionFlag"], "COMPLETE")
        self.assertEqual(payload["dicom_sr_tid1500"]["VerificationFlag"], "UNVERIFIED")
        self.assertTrue(payload["cfm_2454_2026_traceability"]["requires_physician_review_and_signature"])

        with self.assertRaises(ValueError):
            build_ihe_air_tid1500_payload(
                study_instance_uid="1.2.3",
                accession_number_hash="sha256:xyz",
                model_name="m",
                model_version="1",
                findings=[],
                research_only=False,
            )

        bad_payload = dict(payload)
        bad_payload["PatientName"] = "RESTRICTED_TEST"
        with self.assertRaisesRegex(ValueError, "Zero PHI"):
            validate_zero_phi_and_invariants(bad_payload)


if __name__ == "__main__":
    unittest.main()
