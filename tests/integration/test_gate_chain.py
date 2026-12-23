"""Exercita os geradores reais com dados sintéticos e sem treinamento."""

import hashlib
import json
from pathlib import Path

from test_g2_freeze import _produce_cohort
from test_g3_homologation import _write_design, _write_export_csv
from test_g4_shadow_export import _clean_row, _write_csv
from test_g6_pms_log import _sample_valid_pms_log, _write_json

ROOT = Path(__file__).resolve().parents[2]


def test_gate_chain(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_g4_shadow_export import check_shadow_export
    from check_g5_dossier import audit_g5_dossier
    from check_g6_pms_log import audit_g6_pms_log
    from freeze_g2_manifest import build_freeze_manifest
    from homologate_mrmc_g3 import homologate

    cohort = _produce_cohort(tmp_path, min_positive=2, min_negative=2)
    weights = tmp_path / "synthetic.bin"
    weights.write_bytes(b"synthetic")
    design = tmp_path / "design.json"
    _write_design(design)
    spec = json.loads(design.read_text())
    spec["weights_sha256"]["model.pt"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    _write_json(design, spec)
    mrmc = tmp_path / "readings.csv"
    _write_export_csv(mrmc)
    original = mrmc.read_text(encoding="utf-8").replace(",true,", ",1,").replace(",false,", ",0,")
    lines = original.splitlines()
    for invalid in (
        lines[:-1],
        lines + [lines[-1]],
        lines[:1] + lines[2:],
        lines + ["short"],
        [line.replace("c01,2,1,control", "c01,2,1,assisted") for line in lines],
        [line.replace("c02,1,1,control", "c02,1,0,control") for line in lines],
    ):
        mrmc.write_text("\n".join(invalid), encoding="utf-8")
        assert not homologate(design_path=design, export_csv_path=mrmc, evidence_level="A")[
            "homologated"
        ]
    mrmc.write_text(original, encoding="utf-8")
    shadow = tmp_path / "shadow.csv"
    _write_csv(shadow, [_clean_row(manifest_sha256=spec["manifest_sha256"])])
    freeze = build_freeze_manifest(
        protocol_id="test",
        code_sha=spec["git_sha"],
        model_id=spec["model_id"],
        preprocessing_version="v1",
        custodian="test",
        weights_path=weights,
        thresholds_path=_write_json(tmp_path / "thresholds.json", {"cardiomegaly": 0.5}),
        analysis_plan_path=design,
        cohort_commitment_path=cohort,
    )
    study = homologate(design_path=design, export_csv_path=mrmc, evidence_level="A")
    paths = {
        "g2_freeze_path": _write_json(tmp_path / "freeze.json", freeze),
        "g3_homologation_path": _write_json(tmp_path / "study.json", study),
        "g4_shadow_check_path": _write_json(tmp_path / "check.json", check_shadow_export(shadow)),
    }
    dossier = audit_g5_dossier(ROOT, **paths)
    assert dossier["submission_ready"], dossier["gate_blockers"]
    assert not dossier["clinical_release"]
    g5 = _write_json(tmp_path / "g5.json", dossier)
    log = _sample_valid_pms_log()
    log_path = tmp_path / "log.json"

    def audit():
        return audit_g6_pms_log(pms_log_path=_write_json(log_path, log), g5_dossier_path=g5)

    assert audit()["pms_operation_ready"]
    log["incidents"][0]["status"] = "open"
    assert not audit()["pms_operation_ready"]
    log["incidents"][0]["status"] = "closed"
    dossier["audited_at_utc"] = "changed"
    _write_json(g5, dossier)
    assert not audit()["pms_operation_ready"]
    _write_json(g5, audit_g5_dossier(ROOT, **paths))
    log.clear()
    log.update(clinician_feedback=[], incidents=[], capa_actions=[])
    assert any("vazio" in b for b in audit()["gate_blockers"])
    for field in ("model_id", "condition_id", "manifest_sha256"):
        row = _clean_row(manifest_sha256=spec["manifest_sha256"])
        row[field] = "d" * 64 if field == "manifest_sha256" else "other"
        _write_csv(shadow, [row])
        _write_json(paths["g4_shadow_check_path"], check_shadow_export(shadow))
        assert any("G3/G4" in b for b in audit_g5_dossier(ROOT, **paths)["gate_blockers"])
    spec["weights_sha256"]["model.pt"] = "e" * 64
    _write_json(design, spec)
    updated = homologate(design_path=design, export_csv_path=mrmc, evidence_level="A")
    _write_json(paths["g3_homologation_path"], updated)
    assert any("G2/G3" in b for b in audit_g5_dossier(ROOT, **paths)["gate_blockers"])
    for key, path in paths.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["extra"] = 1
        _write_json(path, payload)
        assert not audit_g5_dossier(ROOT, **paths)["gates"][key.removesuffix("_path")]["valid"]
