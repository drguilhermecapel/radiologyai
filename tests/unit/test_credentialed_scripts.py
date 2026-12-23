"""Pacote de credenciamento (scripts/credentialed): leitores, conversão, plano, download.

Nenhum dado real: todos os arquivos são sintéticos e minúsculos. Os conjuntos
(VinDr-CXR, MIMIC-CXR-JPG, CheXpert, RSNA) exigem credencial pessoal do responsável.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

REPO = Path(__file__).resolve().parents[2]
CRED = REPO / "scripts" / "credentialed"


def _load(name: str):
    if str(CRED) not in sys.path:
        sys.path.insert(0, str(CRED))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, CRED / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cl():
    return _load("credlib")


@pytest.fixture(scope="module")
def ce():
    return _load("cred_evidence")


@pytest.fixture(scope="module")
def cp():
    return _load("cred_predict")


@pytest.fixture(scope="module")
def cd():
    return _load("cred_download")


@pytest.fixture(scope="module")
def cm():
    return _load("cred_mammo_density")


def _csv(path: Path, rows: list[dict], *, gz: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = pd.DataFrame(rows).to_csv(index=False)
    if gz:
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- integridade
class TestChecksums:
    def test_parse_and_verify(self, cl, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "x.txt").write_bytes(b"ok")
        (tmp_path / "y.txt").write_bytes(b"alterado")
        good = hashlib.sha256(b"ok").hexdigest()
        bad = hashlib.sha256(b"original").hexdigest()
        text = f"{good}  a/x.txt\n{bad} *./y.txt\n{good}  z.txt\n"
        sums = cl.parse_sha256sums(text)
        assert sums == {"a/x.txt": good, "y.txt": bad, "z.txt": good}
        res = cl.verify_sha256sums(tmp_path, sums)
        assert res == {"ok": ["a/x.txt"], "mismatch": ["y.txt"], "missing": ["z.txt"]}
        only = cl.verify_sha256sums(tmp_path, sums, ["a/x.txt", "nao-listado"])
        assert only["missing"] == ["nao-listado"]

    @pytest.mark.parametrize("name", ["../fora", "/abs/x"])
    def test_unsafe_path_rejected(self, cl, name):
        with pytest.raises(cl.DataError):
            cl.parse_sha256sums(f"{'0' * 64}  {name}\n")

    def test_local_sums(self, cl, tmp_path):
        (tmp_path / "f.bin").write_bytes(b"abc")
        n = cl.write_local_sha256sums(tmp_path, [tmp_path / "f.bin"], tmp_path / "S")
        assert n == 1
        assert cl.parse_sha256sums((tmp_path / "S").read_text()) == {
            "f.bin": hashlib.sha256(b"abc").hexdigest()
        }


# --------------------------------------------------------------------------- rótulos
class TestTristate:
    def test_uncertain_is_missing_never_negative(self, cl):
        for blank in (True, False):
            assert cl.tristate("-1.0", blank_is_negative=blank) is None
            assert cl.tristate("1", blank_is_negative=blank) == 1.0
            assert cl.tristate("0.0", blank_is_negative=blank) == 0.0
        assert cl.tristate("", blank_is_negative=True) == 0.0
        assert cl.tristate(float("nan"), blank_is_negative=False) is None

    def test_unexpected_value(self, cl):
        with pytest.raises(cl.DataError):
            cl.tristate("2", blank_is_negative=False)


VINDR_COLS = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", "Clavicle fracture",
    "Consolidation", "Edema", "Emphysema", "Enlarged PA", "ILD", "Infiltration", "Lung Opacity",
    "Lung cavity", "Lung cyst", "Mediastinal shift", "Nodule/Mass", "Pleural effusion",
    "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis", "Rib fracture", "Other lesion",
    "COPD", "Lung tumor", "Pneumonia", "Tuberculosis", "Other diseases", "No finding",
]  # fmt: skip


class TestVindr:
    def _write(self, root: Path, ids: list[str]) -> None:
        rows = []
        for k, i in enumerate(ids):
            row = {"image_id": i, **dict.fromkeys(VINDR_COLS, 0)}
            row["Nodule/Mass"] = k % 2
            row["Rib fracture"] = 1
            row["Lung Opacity"] = 1
            rows.append(row)
        _csv(root / "annotations" / "image_labels_test.csv", rows)

    def test_mapping_and_unit(self, cl, tmp_path):
        self._write(tmp_path, ["a1", "b2"])
        for i in ("a1", "b2"):
            (tmp_path / "test").mkdir(exist_ok=True)
            (tmp_path / "test" / f"{i}.dicom").write_bytes(b"x")
        t = cl.read_vindr_test(tmp_path)
        assert list(t["image_id"]) == ["a1", "b2"]
        assert list(t["patient_id"]) == ["a1", "b2"]  # sem id de paciente: imagem = paciente
        assert list(t["y_lung_lesion"]) == [0, 1]
        assert list(t["paths"]) == ["test/a1.dicom", "test/b2.dicom"]
        # sem par direto: fratura de costela e 'Lung Opacity' do VinDr não entram
        assert "y_fracture" not in t.columns
        assert "y_lung_opacity" not in t.columns
        assert {c[2:] for c in t.columns if c.startswith("y_")} == set(cl.VINDR_MAP)

    def test_missing_image_and_column(self, cl, tmp_path):
        self._write(tmp_path, ["a1"])
        with pytest.raises(cl.DataError, match="ausente"):
            cl.read_vindr_test(tmp_path)
        _csv(tmp_path / "annotations" / "image_labels_test.csv", [{"image_id": "a1"}])
        with pytest.raises(cl.DataError, match="colunas ausentes"):
            cl.read_vindr_test(tmp_path, check_images=False)

    def test_per_radiologist_rows_rejected(self, cl, tmp_path):
        self._write(tmp_path, ["a1", "a1"])
        with pytest.raises(cl.DataError, match="repetido"):
            cl.read_vindr_test(tmp_path, check_images=False)


def _chex_row(**labels) -> dict:
    row = dict.fromkeys(_load("credlib").CHEXPERT_MAP.values(), "")
    row.update(labels)
    return row


class TestMimic:
    @pytest.fixture
    def root(self, tmp_path):
        split = [
            {"dicom_id": "d1", "study_id": "50000001", "subject_id": "10000001", "split": "test"},
            {"dicom_id": "d2", "study_id": "50000001", "subject_id": "10000001", "split": "test"},
            {"dicom_id": "d3", "study_id": "50000002", "subject_id": "10000002", "split": "test"},
            {"dicom_id": "d4", "study_id": "50000003", "subject_id": "10000003", "split": "train"},
        ]
        meta = [
            {"dicom_id": "d1", "ViewPosition": "PA"},
            {"dicom_id": "d2", "ViewPosition": "LATERAL"},
            {"dicom_id": "d3", "ViewPosition": "AP"},
            {"dicom_id": "d4", "ViewPosition": "PA"},
        ]
        labels = [
            {"subject_id": "10000001", "study_id": "50000001",
             **_chex_row(Cardiomegaly="1.0", Edema="-1.0")},
            {"subject_id": "10000002", "study_id": "50000002",
             **_chex_row(Cardiomegaly="0.0")},
            {"subject_id": "10000003", "study_id": "50000003",
             **_chex_row(Cardiomegaly="1.0")},
        ]  # fmt: skip
        _csv(tmp_path / "mimic-cxr-2.0.0-split.csv.gz", split, gz=True)
        _csv(tmp_path / "mimic-cxr-2.0.0-metadata.csv.gz", meta, gz=True)
        _csv(tmp_path / "mimic-cxr-2.0.0-chexpert.csv.gz", labels, gz=True)
        rad = [{"study_id": "50000001", **_chex_row(Cardiomegaly="1.0", Pneumothorax="-1.0")}]
        _csv(tmp_path / "mimic-cxr-2.1.0-test-set-labeled.csv", rad)
        return tmp_path

    def test_test_split_frontal_only(self, cl, root):
        t = cl.read_mimic_test(root).set_index("image_id")
        assert sorted(t.index) == ["d1", "d3"]  # lateral e treino fora
        assert t.loc["d1", "paths"] == "files/p10/p10000001/s50000001/d1.jpg"
        assert t.loc["d1", "y_cardiomegaly"] == 1
        assert pd.isna(t.loc["d1", "y_pulmonary_edema"])  # -1 -> ausente
        assert t.loc["d3", "y_pulmonary_edema"] == 0  # vazio -> negativo (convenção)
        assert t.loc["d3", "patient_id"] == "10000002"

    def test_radiologist_study_unit(self, cl, root):
        t = cl.read_mimic_radiologist(root)
        assert list(t["image_id"]) == ["s50000001"]
        assert t.loc[0, "paths"] == "files/p10/p10000001/s50000001/d1.jpg"
        assert pd.isna(t.loc[0, "y_pneumothorax"])

    def test_download_list(self, cd, root):
        assert cd.mimic_test_image_list(root) == [
            "files/p10/p10000001/s50000001/d1.jpg",
            "files/p10/p10000002/s50000002/d3.jpg",
        ]


class TestChexpert:
    def test_valid(self, cl, tmp_path):
        base = "CheXpert-v1.0-small/valid/patient64541/study1"
        rows = [
            {"Path": f"{base}/view1_frontal.jpg", "Sex": "Male", "Age": "73",
             "Frontal/Lateral": "Frontal", "AP/PA": "AP", **_chex_row(Edema="1.0")},
            {"Path": f"{base}/view2_lateral.jpg", "Sex": "Male", "Age": "73",
             "Frontal/Lateral": "Lateral", "AP/PA": "", **_chex_row(Edema="1.0")},
        ]  # fmt: skip
        _csv(tmp_path / "valid.csv", rows)
        t = cl.read_chexpert_valid(tmp_path)
        assert len(t) == 1
        assert t.loc[0, "paths"] == "valid/patient64541/study1/view1_frontal.jpg"
        assert t.loc[0, "patient_id"] == "patient64541"
        assert t.loc[0, "sex"] == "M"
        assert t.loc[0, "y_pulmonary_edema"] == 1
        assert pd.isna(t.loc[0, "y_cardiomegaly"])  # vazio na validação = ausente

    def test_test_study_unit(self, cl, tmp_path):
        study = tmp_path / "test" / "patient64741" / "study1"
        study.mkdir(parents=True)
        for f in ("view1_frontal.jpg", "view2_frontal.jpg", "view3_lateral.jpg"):
            (study / f).write_bytes(b"x")
        gt = _csv(
            tmp_path / "groundtruth.csv",
            [
                {"Study": "CheXpert-v1.0/test/patient64741/study1",
                 **dict.fromkeys(cl.CHEXPERT_MAP.values(), "0"), "Cardiomegaly": "1"}
            ],
        )  # fmt: skip
        t = cl.read_chexpert_test(tmp_path, gt)
        assert t.loc[0, "image_id"] == "test/patient64741/study1"
        assert t.loc[0, "paths"].split(cl.PATH_SEP) == [
            "test/patient64741/study1/view1_frontal.jpg",
            "test/patient64741/study1/view2_frontal.jpg",
        ]
        assert t.loc[0, "y_cardiomegaly"] == 1


class TestRsna:
    def test_pneumonia_any_box(self, cl, tmp_path):
        rows = [
            {"patientId": "u1", "x": "1", "y": "1", "width": "2", "height": "2", "Target": "1"},
            {"patientId": "u1", "x": "5", "y": "5", "width": "2", "height": "2", "Target": "1"},
            {"patientId": "u2", "x": "", "y": "", "width": "", "height": "", "Target": "0"},
        ]
        _csv(tmp_path / "stage_2_train_labels.csv", rows)
        t = cl.read_rsna_pneumonia(tmp_path).set_index("image_id")
        assert t.loc["u1", "y_pneumonia"] == 1
        assert t.loc["u2", "y_pneumonia"] == 0
        assert t.loc["u1", "paths"] == "stage_2_train_images/u1.dcm"

    def test_pneumonia_does_not_fallback_to_other_annotations(self, cl, tmp_path):
        _csv(tmp_path / "stage_1_train_labels.csv", [{"patientId": "u1", "Target": 1}])
        _csv(tmp_path / "annotations.csv", [{"patientId": "u1", "Target": 1}])
        with pytest.raises(FileNotFoundError, match="stage_2_train_labels.csv"):
            cl.read_rsna_pneumonia(tmp_path)

    def test_mammo_selection_deterministic(self, cl, tmp_path):
        rows = []
        for p in range(20):
            for side in ("L", "R"):
                for view in ("CC", "MLO"):
                    rows.append(
                        {"site_id": "1", "patient_id": str(p), "image_id": f"{p}{side}{view}",
                         "laterality": side, "view": view, "age": "55",
                         "implant": "1" if p == 0 else "0",
                         "density": "" if p == 1 else "ABCD"[p % 4], "cancer": "0"}
                    )  # fmt: skip
        train = _csv(tmp_path / "train.csv", rows)
        a = cl.select_rsna_mammo(train, n_patients=10)
        b = cl.select_rsna_mammo(train, n_patients=10)
        assert a.equals(b)
        assert len(a) == 10
        assert set(a["view"]) == {"CC"}
        assert not {"0", "1"} & set(a["patient_id"])  # implante e sem densidade fora
        assert a["patient_id"].is_unique
        for r in a.itertuples():
            assert r.y_dense == (1.0 if r.density in "CD" else 0.0)
            assert r.paths == f"train_images/{r.patient_id}/{r.image_id}.dcm"


# --------------------------------------------------------------------------- predição
class TestPredictHelpers:
    def test_aggregate_max(self, cp):
        got = cp.aggregate_max([np.array([0.1, -2.0]), np.array([-1.0, 3.0])])
        assert got.tolist() == [0.1, 3.0]
        with pytest.raises(ValueError, match="sem imagem"):
            cp.aggregate_max([])

    def test_shards_partition(self, cp):
        t = pd.DataFrame({"image_id": [f"i{k}" for k in range(23)]})
        parts = [set(cp.shard_rows(t, k, 4)["image_id"]) for k in range(4)]
        assert set().union(*parts) == set(t["image_id"])
        assert sum(len(p) for p in parts) == 23

    def test_readers_cover_specs(self, cp, ce):
        assert set(cp.READERS) == set(ce.SPECS)


# --------------------------------------------------------------------------- conversão
class TestConvert:
    def test_only_mapped_manifest_labels(self, ce):
        mid = "xrv-densenet121-res224-pc"
        keys = [k for k, _ in ce.pairs(mid, "vindr-cxr-test")]
        assert "lung_lesion" not in keys  # o pc não tem a cabeça
        assert "fibrosis" in keys
        pred = pd.DataFrame(
            {
                "image_id": ["a", "b"],
                "patient_id": [1, 2],
                "view": [None, None],
                **{f"y_{k}": pd.array([1.0, None], dtype="Float64") for k in keys},
                **{f"logit_{k}": [0.5, -0.5] for k in keys},
                "logit_hernia": [0.0, 0.0],
            }
        )
        out = ce.convert_frame(pred, mid, "vindr-cxr-test")
        assert list(out["patient_id"]) == ["1", "2"]
        assert {c for c in out.columns if c.startswith("y_true__")} == {
            f"y_true__{k}" for k in keys
        }
        assert pd.isna(out.loc[1, "y_true__fibrosis"])  # ausente continua ausente
        assert "y_score__hernia" not in out.columns

    def test_missing_column_is_error(self, ce, cl):
        pred = pd.DataFrame({"image_id": ["a"], "patient_id": ["1"]})
        with pytest.raises(cl.DataError):
            ce.convert_frame(pred, "xrv-densenet121-res224-nih", "vindr-cxr-test")

    def test_mammo_evidence(self, cm):
        sel = pd.DataFrame(
            {"image_id": ["i1"], "patient_id": ["p1"], "site_id": ["1"], "age": [50.0],
             "view": ["CC"], "y_dense": [1.0]}
        )  # fmt: skip
        preds = pd.DataFrame(
            {"image_id": ["i1"], "applicable": [True], "s_A": [0.1], "s_B": [0.1],
             "s_C": [0.4], "s_D": [0.4]}
        )  # fmt: skip
        ev = cm.build_evidence(sel, preds)
        assert ev.loc[0, "y_score__density"] == pytest.approx(0.8)
        with pytest.raises(ValueError, match="sem predição"):
            cm.build_evidence(sel, preds.assign(image_id=["outra"]))
        with pytest.raises(ValueError, match="portão"):
            cm.build_evidence(sel, preds.assign(applicable=[False]))


# --------------------------------------------------------------------------- plano
@pytest.fixture(scope="module")
def jobs(ce):
    return ce.all_jobs([*ce.SPECS, ce.MAMMO], "pending", None)


class TestPlanItems:
    def test_jobs_validate_and_are_pending(self, jobs):
        from radiologyai.evidence.plan import PlanJob

        for raw in jobs:
            job = PlanJob.model_validate(raw)
            assert job.status in ("pending", "excluded")
            assert job.reason
            if job.status == "pending":
                assert "credenciamento do responsável" in job.reason
                assert job.weights
                assert job.training_data

    def test_reference_standards(self, jobs):
        ref = {j["id"].split("@")[1].split("#")[0]: j.get("reference_standard") for j in jobs}
        assert ref["vindr-cxr-test"] == "radiologist_adjudicated"
        assert ref["mimic-cxr-jpg-test"] == "report_nlp"
        assert ref["chexpert-valid"] == "radiologist_adjudicated"
        assert ref["chexpert-test"] == "radiologist_adjudicated"

    @pytest.mark.parametrize(
        ("model", "dataset", "expected"),
        [
            ("xrv-densenet121-res224-pc", "vindr-cxr", "none"),
            ("xrv-densenet121-res224-all", "vindr-cxr", "none"),
            ("xrv-densenet121-res224-chex", "chexpert-valid", "known"),
            ("xrv-densenet121-res224-all", "chexpert-valid", "known"),
            ("xrv-densenet121-res224-mimic_ch", "mimic-cxr", "known"),
            ("xrv-densenet121-res224-mimic_nb", "mimic-cxr", "known"),
            ("xrv-densenet121-res224-pc", "mimic-cxr", "none"),
            ("xrv-densenet121-res224-nih", "rsna-pneumonia", "known"),
            ("xrv-densenet121-res224-chex", "rsna-pneumonia", "none"),
        ],
    )
    def test_leakage_from_manifest_training(self, ce, model, dataset, expected):
        from radiologyai.evidence.leakage import assess_leakage

        training = ce.manifest(model)["training_data"]
        assert assess_leakage(dataset, training)[0] == expected

    def test_rsna_stage2_plan_matches_generator_and_lineage(self, ce):
        from radiologyai.evidence.leakage import assess_leakage

        generated = ce.all_jobs(["rsna-pneumonia-train"], "pending", None)
        data = yaml.safe_load((REPO / "evidence" / "measured" / "plan.yaml").read_text())
        planned = {j["id"]: j for j in data["jobs"] if "@rsna-pneumonia-train#" in j["id"]}
        leakage = {
            "pc": "none",
            "chex": "none",
            "mimic_nb": "none",
            "mimic_ch": "none",
            "all": "known",
            "nih": "known",
        }
        assert len(generated) == len(planned) == 6
        assert set(planned) == {j["id"] for j in generated}
        for job in generated:
            frozen = planned[job["id"]]
            assert job["status"] == frozen["status"] == "pending"
            assert job["dataset_id"] == frozen["dataset_id"] == "rsna-pneumonia"
            assert job["label"] == frozen["label"] == "pneumonia"
            assert job["reference_standard"] == frozen["reference_standard"] == "other"
            for key in ("reason", "population", "caveats", "training_data"):
                assert job[key] == frozen[key]
            assert "stage_2_train_labels.csv" in frozen["population"]
            assert "stage_2_train_images/<patientId>.dcm" in frozen["population"]
            assert "exclusivamente" in frozen["population"]
            expected = leakage[job["model_id"].removeprefix("xrv-densenet121-res224-")]
            training = frozen["training_data"]
            assert assess_leakage("rsna-pneumonia", training)[0] == expected
            # Reutilização para seleção de pesos nunca é externa, nem nos quatro
            # modelos sem sobreposição conhecida pela linhagem de treino.
            assert assess_leakage("rsna-pneumonia", training, ["nih-cxr14"])[0] == "known"

    def test_mammoscreen_excluded_density_pending(self, jobs):
        by_id = {j["id"]: j for j in jobs}
        assert by_id["mammoscreen@rsna-screening-mammo"]["status"] == "excluded"
        assert by_id["monai-breast-density@rsna-screening-mammo"]["status"] == "pending"

    def test_append_preserves_existing_and_refuses_duplicates(self, ce, tmp_path):
        plan = tmp_path / "plan.yaml"
        plan.write_text(
            "format: radiologyai.evidence/plan-v1\nprotocol_id: '2026-11-v1'\n"
            "preds_root: /x\njobs:\n  - id: velho\n    status: excluded\n    reason: r\n",
            encoding="utf-8",
        )
        new = ce.all_jobs(["chexpert-valid"], "pending", None)
        assert ce.append_to_plan(new, plan) == 0
        data = yaml.safe_load(plan.read_text(encoding="utf-8"))
        assert data["jobs"][0] == {"id": "velho", "status": "excluded", "reason": "r"}
        assert len(data["jobs"]) == 1 + len(new)
        assert ce.append_to_plan(new, plan) == 2

    def test_repo_plan_has_items_and_status_lists_them(self, jobs):
        from radiologyai.evidence.plan import load_plan

        plan = load_plan(REPO / "evidence" / "measured" / "plan.yaml")
        repo_ids = {j.id: j for j in plan.jobs}
        status = (REPO / "HONEST_STATUS.md").read_text(encoding="utf-8")
        for raw in jobs:
            assert raw["id"] in repo_ids, raw["id"]
            assert repo_ids[raw["id"]].status == raw["status"]
            if raw["status"] == "pending":
                assert raw["id"] in status, f"HONEST_STATUS.md omite {raw['id']}"

    def test_ids_markdown(self, ce, jobs):
        md = ce.ids_markdown(jobs)
        for j in jobs:
            assert (j["id"] in md) == (j["status"] == "pending")


# --------------------------------------------------------------------------- download
class TestDownload:
    @pytest.mark.parametrize("source", ["vindr-cxr", "mimic-cxr-jpg"])
    def test_missing_official_manifest_is_blocked(self, cd, tmp_path, monkeypatch, source):
        monkeypatch.setattr(cd, "_need", lambda _tool: None)
        monkeypatch.setattr(cd.Runner, "__call__", lambda *_a, **_kw: 1)
        with pytest.raises(SystemExit, match="SHA256SUMS"):
            cd.main([source, "--dest", str(tmp_path), "--user", "test"])
        assert not (tmp_path / "DOWNLOAD.json").exists()

    @pytest.mark.parametrize("failed_tool", ["azcopy", "curl"])
    def test_failed_transfer_does_not_publish_a_previous_receipt_as_current(
        self, cd, tmp_path, monkeypatch, failed_tool
    ):
        monkeypatch.setattr(cd, "_need", lambda _tool: None)
        monkeypatch.setenv("CHEXPERT_TEST_SAS_URL", "https://example.invalid/test")
        monkeypatch.setattr(cd.Runner, "__call__", lambda _self, cmd: int(cmd[0] == failed_tool))
        receipt = tmp_path / "DOWNLOAD.json"
        receipt.write_text("{}", encoding="utf-8")
        (tmp_path / "previous.jpg").write_bytes(b"synthetic")
        assert cd.main(["chexpert-test", "--dest", str(tmp_path)]) != 0
        assert not receipt.exists()
        assert (tmp_path / "DOWNLOAD.previous.json").read_text(encoding="utf-8") == "{}"

    def test_no_images_no_receipt(self, cd, tmp_path):
        (tmp_path / "empty.dcm").touch()
        with pytest.raises(SystemExit, match="nenhuma imagem"):
            cd._local_sums(tmp_path, "synthetic", "local")
        assert not (tmp_path / "DOWNLOAD.json").exists()

    def test_failed_kaggle_preserves_archive(self, cd, tmp_path, monkeypatch):
        archive = tmp_path / "partial.zip"
        archive.write_bytes(b"unfinished")
        monkeypatch.setattr(cd.Runner, "__call__", lambda *_a: 1)
        assert cd._kaggle(cd.Runner(False), "synthetic", tmp_path) == 1
        assert archive.read_bytes() == b"unfinished"

    def test_mammo_requires_each_selected_image(self, cd, tmp_path, monkeypatch):
        monkeypatch.setattr(cd, "_need", lambda _tool: None)
        monkeypatch.setattr(cd, "_kaggle", lambda *_a: 0)
        rows = pd.DataFrame({"paths": ["train_images/a.dcm", "train_images/b.dcm"]})
        monkeypatch.setattr(cd.credlib, "select_rsna_mammo", lambda _p: rows)
        (tmp_path / "train_images").mkdir()
        (tmp_path / "train_images/a.dcm").write_bytes(b"synthetic")
        assert cd.main(["rsna-mammo", "--dest", str(tmp_path)]) == 1
        assert not (tmp_path / "DOWNLOAD.json").exists()

    def test_wget_never_carries_password(self, cd, tmp_path):
        cmd = cd.wget_cmd("usuario", tmp_path, "https://physionet.org/files/vindr-cxr/1.0.0/")
        assert "--ask-password" in cmd
        assert "--cut-dirs=3" in cmd
        assert not any(c.startswith("--password") for c in cmd)

    def test_sas_url_masked_and_never_in_provenance(self, cd, cl, tmp_path, monkeypatch):
        secret = "https://conta.blob.core.windows.net/x?sv=2020&sig=SEGREDO"
        assert "SEGREDO" not in cl.mask_secret_url(secret)
        monkeypatch.setenv("CHEXPERT_SAS_URL", secret)
        run = cd.Runner(dry_run=True)
        run(["azcopy", "copy", secret, "/tmp/x"])
        assert all("SEGREDO" not in line for line in run.log)
        with pytest.raises(SystemExit, match="segredo"):
            cd.write_provenance(tmp_path, {"source": secret})
        assert not (tmp_path / "DOWNLOAD.json").exists()

    def test_safe_extract_rejects_traversal(self, cd, tmp_path):
        z = tmp_path / "a.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("../fora.txt", "x")
        with pytest.raises(SystemExit, match="inseguro"):
            cd.safe_extract(z, tmp_path / "out")

    @pytest.mark.parametrize(
        "dataset",
        ["vindr-cxr", "mimic-cxr-jpg", "chexpert-valid", "chexpert-test", "rsna-pneumonia",
         "rsna-mammo"],
    )  # fmt: skip
    def test_dry_run_runs_nothing(self, cd, dataset, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("PHYSIONET_USERNAME", "usuario")
        monkeypatch.setattr(cd.shutil, "which", lambda _name: None)
        monkeypatch.setattr(cd.subprocess, "run", lambda *_a, **_k: pytest.fail("executou"))
        assert cd.main([dataset, "--dry-run", "--dest", str(tmp_path / "d")]) == 0
        assert not (tmp_path / "d").exists()
        assert "$ " in capsys.readouterr().out


class TestFlip:
    @pytest.fixture
    def plan(self, ce, tmp_path):
        plan = tmp_path / "plan.yaml"
        plan.write_text(
            "format: radiologyai.evidence/plan-v1\nprotocol_id: '2026-11-v1'\n"
            f"preds_root: {tmp_path / 'preds'}\njobs:\n"
            "  - id: velho\n    status: excluded\n    reason: r\n",
            encoding="utf-8",
        )
        jobs = ce.all_jobs(["chexpert-valid", "chexpert-test"], "pending", None)
        assert ce.append_to_plan(jobs, plan) == 0
        return plan

    def _touch_preds(self, ce, root: Path, ds: str) -> None:
        for j in ce.all_jobs([ds], "pending", None):
            p = root / j["predictions"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")

    def test_flip_only_status_and_reason(self, ce, plan, tmp_path):
        from radiologyai.evidence.plan import load_plan

        before = yaml.safe_load(plan.read_text(encoding="utf-8"))["jobs"]
        assert ce.flip_to_measure(plan, ["chexpert-valid"], tmp_path / "preds") == 2
        self._touch_preds(ce, tmp_path / "preds", "chexpert-valid")
        assert ce.flip_to_measure(plan, ["chexpert-valid"], tmp_path / "preds") == 0
        after = yaml.safe_load(plan.read_text(encoding="utf-8"))["jobs"]
        assert len(after) == len(before)
        for b, a in zip(before, after, strict=True):
            if b["id"] != "velho" and "@chexpert-valid#" in b["id"]:
                assert a["status"] == "measure"
                assert {k: v for k, v in a.items() if k != "status"} == {
                    k: v for k, v in b.items() if k not in ("status", "reason")
                }
            else:
                assert a == b
        load_plan(plan)  # itens 'measure' válidos (pesos, treino, linhagem)

    def test_flip_refuses_key_outside_lineage(self, ce, plan, tmp_path, monkeypatch):
        from radiologyai.evidence import leakage

        datasets = dict(leakage.DATASETS)
        datasets.pop("chexpert-test")
        monkeypatch.setattr(leakage, "DATASETS", datasets)
        self._touch_preds(ce, tmp_path / "preds", "chexpert-test")
        before = plan.read_text(encoding="utf-8")
        assert ce.flip_to_measure(plan, ["chexpert-test"], tmp_path / "preds") == 2
        assert plan.read_text(encoding="utf-8") == before
