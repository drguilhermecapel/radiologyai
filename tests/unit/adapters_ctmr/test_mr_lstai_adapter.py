"""Adaptador LST-AI com um executável FALSO no lugar do processo filho (sem pesos, sem rede).

O falso (escrito em ``tmp_path``, nunca distribuído) lê o FLAIR, "segmenta" por
limiar e grava a máscara + JSON lateral como o filho real. Testa o que é do
adaptador: abstenção sem T1w/FLAIR, portão "sem crânio" (inclusive a face caudal
liberada pela afim até uma área anatômica máxima), ambiente sem rede,
conferência de versão/modo/grade/binariedade e o volume em mL na grade do FLAIR.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from cache_paths import MEDAI_CACHE
from ctmr_support import affine, meta

from radiologyai.analysis.adapters import mr_lstai_runner
from radiologyai.analysis.adapters.ct_totalseg import DEAD_PROXY
from radiologyai.analysis.adapters.mr_lstai import (
    VOLUME_KEY,
    LSTAIAdapter,
    LSTAIConfig,
    LSTAIRunError,
    caudal_face,
    device_arg,
    looks_skull_stripped,
)
from radiologyai.analysis.base import ModelInputs, ResolvedWeights
from radiologyai.analysis.manifest import load_manifest
from radiologyai.analysis.registry import PACKAGE_MANIFEST_DIR
from radiologyai.analysis.types import AbstentionReason, ImageData, ImageKind, Modality
from radiologyai.catalog.schema import ExamType
from radiologyai.errors import BackendUnavailableError, ManifestError

pytest.importorskip("nibabel")

FAKE_RUNNER = r"""
import argparse, json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np
p = argparse.ArgumentParser()
for name in ("--t1", "--flair", "--output-dir", "--temp", "--sidecar", "--expected-files",
             "--expect-version", "--device", "--threads", "--threshold", "--lesion-threshold"):
    p.add_argument(name)
p.add_argument("--clipping", nargs=2)
a = p.parse_args()
data_dir = Path(os.environ["LST_AI_DATA_DIR"])
dump = {k: os.environ.get(k) for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "ALL_PROXY",
        "NO_PROXY", "LST_AI_DATA_DIR", "LST_AI_SKIP_FASTSURFER", "OMP_NUM_THREADS", "HOME")}
dump["argv"] = sys.argv[1:]
dump["data_files"] = sorted(q.relative_to(data_dir).as_posix() for q in data_dir.rglob("*")
                            if q.is_file())
dump["expected"] = json.loads(Path(a.expected_files).read_text())
Path(os.environ["FAKE_ENV_OUT"]).write_text(json.dumps(dump))
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "fail":
    print("falha simulada do filho", file=sys.stderr)
    sys.exit(3)
img = nib.load(a.flair)
data = np.asarray(img.dataobj)
seg = (data > 500).astype(np.uint8)
aff = img.affine.copy()
if mode == "badshape":
    seg = seg[:-1]
if mode == "badaffine":
    aff[0, 3] += 5.0
if mode == "nonbinary":
    seg = seg * 2
out = Path(a.output_dir)
out.mkdir(parents=True, exist_ok=True)
nib.save(nib.Nifti1Image(seg, aff), str(out / "space-flair_seg-lst.nii.gz"))
Path(a.sidecar).write_text(json.dumps({
    "lst_ai_version": os.environ.get("FAKE_VERSION", a.expect_version),
    "mode": os.environ.get("FAKE_RUN_MODE", "segment_only+stripped"),
}))
"""

SP = (1.0, 1.0, 1.0)
SHAPE = (40, 60, 50)
LESION_VOXELS = 4 * 5 * 6


def _manifest():
    return load_manifest(PACKAGE_MANIFEST_DIR / "lst-ai.yaml")[0]


def _brain(lesion: bool = False, border: bool = False) -> np.ndarray:
    vol = np.zeros(SHAPE, dtype=np.float32)
    vol[5:35, 8:52, 6:44] = 200.0  # "encéfalo" sem crânio, zero fora dele
    if lesion:
        vol[15:19, 20:25, 20:26] = 900.0  # hiperintensidade de volume conhecido
    if border:
        vol[:, 0, :] = 10.0  # fundo não zerado (imagem com crânio / sem BET)
    return vol


def _image(pixels: np.ndarray, role: str, *, geometry: bool = True, age: float = 40.0) -> ImageData:
    return ImageData(
        pixels=pixels.astype(np.float32),
        kind=ImageKind.VOLUME,
        modality=Modality.MR,
        meta=meta(patient_age_years=age, sequence_role=role),
        spacing_mm=SP if geometry else None,
        affine_lps=affine(SP) if geometry else None,
        value_range=(0.0, 4095.0),
    )


def _inputs(t1: ImageData | None, flair: ImageData | None) -> ModelInputs:
    images: list[ImageData] = []
    roles: dict[str, int] = {}
    for role, img in (("t1", t1), ("flair", flair)):
        if img is not None:
            roles[role] = len(images)
            images.append(img)
    return ModelInputs(images=tuple(images), exam_type=ExamType.MR_BRAIN, roles=roles)


def _bundle(tmp_path: Path, manifest, skip: str | None = None) -> ResolvedWeights:
    root = tmp_path / "lst_data.extracted"
    for rel in manifest.config["bundle_files"]:
        if rel == skip:
            continue
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rel.encode())
    return ResolvedWeights(files={"lst_data": root}, sha256={"lst_data": "0" * 64})


@pytest.fixture
def fake_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / "fake_lstai.py"
    script.write_text(FAKE_RUNNER, encoding="utf-8")
    env_out = tmp_path / "env.json"
    monkeypatch.setenv("FAKE_ENV_OUT", str(env_out))
    monkeypatch.setattr(LSTAIAdapter, "command", (sys.executable, str(script)))
    return env_out


def _adapter(tmp_path: Path) -> LSTAIAdapter:
    manifest = _manifest()
    adapter = LSTAIAdapter(manifest)
    adapter.load(_bundle(tmp_path, manifest), "cpu")
    return adapter


class TestManifest:
    def test_planned_with_adapter_and_pinned_official_bundle(self):
        m = _manifest()
        assert m.status == "planned"
        assert "Não roda de verdade" in (m.planned_reason or "")
        assert m.adapter == "radiologyai.analysis.adapters.mr_lstai:LSTAIAdapter"
        (w,) = m.weights
        assert w.url.startswith("https://github.com/CompImg/LST-AI/releases/download/")
        assert w.extract == "zip"
        assert w.sha256
        assert w.bytes > 0
        assert not w.unsafe_pickle
        assert m.inputs.roles == ("t1", "flair")
        assert any("nunca 'esclerose múltipla'" in lim for lim in m.limitations)
        LSTAIAdapter(m)  # config coerente com o adaptador

    def test_bundle_lists_three_checkpoints_and_atlas(self):
        files = set(_manifest().config["bundle_files"])
        assert {f"model/UNet3D_MS_final_mdl{v}.pt" for v in "ABC"} <= files
        assert "atlas/sub-mni152_space-mni_t1bet.nii.gz" in files


class TestApplicability:
    def _report(self, t1, flair, tmp_path):
        return _adapter(tmp_path).applicability(_inputs(t1, flair))

    @pytest.mark.usefixtures("fake_runner")
    def test_ok_pair(self, tmp_path):
        rep = self._report(_image(_brain(), "t1"), _image(_brain(True), "flair"), tmp_path)
        assert rep.applicable, rep.reasons

    @pytest.mark.usefixtures("fake_runner")
    @pytest.mark.parametrize("missing", ["t1", "flair"])
    def test_abstains_without_t1_or_flair(self, tmp_path, missing):
        t1 = None if missing == "t1" else _image(_brain(), "t1")
        flair = None if missing == "flair" else _image(_brain(True), "flair")
        rep = self._report(t1, flair, tmp_path)
        assert not rep.applicable
        assert AbstentionReason.MISSING_INPUT in rep.reasons
        check = next(c for c in rep.checks if c.name == "required_roles")
        assert check.value == missing

    @pytest.mark.usefixtures("fake_runner")
    def test_abstains_without_geometry(self, tmp_path):
        rep = self._report(
            _image(_brain(), "t1"), _image(_brain(True), "flair", geometry=False), tmp_path
        )
        assert AbstentionReason.GEOMETRY in rep.reasons

    @pytest.mark.usefixtures("fake_runner")
    def test_abstains_when_not_skull_stripped(self, tmp_path):
        rep = self._report(_image(_brain(border=True), "t1"), _image(_brain(), "flair"), tmp_path)
        assert not rep.applicable
        assert AbstentionReason.ACQUISITION in rep.reasons
        failed = [c.name for c in rep.checks if not c.passed]
        assert failed == ["skull_stripped[t1]"]

    @pytest.mark.usefixtures("fake_runner")
    def test_abstains_on_too_few_slices(self, tmp_path):
        thin = _brain()[:10]
        thin[0] = 0.0
        thin[-1] = 0.0
        rep = self._report(_image(thin, "t1"), _image(_brain(), "flair"), tmp_path)
        assert AbstentionReason.INPUT in rep.reasons

    @pytest.mark.usefixtures("fake_runner")
    def test_abstains_on_minor(self, tmp_path):
        rep = self._report(
            _image(_brain(), "t1", age=12.0), _image(_brain(), "flair", age=12.0), tmp_path
        )
        assert AbstentionReason.POPULATION in rep.reasons

    def test_skull_stripped_heuristic(self):
        ok, vol, _ = looks_skull_stripped(_image(_brain(), "t1"), 2500.0)
        assert ok
        assert vol == pytest.approx(30 * 44 * 38 / 1000.0, abs=0.1)
        assert not looks_skull_stripped(_image(_brain(border=True), "t1"), 2500.0)[0]
        assert not looks_skull_stripped(_image(_brain(), "t1"), 10.0)[0]  # grande demais
        assert not looks_skull_stripped(_image(np.zeros(SHAPE), "t1"), 2500.0)[0]


# --------------------------------------------------------------------------- face caudal
CAUDAL = {"caudal_face_max_cm2": 30.0, "axis_min_abs_cos": 0.9}  # valores do manifesto


def _oriented(pixels: np.ndarray, aff: np.ndarray | None, sp=SP) -> ImageData:
    return ImageData(
        pixels=pixels.astype(np.float32),
        kind=ImageKind.VOLUME,
        modality=Modality.MR,
        meta=meta(patient_age_years=40.0, sequence_role="t1"),
        spacing_mm=sp,
        affine_lps=aff,
        value_range=(0.0, 4095.0),
    )


def _brainstem_exit(vol: np.ndarray | None = None) -> np.ndarray:
    """Encéfalo sem crânio cujo "tronco" (10 x 10 mm = 1 cm²) sai pela fatia 0."""
    vol = _brain() if vol is None else vol
    vol[0:5, 25:35, 20:30] = 200.0
    return vol


class TestCaudalFace:
    def test_manifest_pins_anatomical_thresholds(self):
        cfg = LSTAIConfig.model_validate(_manifest().config)
        assert cfg.stripped_max_nonzero_ml == 2500.0
        assert cfg.stripped_caudal_face_max_cm2 == CAUDAL["caudal_face_max_cm2"]
        assert cfg.stripped_axis_min_abs_cos == CAUDAL["axis_min_abs_cos"]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("stripped_caudal_face_max_cm2", 80.0),  # secção de pescoço: nunca liberada
            ("stripped_caudal_face_max_cm2", -1.0),
            ("stripped_axis_min_abs_cos", 0.7),  # <= 1/sqrt(2): dois eixos candidatos
            ("stripped_axis_min_abs_cos", 1.1),
        ],
    )
    def test_config_rejects_out_of_anatomy_thresholds(self, field, value):
        raw = {**_manifest().config, field: value}
        with pytest.raises(ValueError, match=field):
            LSTAIConfig.model_validate(raw)

    def test_caudal_face_read_from_affine_not_axis_order(self):
        assert caudal_face(_oriented(_brain(), affine(SP)), 0.9) == (0, 0)
        flipped = affine(SP)
        flipped[2, 2] = -1.0  # índice de corte cresce para baixo: caudal é a última fatia
        assert caudal_face(_oriented(_brain(), flipped), 0.9) == (0, -1)
        permuted = np.zeros((4, 4))
        permuted[3, 3] = 1.0
        permuted[:3, 0] = (0.0, 0.0, 1.0)  # coluna (eixo de pixels 2) vai para S
        permuted[:3, 1] = (1.0, 0.0, 0.0)
        permuted[:3, 2] = (0.0, 1.0, 0.0)
        assert caudal_face(_oriented(_brain(), permuted), 0.9) == (2, 0)

    def test_stripped_brain_with_caudal_exit_passes(self):
        ok, vol, why = looks_skull_stripped(
            _oriented(_brainstem_exit(), affine(SP)), 2500.0, **CAUDAL
        )
        assert ok, why
        assert vol > 0

    def test_default_call_stays_strict(self):
        img = _oriented(_brainstem_exit(), affine(SP))
        assert not looks_skull_stripped(img, 2500.0)[0]

    def test_same_signal_on_superior_face_fails(self):
        flipped = affine(SP)
        flipped[2, 2] = -1.0  # agora a fatia 0 é a SUPERIOR
        ok, _, why = looks_skull_stripped(_oriented(_brainstem_exit(), flipped), 2500.0, **CAUDAL)
        assert not ok
        assert "não é a caudal" in why

    @pytest.mark.parametrize(
        "face",
        [
            (slice(None), 0, slice(None)),
            (slice(None), -1, slice(None)),
            (slice(None), slice(None), 0),
            (slice(None), slice(None), -1),
            (-1, slice(None), slice(None)),
        ],
    )
    def test_signal_on_lateral_or_superior_face_fails(self, face):
        vol = _brainstem_exit()
        vol[face] = 10.0
        ok, _, why = looks_skull_stripped(_oriented(vol, affine(SP)), 2500.0, **CAUDAL)
        assert not ok
        assert "não é a caudal" in why

    def test_large_inferior_face_area_neck_fails(self):
        vol = np.zeros((40, 120, 100), dtype=np.float32)
        vol[0:30, 10:110, 10:90] = 200.0  # face caudal com 100 x 80 mm = 80 cm² (pescoço)
        ok, _, why = looks_skull_stripped(_oriented(vol, affine(SP)), 2500.0, **CAUDAL)
        assert not ok
        assert "face caudal" in why
        small = np.zeros((40, 120, 100), dtype=np.float32)
        small[0:30, 50:60, 40:50] = 200.0  # mesma grade, 1 cm² na face caudal
        assert looks_skull_stripped(_oriented(small, affine(SP)), 2500.0, **CAUDAL)[0]

    def test_caudal_area_uses_in_plane_spacing(self):
        sp = (1.0, 2.0, 2.0)  # 100 voxels na face caudal = 400 mm² = 4 cm²
        vol = _brainstem_exit()
        assert looks_skull_stripped(
            _oriented(vol, affine(sp), sp=sp), 2500.0, caudal_face_max_cm2=4.0
        )[0]
        assert not looks_skull_stripped(
            _oriented(vol, affine(sp), sp=sp), 2500.0, caudal_face_max_cm2=3.9
        )[0]

    def test_unknown_orientation_stays_strict(self):
        ok, _, why = looks_skull_stripped(_oriented(_brainstem_exit(), None), 2500.0, **CAUDAL)
        assert not ok
        assert "regra estrita" in why
        oblique = np.eye(4)
        c = s_ = np.sqrt(0.5)  # eixos da grade a 45 graus do craniocaudal
        oblique[1:3, 1:3] = [[c, -s_], [s_, c]]
        assert caudal_face(_oriented(_brain(), oblique), 0.9) is None
        assert not looks_skull_stripped(_oriented(_brainstem_exit(), oblique), 2500.0, **CAUDAL)[0]

    def test_volume_limit_still_applies_with_caudal_exit(self):
        img = _oriented(_brainstem_exit(), affine(SP))
        assert not looks_skull_stripped(img, 10.0, **CAUDAL)[0]

    @pytest.mark.usefixtures("fake_runner")
    def test_applicability_accepts_caudal_exit_with_manifest_config(self, tmp_path):
        t1 = _image(_brainstem_exit(), "t1")
        flair = _image(_brainstem_exit(_brain(True)), "flair")
        rep = _adapter(tmp_path).applicability(_inputs(t1, flair))
        assert rep.applicable, rep.reasons


class TestLSTAIOffline:
    def test_child_env_is_offline_and_sees_only_verified_bundle(self, fake_runner, tmp_path):
        adapter = _adapter(tmp_path)
        adapter.predict(_inputs(_image(_brain(), "t1"), _image(_brain(True), "flair")))
        env = json.loads(fake_runner.read_text())
        assert env["HTTPS_PROXY"] == env["HTTP_PROXY"] == env["https_proxy"] == DEAD_PROXY
        assert env["ALL_PROXY"] == DEAD_PROXY
        assert env["NO_PROXY"] == ""
        assert env["LST_AI_SKIP_FASTSURFER"] == "1"
        assert env["OMP_NUM_THREADS"] == "2"
        assert sorted(env["expected"]) == env["data_files"]
        argv = env["argv"]
        assert argv[argv.index("--expect-version") + 1] == "2.0.0"
        assert argv[argv.index("--device") + 1] == "cpu"
        assert argv[argv.index("--threshold") + 1] == "0.5"
        data_dir = Path(env["LST_AI_DATA_DIR"])
        adapter.unload()
        assert not data_dir.exists()

    def test_load_without_env_python_is_backend_unavailable(self, tmp_path, monkeypatch):
        monkeypatch.setattr(LSTAIAdapter, "command", None)
        monkeypatch.delenv("MEDAI_LSTAI_PYTHON", raising=False)
        manifest = _manifest()
        with pytest.raises(BackendUnavailableError, match="MEDAI_LSTAI_PYTHON"):
            LSTAIAdapter(manifest).load(_bundle(tmp_path, manifest), "cpu")
        monkeypatch.setenv("MEDAI_LSTAI_PYTHON", str(tmp_path / "nao-existe"))
        with pytest.raises(BackendUnavailableError, match="ausente"):
            LSTAIAdapter(manifest).load(_bundle(tmp_path, manifest), "cpu")

    @pytest.mark.usefixtures("fake_runner")
    def test_load_refuses_incomplete_bundle(self, tmp_path):
        manifest = _manifest()
        with pytest.raises(ManifestError, match="mdlB"):
            LSTAIAdapter(manifest).load(
                _bundle(tmp_path, manifest, skip="model/UNet3D_MS_final_mdlB.pt"), "cpu"
            )

    def test_device_arg(self):
        assert device_arg("cpu") == "cpu"
        assert device_arg("cuda") == "0"
        assert device_arg("cuda:1") == "1"
        assert device_arg("mps") == "cpu"


@pytest.mark.usefixtures("fake_runner")
class TestLSTAIOutputChecks:
    def test_volume_in_ml_on_flair_grid(self, tmp_path):
        adapter = _adapter(tmp_path)
        t1 = _image(_brain(), "t1")
        flair = _image(_brain(lesion=True), "flair")
        out = adapter.predict(_inputs(t1, flair))
        (lm,) = out.labelmaps
        assert lm.array.shape == SHAPE
        assert lm.labels == {1: "lesion"}
        assert lm.image_idx == 1
        (vol,) = out.measurements
        assert vol.key == VOLUME_KEY
        assert vol.unit == "mL"
        assert vol.image_idx == 1
        assert vol.value == pytest.approx(LESION_VOXELS / 1000.0)
        assert vol.preconditions["n_components"] == "1"
        assert "não é diagnóstico de esclerose múltipla" in (vol.note or "")
        assert out.extras["runner"]["lst_ai_version"] == "2.0.0"

    def test_no_lesion_is_zero_ml(self, tmp_path):
        out = _adapter(tmp_path).predict(_inputs(_image(_brain(), "t1"), _image(_brain(), "flair")))
        assert out.measurements[0].value == 0.0
        assert out.measurements[0].preconditions["n_components"] == "0"

    @pytest.mark.parametrize(
        ("env", "value", "match"),
        [
            ("FAKE_MODE", "fail", "código 3"),
            ("FAKE_VERSION", "2.0.0rc1", "manifesto fixa 2.0.0"),
            ("FAKE_RUN_MODE", "default", "modo divergente"),
            ("FAKE_MODE", "badshape", "grade da máscara"),
            ("FAKE_MODE", "badaffine", "afim da máscara"),
            ("FAKE_MODE", "nonbinary", "não binária"),
        ],
    )
    def test_child_failures_raise(self, tmp_path, monkeypatch, env, value, match):
        monkeypatch.setenv(env, value)
        adapter = _adapter(tmp_path)
        with pytest.raises(LSTAIRunError, match=match):
            adapter.predict(_inputs(_image(_brain(), "t1"), _image(_brain(True), "flair")))

    def test_predict_before_load_raises(self):
        adapter = LSTAIAdapter(_manifest())
        with pytest.raises(LSTAIRunError, match="não carregado"):
            adapter.run_lstai(_image(_brain(), "t1"), _image(_brain(), "flair"))


class TestRunnerPreflight:
    """O script do filho, rodado com o python do projeto (sem lst-ai instalado)."""

    def test_always_segment_only_and_stripped(self, tmp_path):
        args = mr_lstai_runner.argparse.Namespace(
            t1="t1.nii.gz",
            flair="f.nii.gz",
            output_dir=tmp_path,
            temp=tmp_path / "t",
            device="cpu",
            threads=2,
            threshold=0.5,
            lesion_threshold=0,
            clipping=(0.5, 99.5),
        )
        argv = mr_lstai_runner.lst_argv(args, Path("/env/bin/lst"))
        assert "--segment_only" in argv
        assert "--stripped" in argv
        assert "--annotate_only" not in argv
        assert "--fast-mode" not in argv
        assert argv[argv.index("--clipping") + 1 : argv.index("--clipping") + 3] == ["0.5", "99.5"]

    def test_data_dir_checked_file_by_file(self, tmp_path):
        (tmp_path / "model").mkdir()
        good = tmp_path / "model" / "a.pt"
        good.write_bytes(b"abc")
        digest = mr_lstai_runner.sha256_file(good)
        mr_lstai_runner.check_data_dir(tmp_path, {"model/a.pt": digest})
        with pytest.raises(SystemExit, match="ausente"):
            mr_lstai_runner.check_data_dir(tmp_path, {"model/b.pt": digest})
        with pytest.raises(SystemExit, match="divergente"):
            mr_lstai_runner.check_data_dir(tmp_path, {"model/a.pt": "0" * 64})
        with pytest.raises(SystemExit, match="vazia"):
            mr_lstai_runner.check_data_dir(tmp_path, {})

    def test_version_must_match(self, monkeypatch):
        monkeypatch.setattr(mr_lstai_runner.importlib.metadata, "version", lambda _: "2.0.0rc1")
        with pytest.raises(SystemExit, match="manifesto fixa 2.0.0"):
            mr_lstai_runner.check_version("2.0.0")
        assert mr_lstai_runner.check_version("2.0.0rc1") == "2.0.0rc1"

    def test_refuses_when_hdbet_installed(self, monkeypatch):
        real = mr_lstai_runner.importlib.util.find_spec
        monkeypatch.setattr(
            mr_lstai_runner.importlib.util,
            "find_spec",
            lambda name: object() if name == "brainles_hd_bet" else real(name),
        )
        with pytest.raises(SystemExit, match="--stripped"):
            mr_lstai_runner.check_no_hdbet()

    def test_main_refuses_without_data_dir(self, tmp_path, monkeypatch):
        monkeypatch.delenv("LST_AI_DATA_DIR", raising=False)
        exp = tmp_path / "e.json"
        exp.write_text("{}")
        with pytest.raises(SystemExit, match="download é proibido"):
            mr_lstai_runner.main(
                [
                    "--t1",
                    "a",
                    "--flair",
                    "b",
                    "--output-dir",
                    str(tmp_path),
                    "--temp",
                    str(tmp_path),
                    "--sidecar",
                    str(tmp_path / "s.json"),
                    "--expected-files",
                    str(exp),
                    "--expect-version",
                    "2.0.0",
                    "--check-only",
                ]
            )


LST_ZIP = MEDAI_CACHE / "weights/registry/lst-ai/lst_data.zip"
LST_PYTHON = MEDAI_CACHE / "envs/lst-ai/bin/python"


@pytest.mark.skipif(
    not (LST_ZIP.is_file() and LST_PYTHON.is_file()),
    reason="pacote de pesos ou ambiente do LST-AI ausente do cache",
)
def test_real_bundle_and_env_pass_preflight(tmp_path):
    """Pesos reais: sha256 do zip e dos membros = manifesto; o filho real aceita o ambiente."""
    import subprocess

    from radiologyai.analysis.registry import safe_extract, sha256_file

    manifest = _manifest()
    (w,) = manifest.weights
    assert LST_ZIP.stat().st_size == w.bytes
    assert sha256_file(LST_ZIP) == w.sha256
    data = tmp_path / "data"
    safe_extract(LST_ZIP, data, "zip", model_id="lst-ai")
    files = manifest.config["bundle_files"]
    for rel, digest in files.items():
        assert sha256_file(data / rel) == digest, rel
    exp = tmp_path / "expected.json"
    exp.write_text(json.dumps(files))
    side = tmp_path / "side.json"
    env = {"PATH": "/usr/bin:/bin", "LST_AI_DATA_DIR": str(data), "HTTPS_PROXY": DEAD_PROXY}
    subprocess.run(  # noqa: S603 - executável do cache local, argumentos fixos
        [
            str(LST_PYTHON),
            "-I",
            str(Path(mr_lstai_runner.__file__)),
            *("--t1", "x", "--flair", "y", "--output-dir", str(tmp_path / "o")),
            *("--temp", str(tmp_path / "t"), "--sidecar", str(side)),
            *("--expected-files", str(exp), "--expect-version", "2.0.0", "--check-only"),
        ],
        env=env,
        check=True,
        timeout=300,
    )
    assert json.loads(side.read_text())["lst_ai_version"] == "2.0.0"
