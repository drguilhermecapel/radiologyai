"""Adaptador do bundle MONAI ``brats_mri_segmentation`` com redes FALSAS (sem pesos, sem rede).

Testa o que é do adaptador: ordem dos canais, orientação (ida e volta sem reamostrar),
normalização ``nonzero`` por canal, portões do contrato de entrada (4 sequências, 1 mm,
eixos alinhados, co-registro, sem crânio), três máscaras binárias independentes com os
nomes ``TC``, ``WT`` e ``ET`` na grade de entrada, volumes em mL e a conferência do sha256
antes de desserializar. O teste com os pesos reais só confere a carga estrita e é pulado
quando o cache não os tem.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cache_paths import MEDAI_CACHE

from radiologyai.analysis.base import ModelInputs, ResolvedWeights
from radiologyai.analysis.manifest import load_manifest
from radiologyai.analysis.registry import PACKAGE_MANIFEST_DIR
from radiologyai.analysis.types import AbstentionReason, ImageData, ImageKind, ImageMeta, Modality
from radiologyai.catalog.schema import ExamType
from radiologyai.errors import IntegrityCheckError, ManifestError

# Sem ``importorskip`` no módulo: o pulo na importação deixaria o arquivo fora de
# ``sys.modules`` e reprovaria ``test_todo_arquivo_de_teste_foi_importado`` no CI sem [ml].
HAS_ML = all(importlib.util.find_spec(m) is not None for m in ("torch", "monai"))
pytestmark = pytest.mark.skipif(not HAS_ML, reason="requer torch e monai (extra [ml])")
if HAS_ML:
    import torch

from radiologyai.analysis.adapters.mr_brats import (  # noqa: E402
    CHANNEL_ROLES,
    REGIONS,
    BratsConfig,
    MonaiBratsAdapter,
    SegResNetSpec,
    from_network_order,
    lps_axes,
    normalize_nonzero_channelwise,
    to_network_order,
    volume_key,
)

REAL_WEIGHTS = MEDAI_CACHE / "weights" / "registry" / "monai-brats" / "model.pt"
SHAPE = (40, 48, 56)  # (Z, Y, X) pequeno; ROI reduzida só nos testes


def _manifest(**config: Any):
    manifest = load_manifest(PACKAGE_MANIFEST_DIR / "monai-brats.yaml")[0]
    merged = {**manifest.config, "roi_size": [32, 32, 32], **config}
    return manifest.model_copy(update={"config": merged})


def _brain(shape: tuple[int, int, int] = SHAPE) -> np.ndarray:
    z, y, x = np.meshgrid(*(np.arange(n, dtype=np.float32) for n in shape), indexing="ij")
    c = [(n - 1) / 2 for n in shape]
    r = [0.38 * n for n in shape]
    return ((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2 <= 1.0


def _image(
    pixels: np.ndarray,
    role: str,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    affine: np.ndarray | None = None,
    age: float | None = 50.0,
    with_affine: bool = True,
) -> ImageData:
    if affine is None:
        affine = np.diag([spacing[2], spacing[1], spacing[0], 1.0])  # i->L, j->P, k->S
    meta = ImageMeta.model_validate(
        {
            "source_format": "nifti",
            "content_sha256": "0" * 64,
            "sequence_role": role,
            "patient_age_years": age,
        }
    )
    return ImageData(
        pixels=pixels.astype(np.float32),
        kind=ImageKind.VOLUME,
        modality=Modality.MR,
        meta=meta,
        spacing_mm=spacing,
        affine_lps=affine if with_affine else None,
        value_range=(0.0, 4096.0),
    )


def _inputs(images: dict[str, ImageData]) -> ModelInputs:
    roles = list(images)
    return ModelInputs(
        images=tuple(images[r] for r in roles),
        exam_type=ExamType.MR_BRAIN,
        roles={r: i for i, r in enumerate(roles)},
    )


def _four(shape: tuple[int, int, int] = SHAPE, **kw: Any) -> dict[str, ImageData]:
    brain = _brain(shape)
    out = {}
    for level, role in enumerate(CHANNEL_ROLES, start=1):
        px = np.where(brain, 100.0 * level, 0.0)
        out[role] = _image(px, role, **kw)
    return out


if HAS_ML:

    class _ChannelEcho(torch.nn.Module):
        """Rede falsa: logit do canal ``c`` = 10 x entrada normalizada do canal ``c`` - 1.

        O fundo (0 após a normalização ``nonzero``) e o preenchimento da janela ficam em
        logit -1 (sigmoide < 0,5); só voxels acima da média do canal passam do limiar.
        """

        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :3] * 10.0 - 1.0


def _loaded(model: torch.nn.Module | None = None, **config: Any) -> MonaiBratsAdapter:
    adapter = MonaiBratsAdapter(_manifest(**config))
    adapter._model = (model or _ChannelEcho()).eval()
    adapter.loaded = True
    return adapter


# --------------------------------------------------------------------------- contrato
def test_channel_and_region_order_follow_bundle_metadata():
    manifest = load_manifest(PACKAGE_MANIFEST_DIR / "monai-brats.yaml")[0]
    assert CHANNEL_ROLES == ("t1c", "t1", "t2", "flair")  # channel_def 0..3
    assert REGIONS == ("TC", "WT", "ET")  # pred_classes 0..2
    assert tuple(manifest.inputs.roles) == CHANNEL_ROLES
    cfg = BratsConfig.model_validate(manifest.config)
    assert cfg.network == SegResNetSpec()
    assert cfg.roi_size == (240, 240, 160)
    assert (cfg.sw_batch_size, cfg.overlap, cfg.threshold) == (1, 0.5, 0.5)
    assert volume_key("TC") == "glioma_tc_volume_ml"


def test_manifest_role_order_mismatch_is_rejected():
    manifest = _manifest()
    wrong = manifest.inputs.model_copy(update={"roles": ("t1", "t1c", "t2", "flair")})
    with pytest.raises(ManifestError, match="ordem dos canais"):
        MonaiBratsAdapter(manifest.model_copy(update={"inputs": wrong}))


# --------------------------------------------------------------------------- orientação
def test_brats_grid_is_plain_nifti_transpose():
    px = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    img = _image(px, "t1c")
    axes = lps_axes(img, 0.99)
    assert axes == ((2, 1), (1, 1), (0, 1))
    net = to_network_order(px, axes)
    assert np.array_equal(net, np.transpose(px, (2, 1, 0)))
    assert np.array_equal(from_network_order(net, axes), px)


@pytest.mark.parametrize(
    "columns",
    [
        ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),  # x para a direita (R)
        ((0, 1, 0), (1, 0, 0), (0, 0, -1)),  # eixos trocados e cortes de cima para baixo
        ((0, 0, 1), (-1, 0, 0), (0, -1, 0)),  # sagital
    ],
)
def test_reorientation_round_trip_and_anatomy(columns):
    px = np.zeros(SHAPE, dtype=np.float32)
    aff = np.eye(4)
    for k, col in enumerate(columns):
        aff[:3, k] = col
    px[3, 5, 7] = 1.0  # voxel (x=7, y=5, z=3)
    img = _image(px, "t1c", affine=aff)
    axes = lps_axes(img, 0.99)
    assert axes is not None
    net = to_network_order(px, axes)
    # na ordem da rede o índice cresce com L, P e S a partir do canto de menor coordenada
    rot = aff[:3, :3]
    size = np.array(SHAPE[::-1], dtype=float) - 1  # (x, y, z)
    mins = np.minimum(rot * size[None, :], 0.0).sum(axis=1)
    pos = rot @ np.array([7.0, 5.0, 3.0])
    expected = tuple(int(round(v)) for v in pos - mins)
    assert tuple(int(i) for i in np.argwhere(net == 1.0)[0]) == expected
    assert net.shape == tuple(int(round(e)) + 1 for e in np.abs(rot) @ size)
    assert np.array_equal(from_network_order(net, axes), px)


def test_oblique_or_missing_affine_has_no_axes():
    px = np.zeros(SHAPE, dtype=np.float32)
    theta = np.deg2rad(20)
    aff = np.eye(4)
    aff[:3, 0] = (np.cos(theta), np.sin(theta), 0.0)
    aff[:3, 1] = (-np.sin(theta), np.cos(theta), 0.0)
    assert lps_axes(_image(px, "t1c", affine=aff), 0.99) is None
    assert lps_axes(_image(px, "t1c", with_affine=False), 0.99) is None


# --------------------------------------------------------------------------- normalização
def test_normalize_nonzero_channelwise_keeps_background_zero():
    brain = _brain()
    ramp = np.arange(brain.size, dtype=np.float32).reshape(brain.shape) % 7
    ch = np.stack([np.where(brain, 50.0 + 3 * i + ramp * (i + 1), 0.0) for i in range(4)])
    out = normalize_nonzero_channelwise(torch.from_numpy(ch.astype(np.float32)))
    arr = np.asarray(out)
    assert np.all(arr[:, ~brain] == 0.0)
    for c in range(4):
        vals = arr[c][brain]
        assert abs(float(vals.mean())) < 1e-4
        assert abs(float(vals.std()) - 1.0) < 1e-3  # desvio populacional, como o MONAI


# --------------------------------------------------------------------------- portões
def test_applicable_on_contract_input():
    qa = MonaiBratsAdapter(_manifest()).applicability(_inputs(_four()))
    assert qa.applicable, qa.reasons


def test_missing_sequence_abstains():
    images = _four()
    del images["t2"]
    qa = MonaiBratsAdapter(_manifest()).applicability(_inputs(images))
    assert not qa.applicable
    assert AbstentionReason.MISSING_INPUT in qa.reasons


def test_non_1mm_spacing_abstains():
    qa = MonaiBratsAdapter(_manifest()).applicability(_inputs(_four(spacing=(1.0, 1.0, 2.0))))
    assert not qa.applicable
    assert AbstentionReason.ACQUISITION in qa.reasons
    assert any(c.name == "spacing_1mm[t1c]" and not c.passed for c in qa.checks)


def test_oblique_grid_abstains():
    theta = np.deg2rad(20)
    aff = np.eye(4)
    aff[:3, 0] = (np.cos(theta), np.sin(theta), 0.0)
    aff[:3, 1] = (-np.sin(theta), np.cos(theta), 0.0)
    qa = MonaiBratsAdapter(_manifest()).applicability(_inputs(_four(affine=aff)))
    assert not qa.applicable
    assert AbstentionReason.GEOMETRY in qa.reasons


def test_not_coregistered_abstains():
    images = _four()
    shifted = np.diag([1.0, 1.0, 1.0, 1.0])
    shifted[0, 3] = 5.0
    images["flair"] = _image(images["flair"].pixels, "flair", affine=shifted)
    qa = MonaiBratsAdapter(_manifest()).applicability(_inputs(images))
    assert not qa.applicable
    assert any(c.name == "coregistered[flair]" and not c.passed for c in qa.checks)


def test_missing_geometry_abstains():
    qa = MonaiBratsAdapter(_manifest()).applicability(_inputs(_four(with_affine=False)))
    assert not qa.applicable
    assert AbstentionReason.GEOMETRY in qa.reasons


def test_skull_not_stripped_abstains():
    images = _four()
    px = images["t1"].pixels.copy()
    px[:, 0, :] = 30.0  # sinal na face anterior: fundo não zerado
    images["t1"] = _image(px, "t1")
    qa = MonaiBratsAdapter(_manifest()).applicability(_inputs(images))
    assert not qa.applicable
    assert AbstentionReason.ACQUISITION in qa.reasons
    assert any(c.name == "skull_stripped[t1]" and not c.passed for c in qa.checks)


def test_missing_age_is_population_abstention():
    qa = MonaiBratsAdapter(_manifest()).applicability(_inputs(_four(age=None)))
    assert not qa.applicable
    assert AbstentionReason.POPULATION in qa.reasons


# --------------------------------------------------------------------------- predição
def test_predict_three_independent_masks_on_input_grid():
    images = _four()
    brain = _brain()
    blob = np.zeros(SHAPE, dtype=bool)
    blob[15:25, 20:30, 20:34] = True
    for role, boost in (("t1c", 3.0), ("t1", 1.0), ("t2", 1.0)):
        px = images[role].pixels.copy()
        px[blob] *= boost
        images[role] = _image(px, role)
    adapter = _loaded()
    inputs = _inputs(images)
    out = adapter.predict(inputs)
    assert [lm.name for lm in out.labelmaps] == list(REGIONS)
    for lm in out.labelmaps:
        assert lm.labels == {1: lm.name}
        assert lm.array.shape == SHAPE
        assert lm.array.dtype == np.uint8
        assert set(np.unique(lm.array).tolist()) <= {0, 1}
        assert not lm.array[~brain].any()  # fundo normalizado fica 0 => logit -1
    tc, wt = out.labelmaps[0].array, out.labelmaps[1].array
    # canal 0 (T1c com realce) só acima da média no blob; canal 1 (T1 constante) vazio
    assert tc[blob].all()
    assert not tc[brain & ~blob].any()
    assert not wt.any()
    keys = [m.key for m in out.measurements]
    assert keys == [volume_key(r) for r in REGIONS]
    tc_ml = out.measurements[0]
    assert tc_ml.unit == "mL"
    assert tc_ml.value == pytest.approx(blob.sum() / 1000.0)
    assert "não indica presença" in (tc_ml.note or "")
    assert out.warnings == []


def test_predict_masks_follow_input_orientation():
    """Com a grade invertida em x e z, a máscara volta alinhada à entrada, não à rede."""
    aff = np.diag([-1.0, 1.0, -1.0, 1.0])
    images = _four(affine=aff)
    blob = np.zeros(SHAPE, dtype=bool)
    blob[5:12, 10:20, 40:50] = True  # perto de um canto: qualquer troca de eixo erra
    px = images["t1c"].pixels.copy()
    px[blob] *= 3.0
    images["t1c"] = _image(px, "t1c", affine=aff)
    out = _loaded().predict(_inputs(images))
    tc = out.labelmaps[0].array.astype(bool)
    assert np.array_equal(tc, blob & _brain())


def test_all_empty_warns_without_claiming_absence():
    class _Negative(_ChannelEcho):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x[:, :3], -5.0)

    out = _loaded(_Negative()).predict(_inputs(_four()))
    assert all(not lm.array.any() for lm in out.labelmaps)
    assert len(out.warnings) == 1
    assert "não indica ausência" in out.warnings[0]


def test_threshold_is_inclusive_like_asdiscrete():
    class _Zero(_ChannelEcho):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(x[:, :3])

    out = _loaded(_Zero()).predict(_inputs(_four()))
    assert all(lm.array.all() for lm in out.labelmaps)  # sigmoide(0) = 0,5 >= 0,5


def test_script_reads_regions_from_adapter_output():
    """O contrato do scripts/predict_mr_waw_glioma.py (nomes TC, WT, ET) é o do adaptador."""
    scripts = Path(__file__).resolve().parents[3] / "scripts"
    spec = importlib.util.spec_from_file_location(
        "predict_mr_waw_glioma_brats", scripts / "predict_mr_waw_glioma.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = _loaded().predict(_inputs(_four()))
    regions = module.regions_from_labelmaps(out.labelmaps)
    assert set(regions) == set(REGIONS)
    for lm in out.labelmaps:
        assert np.array_equal(regions[lm.name], lm.array.astype(bool))
    assert module.ROLES == {"t1c": "t1c", "t1n": "t1", "t2w": "t2", "t2f": "flair"}


def test_real_architecture_forward_shape_with_random_init():
    """SegResNet do bundle (pesos aleatórios) passa pelo adaptador numa grade pequena."""
    from radiologyai.analysis.adapters.mr_brats import build_segresnet

    spec = SegResNetSpec()
    from monai.networks.nets import SegResNet

    torch.manual_seed(0)
    state = SegResNet(
        blocks_down=spec.blocks_down,
        blocks_up=spec.blocks_up,
        init_filters=spec.init_filters,
        in_channels=4,
        out_channels=3,
        dropout_prob=spec.dropout_prob,
    ).state_dict()
    net = build_segresnet(spec, state)
    assert not net.training
    out = _loaded(net).predict(_inputs(_four()))
    assert [lm.array.shape for lm in out.labelmaps] == [SHAPE] * 3


# --------------------------------------------------------------------------- pesos
def _weights(path: Path, digest: str) -> ResolvedWeights:
    return ResolvedWeights(files={"model": path}, sha256={"model": digest})


def test_load_checks_sha256_before_deserializing(tmp_path: Path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"not a checkpoint")
    adapter = MonaiBratsAdapter(_manifest())
    with pytest.raises(IntegrityCheckError):
        adapter.load(_weights(path, "0" * 64), "cpu")
    assert adapter._model is None


def test_load_strict_state_dict(tmp_path: Path):
    from monai.networks.nets import SegResNet

    spec = SegResNetSpec()
    torch.manual_seed(0)
    net = SegResNet(
        blocks_down=spec.blocks_down,
        blocks_up=spec.blocks_up,
        init_filters=spec.init_filters,
        in_channels=4,
        out_channels=3,
        dropout_prob=spec.dropout_prob,
    )
    path = tmp_path / "model.pt"
    torch.save(net.state_dict(), path)
    adapter = MonaiBratsAdapter(_manifest())
    adapter.load(_weights(path, hashlib.sha256(path.read_bytes()).hexdigest()), "cpu")
    assert adapter.loaded
    # checkpoint com chave faltando não carrega (strict=True)
    state = net.state_dict()
    state.pop(next(iter(state)))
    bad = tmp_path / "bad.pt"
    torch.save(state, bad)
    with pytest.raises(RuntimeError, match="Missing key"):
        MonaiBratsAdapter(_manifest()).load(
            _weights(bad, hashlib.sha256(bad.read_bytes()).hexdigest()), "cpu"
        )


@pytest.mark.requirement("REQ-130")
@pytest.mark.skipif(not REAL_WEIGHTS.is_file(), reason="pesos do monai-brats ausentes do cache")
def test_real_weights_match_pin_and_load_strict():
    manifest = load_manifest(PACKAGE_MANIFEST_DIR / "monai-brats.yaml")[0]
    (spec,) = manifest.weights
    data = REAL_WEIGHTS.read_bytes()
    assert len(data) == spec.bytes
    assert hashlib.sha256(data).hexdigest() == spec.sha256
    adapter = MonaiBratsAdapter(manifest)
    adapter.load(_weights(REAL_WEIGHTS, spec.sha256), "cpu")
    n = sum(p.numel() for p in adapter._model.parameters())
    assert n > 1_000_000
    adapter.unload()
    assert adapter._model is None
