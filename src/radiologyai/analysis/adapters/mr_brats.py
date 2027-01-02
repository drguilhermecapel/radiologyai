"""Bundle MONAI ``brats_mri_segmentation`` (SegResNet, BraTS 2018): sub-regiões de glioma.

Ferramenta de SEGMENTAÇÃO de glioma JÁ CONHECIDO, só no modo pesquisa. A saída são três
máscaras binárias independentes (TC núcleo tumoral, WT tumor inteiro, ET realce) e os
volumes em mL. Máscara não vazia nunca é lida como presença de tumor: o modelo só viu
exames com glioma no treino, e máscara vazia também não significa ausência.

Fidelidade ao bundle (revisão fixada em ``source.revision``; ``configs/inference.json`` e
``configs/metadata.json`` com sha256 em ``source``)
----------------------------------------------------------------------------------------
* Rede: ``SegResNet(blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), init_filters=16,
  in_channels=4, out_channels=3, dropout_prob=0.2)`` do MONAI, ``state_dict`` do
  ``models/model.pt`` com ``strict=True`` e ``torch.load(weights_only=True)`` sobre os
  bytes já conferidos pelo sha256; ``eval()`` (o dropout não atua na inferência).
* Canais de entrada (``metadata.json`` ``channel_def`` e ``scripts/prepare_datalist.py``,
  que monta ``image = t1ce + t1 + t2 + flair``): 0 T1c, 1 T1, 2 T2, 3 FLAIR — papéis
  ``t1c``, ``t1``, ``t2`` e ``flair`` do manifesto.
* Pré-processamento: ``LoadImaged`` (os quatro NIfTI empilhados como canais, na ordem de
  voxels do arquivo, sem reorientar nem reamostrar) e ``NormalizeIntensityd(nonzero=True,
  channel_wise=True)`` — z-score por canal só sobre os voxels não nulos; o fundo fica 0.
* Inferência: ``SlidingWindowInferer(roi_size=(240, 240, 160), sw_batch_size=1,
  overlap=0.5)`` com os padrões do MONAI (mistura constante, preenchimento constante 0).
  Na grade do BraTS (240 x 240 x 155) é uma janela só, com o eixo craniocaudal
  preenchido de 155 para 160.
* Pós-processamento: ``Activationsd(sigmoid=True)`` e ``AsDiscreted(threshold=0.5)``
  (``>= 0,5``) POR CANAL: 0 TC, 1 WT, 2 ET (``metadata.json`` ``pred_classes``). A
  conversão final do ``inference.json`` para um mapa de rótulos único (``Lambdad``) NÃO
  é feita: as três regiões saem em mapas separados, com os nomes ``TC``, ``WT`` e ``ET``.
  ``Invertd`` não tem efeito (nenhuma transformação espacial).
* Precisão: o bundle roda com ``amp`` em GPU (autocast float16). Em GPU o adaptador usa o
  mesmo autocast; em CPU roda em float32 (o autocast do bundle é só CUDA).

Orientação
----------
O bundle não reorienta: a rede vê a ordem de voxels dos NIfTI do BraTS 2018, cuja afim
é ``diag(-1, -1, 1)`` em RAS — eixo 0 do arranjo para a esquerda (L), eixo 1 para trás
(P), eixo 2 para cima (S). O adaptador leva cada volume a essa ordem pela ``affine_lps``
(permutação e inversão de eixos, sem reamostrar) e devolve as máscaras na grade de
entrada. Na grade do BraTS a operação é exatamente a transposição ``(Z, Y, X) -> (X, Y,
Z)`` do carregador de NIfTI. Eixo oblíquo demais para ser permutação pura => abstenção.

Contrato de entrada (portões, fixados antes de qualquer predição em dado externo)
--------------------------------------------------------------------------------
O pré-processamento do BraTS (co-registro ao SRI24, reamostragem a 1 mm, remoção de
crânio) NÃO é feito aqui. A entrada já precisa estar nele; fora disso o adaptador se
abstém, nunca corrige em silêncio:

* as quatro sequências presentes (papéis obrigatórios do manifesto);
* geometria (espaçamento e afim) em todas;
* espaçamento isotrópico de 1 mm (tolerância ``spacing_tol_mm``);
* eixos da grade alinhados aos eixos do paciente (``axis_min_abs_cos``);
* as quatro na MESMA grade e afim (co-registradas; ``affine_atol``);
* cada sequência parece sem crânio
  (:func:`~radiologyai.analysis.adapters.mr_lstai.looks_skull_stripped`, mesma heurística e
  limiares anatômicos do LST-AI): a normalização ``nonzero`` do bundle pressupõe fundo em zero
  exato.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from radiologyai.analysis.adapters.mr_lstai import looks_skull_stripped
from radiologyai.analysis.adapters.xr_common import read_verified, require_backend
from radiologyai.analysis.base import (
    AdapterOutput,
    LabelMap,
    ModelAdapter,
    ModelInputs,
    RawMeasurement,
    ResolvedWeights,
)
from radiologyai.analysis.types import AbstentionReason, ImageData, QACheck, QAReport
from radiologyai.errors import InferenceError, ManifestError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import torch

    from radiologyai.analysis.manifest import ModelManifest

__all__ = [
    "CHANNEL_ROLES",
    "REGIONS",
    "BratsConfig",
    "MonaiBratsAdapter",
    "SegResNetSpec",
    "build_segresnet",
    "from_network_order",
    "lps_axes",
    "normalize_nonzero_channelwise",
    "to_network_order",
    "volume_key",
]

#: ordem dos canais de entrada do bundle (metadata.json ``channel_def``)
CHANNEL_ROLES: tuple[str, ...] = ("t1c", "t1", "t2", "flair")
#: ordem dos canais de saída do bundle (metadata.json ``pred_classes``)
REGIONS: tuple[str, ...] = ("TC", "WT", "ET")
_REGION_TEXT = {
    "TC": "núcleo tumoral (TC)",
    "WT": "tumor inteiro (WT)",
    "ET": "realce (ET)",
}
_NOT_PRESENCE = (
    "sub-região de glioma já conhecido; volume não nulo não indica presença de tumor e "
    "volume nulo não indica ausência"
)


def volume_key(region: str) -> str:
    """Nome estável da medida de volume de uma sub-região (``glioma_tc_volume_ml`` ...)."""
    return f"glioma_{region.lower()}_volume_ml"


class SegResNetSpec(BaseModel):
    """Parâmetros da rede (``network_def`` do ``inference.json``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    blocks_down: tuple[int, ...] = (1, 2, 2, 4)
    blocks_up: tuple[int, ...] = (1, 1, 1)
    init_filters: int = Field(default=16, ge=1)
    in_channels: int = Field(default=4, ge=1)
    out_channels: int = Field(default=3, ge=1)
    dropout_prob: float = Field(default=0.2, ge=0.0, lt=1.0)


class BratsConfig(BaseModel):
    """Ajustes do adaptador (``config`` do manifesto)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    weight_key: str = "model"
    network: SegResNetSpec = Field(default_factory=SegResNetSpec)
    roi_size: tuple[int, int, int] = (240, 240, 160)
    sw_batch_size: int = Field(default=1, ge=1)
    overlap: float = Field(default=0.5, ge=0.0, lt=1.0)
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    spacing_mm: float = Field(default=1.0, gt=0.0)
    spacing_tol_mm: float = Field(default=0.05, ge=0.0, le=0.2)
    axis_min_abs_cos: float = Field(default=0.99, ge=0.9, le=1.0)
    affine_atol: float = Field(default=1e-3, gt=0.0, le=0.1)
    min_extent_voxels: int = Field(default=32, ge=8)
    stripped_max_nonzero_ml: float = Field(default=2500.0, gt=0)
    stripped_caudal_face_max_cm2: float = Field(default=30.0, ge=0.0, le=60.0)
    stripped_axis_min_abs_cos: float = Field(default=0.9, ge=0.7072, le=1.0)


def build_segresnet(spec: SegResNetSpec, state: dict[str, Any]) -> torch.nn.Module:
    """SegResNet 3D do MONAI com o ``state_dict`` do bundle (``strict=True``), em ``eval``."""
    from monai.networks.nets.segresnet import SegResNet

    net = SegResNet(
        spatial_dims=3,
        blocks_down=spec.blocks_down,
        blocks_up=spec.blocks_up,
        init_filters=spec.init_filters,
        in_channels=spec.in_channels,
        out_channels=spec.out_channels,
        dropout_prob=spec.dropout_prob,
    )
    net.load_state_dict(state, strict=True)
    module: torch.nn.Module = net.eval()
    return module


def lps_axes(image: ImageData, min_abs_cos: float) -> tuple[tuple[int, int], ...] | None:
    """Para cada eixo de ``pixels`` ``(Z, Y, X)``: ``(eixo LPS 0/1/2, sinal +1/-1)``.

    O eixo de pixels ``k`` corresponde à coluna ``2 - k`` da ``affine_lps``. Cada eixo
    precisa estar a ``|cos| >= min_abs_cos`` de um eixo do paciente, e os três eixos do
    paciente precisam ser distintos (permutação pura). ``None`` sem afim, com afim
    degenerada ou com aquisição oblíqua.
    """
    import numpy as np

    aff = image.affine_lps
    if aff is None or image.pixels.ndim != 3:
        return None
    out: list[tuple[int, int]] = []
    for k in range(3):
        col = np.asarray(aff[:3, 2 - k], dtype=np.float64)
        norm = float(np.linalg.norm(col))
        if not np.isfinite(norm) or norm <= 0.0:
            return None
        unit = col / norm
        axis = int(np.argmax(np.abs(unit)))
        if abs(float(unit[axis])) < min_abs_cos:
            return None
        out.append((axis, 1 if unit[axis] > 0 else -1))
    if len({a for a, _ in out}) != 3:
        return None
    return tuple(out)


def to_network_order(
    pixels: npt.NDArray[Any], axes: tuple[tuple[int, int], ...]
) -> npt.NDArray[Any]:
    """``pixels`` ``(Z, Y, X)`` -> arranjo na ordem do BraTS (eixo 0 L, 1 P, 2 S)."""
    import numpy as np

    arr = pixels
    for k, (_, sign) in enumerate(axes):
        if sign < 0:
            arr = np.flip(arr, axis=k)
    perm = [0, 0, 0]
    for k, (axis, _) in enumerate(axes):
        perm[axis] = k
    return np.ascontiguousarray(np.transpose(arr, perm))


def from_network_order(
    arr: npt.NDArray[Any], axes: tuple[tuple[int, int], ...]
) -> npt.NDArray[Any]:
    """Inversa de :func:`to_network_order`: arranjo L-P-S -> grade ``(Z, Y, X)`` de entrada."""
    import numpy as np

    out = np.transpose(arr, [axis for axis, _ in axes])
    for k, (_, sign) in enumerate(axes):
        if sign < 0:
            out = np.flip(out, axis=k)
    return np.ascontiguousarray(out)


def normalize_nonzero_channelwise(x: torch.Tensor) -> torch.Tensor:
    """``NormalizeIntensity(nonzero=True, channel_wise=True)`` do MONAI sobre ``(C, ...)``."""
    import torch
    from monai.transforms.intensity.array import NormalizeIntensity

    out = NormalizeIntensity(nonzero=True, channel_wise=True)(x)
    return torch.as_tensor(out)


class MonaiBratsAdapter(ModelAdapter):
    """Três máscaras binárias (TC, WT, ET) de T1c, T1, T2 e FLAIR já no contrato do bundle."""

    def __init__(self, manifest: ModelManifest) -> None:
        super().__init__(manifest)
        try:
            self.config = BratsConfig.model_validate(manifest.config)
        except ValueError as exc:
            raise ManifestError(f"{manifest.id}: config do bundle BraTS inválida: {exc}") from exc
        spec = self.config.network
        if spec.in_channels != len(CHANNEL_ROLES) or spec.out_channels != len(REGIONS):
            raise ManifestError(
                f"{manifest.id}: rede com {spec.in_channels} entradas e {spec.out_channels} "
                f"saídas; o adaptador espera {len(CHANNEL_ROLES)} e {len(REGIONS)}"
            )
        if tuple(manifest.inputs.roles) != CHANNEL_ROLES:
            raise ManifestError(
                f"{manifest.id}: inputs.roles deve ser {list(CHANNEL_ROLES)} (ordem dos canais)"
            )
        self._model: Any = None

    # -- ciclo de vida ---------------------------------------------------- #
    def load(self, weights: ResolvedWeights, device: str) -> None:
        require_backend("torch", "monai", extra="ml")
        import io

        import torch

        try:
            raw = read_verified(weights, self.config.weight_key)
        except KeyError:
            raise ManifestError(
                f"{self.manifest.id}: config cita peso {self.config.weight_key!r} não declarado"
            ) from None
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        self._model = build_segresnet(self.config.network, state).to(torch.device(device))
        self.device = device
        self.loaded = True

    def unload(self) -> None:
        self._model = None
        self.loaded = False

    # -- portões ---------------------------------------------------------- #
    def applicability(self, inputs: ModelInputs) -> QAReport:
        import numpy as np

        base = super().applicability(inputs)
        checks = list(base.checks)
        reasons = list(base.reasons)
        cfg = self.config
        ref: ImageData | None = None
        for role in CHANNEL_ROLES:
            if not inputs.has_role(role):
                continue  # a base já registrou required_roles / MISSING_INPUT
            image = inputs.by_role(role)
            geo = image.spacing_mm is not None and image.affine_lps is not None
            checks.append(QACheck(name=f"geometry[{role}]", passed=geo))
            if not geo or image.pixels.ndim != 3:
                reasons.append(AbstentionReason.GEOMETRY)
                continue
            assert image.spacing_mm is not None
            extent = min(int(n) for n in image.pixels.shape)
            ok_extent = extent >= cfg.min_extent_voxels
            checks.append(
                QACheck(
                    name=f"extent[{role}]",
                    passed=ok_extent,
                    value=float(extent),
                    threshold=float(cfg.min_extent_voxels),
                )
            )
            if not ok_extent:
                reasons.append(AbstentionReason.INPUT)
                continue
            worst = max(abs(float(s) - cfg.spacing_mm) for s in image.spacing_mm)
            ok_sp = worst <= cfg.spacing_tol_mm
            checks.append(
                QACheck(
                    name=f"spacing_1mm[{role}]",
                    passed=ok_sp,
                    value=round(worst, 4),
                    threshold=cfg.spacing_tol_mm,
                    detail=None
                    if ok_sp
                    else "o bundle exige 1 mm isotrópico; o adaptador não reamostra",
                )
            )
            if not ok_sp:
                reasons.append(AbstentionReason.ACQUISITION)
            ok_axes = lps_axes(image, cfg.axis_min_abs_cos) is not None
            checks.append(QACheck(name=f"axis_aligned[{role}]", passed=ok_axes))
            if not ok_axes:
                reasons.append(AbstentionReason.GEOMETRY)
            if ref is None:
                ref = image
            else:
                assert ref.affine_lps is not None
                assert image.affine_lps is not None
                same = image.pixels.shape == ref.pixels.shape and bool(
                    np.allclose(image.affine_lps, ref.affine_lps, atol=cfg.affine_atol)
                )
                checks.append(
                    QACheck(
                        name=f"coregistered[{role}]",
                        passed=same,
                        detail=None
                        if same
                        else "grade ou afim diferente da primeira sequência: não co-registradas",
                    )
                )
                if not same:
                    reasons.append(AbstentionReason.GEOMETRY)
            ok, volume, why = looks_skull_stripped(
                image,
                cfg.stripped_max_nonzero_ml,
                caudal_face_max_cm2=cfg.stripped_caudal_face_max_cm2,
                axis_min_abs_cos=cfg.stripped_axis_min_abs_cos,
            )
            checks.append(
                QACheck(
                    name=f"skull_stripped[{role}]",
                    passed=ok,
                    value=volume,
                    threshold=cfg.stripped_max_nonzero_ml,
                    detail=None if ok else f"{why}; o bundle exige entrada sem crânio",
                )
            )
            if not ok:
                reasons.append(AbstentionReason.ACQUISITION)
        unique = tuple(dict.fromkeys(reasons))
        return QAReport(applicable=not unique, checks=tuple(checks), reasons=unique)

    # -- inferência ------------------------------------------------------- #
    def network_input(
        self, inputs: ModelInputs
    ) -> tuple[torch.Tensor, tuple[tuple[int, int], ...]]:
        """Tensor ``(1, 4, L, P, S)`` normalizado como o bundle e os eixos da grade de entrada."""
        import numpy as np
        import torch

        images = [inputs.by_role(role) for role in CHANNEL_ROLES]
        axes = lps_axes(images[0], self.config.axis_min_abs_cos)
        if axes is None:
            raise InferenceError(f"{self.manifest.id}: orientação da grade não reconhecida")
        channels = np.stack(
            [to_network_order(img.pixels.astype(np.float32, copy=False), axes) for img in images]
        )
        x = normalize_nonzero_channelwise(torch.from_numpy(channels))
        return torch.as_tensor(x, dtype=torch.float32)[None], axes

    def segment(self, inputs: ModelInputs) -> dict[str, npt.NDArray[np.uint8]]:
        """Máscaras binárias TC, WT e ET na grade ``(Z, Y, X)`` das entradas."""
        import numpy as np
        import torch
        from monai.inferers.utils import sliding_window_inference

        if self._model is None:
            raise InferenceError(f"{self.manifest.id}: modelo não carregado")
        x, axes = self.network_input(inputs)
        device = next(self._model.parameters()).device
        cfg = self.config
        amp = (
            torch.autocast("cuda", dtype=torch.float16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp:
            logits = sliding_window_inference(
                x.to(device),
                roi_size=cfg.roi_size,
                sw_batch_size=cfg.sw_batch_size,
                predictor=self._model,
                overlap=cfg.overlap,
            )
        assert isinstance(logits, torch.Tensor)
        probs = torch.sigmoid(logits[0].float())
        del logits, x
        binary = (probs >= cfg.threshold).to(torch.uint8).cpu().numpy()
        del probs
        if binary.shape[0] != len(REGIONS):
            raise InferenceError(
                f"{self.manifest.id}: rede devolveu {binary.shape[0]} canais, esperados "
                f"{len(REGIONS)}"
            )
        out: dict[str, npt.NDArray[np.uint8]] = {}
        expected = inputs.by_role(CHANNEL_ROLES[0]).pixels.shape
        for idx, region in enumerate(REGIONS):
            mask = from_network_order(binary[idx], axes).astype(np.uint8, copy=False)
            if mask.shape != expected:
                raise InferenceError(
                    f"{self.manifest.id}: máscara {region} {mask.shape} difere da entrada "
                    f"{expected}"
                )
            out[region] = mask
        return out

    def predict(self, inputs: ModelInputs) -> AdapterOutput:
        from radiologyai.analysis.biomarkers.geometry import voxel_volume_ml

        masks = self.segment(inputs)
        anchor = CHANNEL_ROLES[0]
        image = inputs.by_role(anchor)
        idx = inputs.roles[anchor]
        assert image.spacing_mm is not None
        voxel_ml = voxel_volume_ml(image.spacing_mm)
        cfg = self.config
        labelmaps: list[LabelMap] = []
        measurements: list[RawMeasurement] = []
        for region in REGIONS:
            mask = masks[region]
            labelmaps.append(LabelMap(name=region, array=mask, labels={1: region}, image_idx=idx))
            measurements.append(
                RawMeasurement(
                    key=volume_key(region),
                    value=round(float(mask.sum()) * voxel_ml, 3),
                    unit="mL",
                    method=(
                        f"voxels do canal {REGIONS.index(region)} ({_REGION_TEXT[region]}) do "
                        f"SegResNet do bundle MONAI após sigmoide e limiar {cfg.threshold:g} "
                        "x volume do voxel na grade de entrada"
                    ),
                    derived_from=[region],
                    preconditions={
                        "inputs": "T1c, T1, T2 e FLAIR co-registrados, 1 mm, sem crânio",
                        "known_glioma": "required",
                    },
                    note=_NOT_PRESENCE,
                    image_idx=idx,
                )
            )
        warnings = []
        if not any(bool(m.any()) for m in masks.values()):
            warnings.append(
                "nenhum voxel acima do limiar nas três sub-regiões; isso não indica ausência "
                "de tumor (ferramenta de segmentação de glioma já conhecido)"
            )
        return AdapterOutput(
            labelmaps=labelmaps,
            measurements=measurements,
            warnings=warnings,
            extras={"regions": list(REGIONS), "channel_roles": list(CHANNEL_ROLES)},
        )
