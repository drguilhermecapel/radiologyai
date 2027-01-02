"""Adaptador LST-AI (RM de crânio, T1w + FLAIR): carga de lesão de substância branca.

O LST-AI (Wiltgen et al., NeuroImage: Clinical 2024) é um ensemble de três U-Nets
3D que segmenta lesões hiperintensas em FLAIR a partir do par T1w + FLAIR. Ele
roda num AMBIENTE PRÓPRIO (``lst-ai`` 2.0.0, torch CPU, ``picsl-greedy``), fora
do ``uv.lock`` do projeto, chamado por subprocesso
(:mod:`radiologyai.analysis.adapters.mr_lstai_runner`). O interpretador desse
ambiente é dado por ``MEDAI_LSTAI_PYTHON`` (ver ``config.env_python_var``).

Escopo deliberadamente estreito:

* só ``--segment_only --stripped``: T1w e FLAIR JÁ sem crânio (como no MSLesSeg,
  FSL BET). Sem HD-BET (pacote ``brainles_hd_bet`` com metadados AGPL-3.0 e
  pesos baixados do Zenodo sem hash fixado) e sem FastSurfer (anotação por
  região fica fora);
* a saída é CARGA DE LESÃO (volume em mL da máscara binária na grade do FLAIR),
  nunca "esclerose múltipla".

Garantias (REQ-130, REQ-131, REQ-132), como no adaptador do TotalSegmentator:

* pesos: só o pacote verificado pelo registro (``lst_data.zip`` com sha256
  fixado, extraído e re-hasheado pelo registro) é exposto, por um *link* em
  ``load``; o filho confere cada arquivo contra ``config.bundle_files``;
* rede: todos os proxies do filho apontam para ``127.0.0.1:9``;
* versão: ``lst-ai`` instalado deve ser exatamente ``config.package_version``;
* geometria: a máscara devolvida deve ter a grade e a afim do FLAIR de entrada;
* abstenção explícita quando falta T1w ou FLAIR, quando falta geometria ou
  quando alguma das duas entradas não parece sem crânio (cinco faces do volume em
  zero; a face caudal, identificada pela afim, pode ter sinal de tronco e cerebelo
  inferior até uma área anatômica máxima; emenda de 02/01/2027, ver
  :func:`looks_skull_stripped`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from radiologyai.analysis.adapters.ct_totalseg import (
    _PROXY_VARS,
    DEAD_PROXY,
    _run_isolated,
    write_nifti,
)
from radiologyai.analysis.base import (
    AdapterOutput,
    LabelMap,
    ModelAdapter,
    ModelInputs,
    RawMeasurement,
    ResolvedWeights,
)
from radiologyai.analysis.types import AbstentionReason, ImageData, QACheck, QAReport
from radiologyai.errors import BackendUnavailableError, InferenceError, ManifestError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from radiologyai.analysis.manifest import ModelManifest

__all__ = [
    "LESION_LABEL",
    "VOLUME_KEY",
    "LSTAIAdapter",
    "LSTAIConfig",
    "LSTAIRunError",
    "caudal_face",
    "device_arg",
    "looks_skull_stripped",
]

VOLUME_KEY = "white_matter_lesion_volume_ml"
LESION_LABEL = "lesion"
_RUNNER = Path(__file__).with_name("mr_lstai_runner.py")
_OUTPUT_NAME = "space-flair_seg-lst.nii.gz"


class LSTAIRunError(InferenceError):
    """O processo do LST-AI falhou, divergiu de versão ou devolveu geometria errada."""


class LSTAIConfig(BaseModel):
    """Ajustes do adaptador (``config`` do manifesto)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    package_version: str
    bundle_weight: str  # chave do peso (zip extraído pelo registro)
    bundle_files: dict[str, str]  # caminho relativo no zip -> sha256
    env_python_var: str = "MEDAI_LSTAI_PYTHON"
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)  # padrão do LST-AI
    lesion_threshold_mm3: int = Field(default=0, ge=0)  # padrão do LST-AI
    clipping: tuple[float, float] = (0.5, 99.5)  # padrão do LST-AI
    threads: int = Field(default=1, ge=1)
    timeout_s: int = Field(default=3600, ge=10)
    min_slices: int = Field(default=32, ge=2)
    # Portão de engenharia "sem crânio" (não validado; limiares fixados pela
    # anatomia, não ajustados a dados; ver ``looks_skull_stripped``):
    # * volume não nulo <= ``stripped_max_nonzero_ml`` (volume intracraniano adulto
    #   fica abaixo de ~2000 mL; cabeça inteira com crânio e couro cabeludo passa
    #   bem de 3000 mL);
    # * cinco faces do volume em zero exato; a face CAUDAL pode ter sinal (tronco
    #   encefálico e cerebelo inferior saindo do campo) até
    #   ``stripped_caudal_face_max_cm2``, que precisa ficar bem abaixo da secção do
    #   pescoço adulto (~80 cm² ou mais);
    # * a face caudal só é reconhecida quando um eixo da grade está alinhado ao eixo
    #   craniocaudal com |cos| >= ``stripped_axis_min_abs_cos`` (>= 1/sqrt(2) garante
    #   no máximo um eixo); sem isso, regra estrita (seis faces em zero).
    stripped_max_nonzero_ml: float = Field(default=2500.0, gt=0)
    stripped_caudal_face_max_cm2: float = Field(default=30.0, ge=0.0, le=60.0)
    stripped_axis_min_abs_cos: float = Field(default=0.9, ge=0.7072, le=1.0)

    @field_validator("bundle_files")
    @classmethod
    def _files(cls, v: dict[str, str]) -> dict[str, str]:
        if not v:
            raise ValueError("bundle_files vazio")
        for rel, digest in v.items():
            if rel.startswith("/") or ".." in Path(rel).parts:
                raise ValueError(f"caminho inválido em bundle_files: {rel!r}")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"sha256 inválido para {rel!r}")
        return v


def device_arg(device: str) -> str:
    """``"cuda"``/``"cuda:N"`` -> índice da GPU; qualquer outra coisa -> ``"cpu"``."""
    if device == "cuda":
        return "0"
    if device.startswith("cuda:") and device[5:].isdigit():
        return device[5:]
    return "cpu"


def caudal_face(image: ImageData, min_abs_cos: float) -> tuple[int, int] | None:
    """Face caudal (inferior) do volume: ``(eixo de pixels, 0 ou -1)``; ``None`` se incerta.

    Usa ``affine_lps``, que leva ``(x=coluna, y=linha, z=corte)`` a LPS: o eixo de
    pixels ``k`` de ``pixels`` ``(Z, Y, X)`` corresponde à coluna ``2 - k`` da afim, e
    a terceira componente (S, +superior) dessa coluna normalizada é o cosseno do eixo
    com a direção craniocaudal. A ordem dos eixos nunca é presumida: só um eixo com
    ``|cos| >= min_abs_cos`` (e um único) define a face caudal; a ponta de menor S é
    o índice 0 se o cosseno for positivo e -1 se for negativo. Sem afim, com afim
    degenerada ou com aquisição oblíqua demais, devolve ``None`` (o chamador mantém a
    regra estrita).
    """
    import numpy as np

    aff = image.affine_lps
    if aff is None or image.pixels.ndim != 3:
        return None
    cos_s: list[float] = []
    for axis in range(3):
        col = np.asarray(aff[:3, 2 - axis], dtype=np.float64)
        norm = float(np.linalg.norm(col))
        if not np.isfinite(norm) or norm <= 0.0:
            return None
        cos_s.append(float(col[2]) / norm)
    aligned = [axis for axis in range(3) if abs(cos_s[axis]) >= min_abs_cos]
    if len(aligned) != 1:
        return None
    axis = aligned[0]
    return axis, (0 if cos_s[axis] > 0 else -1)


def looks_skull_stripped(
    image: ImageData,
    max_nonzero_ml: float,
    *,
    caudal_face_max_cm2: float = 0.0,
    axis_min_abs_cos: float = 0.9,
) -> tuple[bool, float, str]:
    """Heurística de engenharia (não validada): a imagem parece já sem crânio?

    Devolve ``(ok, volume_não_nulo_mL, motivo)``. Regras, todas fixadas pela anatomia
    antes de qualquer contagem em dados externos:

    * **Faces.** Numa imagem sem crânio o fundo é zero exato; uma cabeça com crânio,
      couro cabeludo e pescoço deixa sinal nas faces laterais, anterior, posterior e
      superior. Cinco faces precisam estar em zero. A face CAUDAL (identificada pela
      afim, ver :func:`caudal_face`) pode ter sinal, porque o encéfalo não termina no
      crânio: o tronco encefálico continua como bulbo e medula pelo forame magno, e um
      campo de visão (ou o recorte de um espaço padrão, como o MNI152) que pare acima
      dele corta tronco e cerebelo inferior com o encéfalo legitimamente sem crânio.
    * **Área na face caudal** ``<= caudal_face_max_cm2`` (manifesto: 30 cm²). O forame
      magno adulto tem cerca de 3,5 x 3 cm (área em torno de 8 cm²): no nível dele só
      passam bulbo e tonsilas cerebelares (bulbo com 1,5 a 2,5 cm² de secção). Acima,
      o cerebelo inferior com o tronco cabe numa elipse de cerca de 8 x 4,5 cm (o
      diâmetro transverso máximo do cerebelo adulto fica perto de 10 cm e o
      anteroposterior perto de 5 a 6 cm, no plano mais largo), isto é, perto de
      28 cm². Já o pescoço adulto (circunferência de 32 a 42 cm) tem secção de 80 a
      140 cm², e um corte axial da cabeça com crânio na base do crânio passa disso:
      30 cm² fica abaixo de 40% do menor pescoço. Um corte caudal acima do cerebelo,
      no cérebro (secção axial de muitas dezenas de cm²), também reprova, o que é
      desejado: encéfalo truncado não é entrada prevista. A área é a da face na grade
      (voxels x produto dos dois espaçamentos do plano), que superestima a secção
      axial num eixo inclinado (conservador).
    * **Orientação incerta => regra estrita.** Sem afim, afim degenerada, eixo
      craniocaudal a mais de ~26 graus de qualquer eixo da grade (``|cos| <
      axis_min_abs_cos``, manifesto 0,9) ou ``caudal_face_max_cm2 == 0``: as seis
      faces precisam estar em zero (abstenção).
    * **Volume não nulo** ``<= max_nonzero_ml`` (manifesto: 2500 mL). O volume
      intracraniano total adulto fica em torno de 1100 a 1900 mL (mulheres em média
      perto de 1300 a 1450 mL, homens perto de 1500 a 1700 mL), e a máscara de uma
      retirada de crânio (encéfalo e parte do líquor) não passa dele; uma cabeça
      inteira com crânio, couro cabeludo e face passa de 3000 mL. 2500 mL deixa
      margem acima do maior crânio adulto plausível e abaixo da cabeça inteira; não
      foi mudado por esta emenda.
    """
    import numpy as np

    from radiologyai.analysis.biomarkers.geometry import voxel_volume_ml

    px = image.pixels
    assert image.spacing_mm is not None
    spacing = tuple(float(s) for s in image.spacing_mm)
    nonzero = px != 0
    volume = round(float(nonzero.sum()) * voxel_volume_ml(image.spacing_mm), 1)
    caudal = (
        caudal_face(image, axis_min_abs_cos)
        if caudal_face_max_cm2 > 0 and px.ndim == 3 and len(spacing) == 3
        else None
    )
    for axis in range(px.ndim):
        for end in (0, -1):
            face = np.take(nonzero, end, axis=axis)
            if not bool(face.any()):
                continue
            if caudal is None:
                why = (
                    "há sinal nas bordas do volume (fundo não zerado; orientação não "
                    "reconhecida ou face caudal não liberada: regra estrita)"
                )
                return False, volume, why
            if (axis, end) != caudal:
                why = "há sinal numa face do volume que não é a caudal (fundo não zerado)"
                return False, volume, why
            in_plane = [spacing[k] for k in range(3) if k != axis]
            area_cm2 = float(face.sum()) * in_plane[0] * in_plane[1] / 100.0
            if area_cm2 > caudal_face_max_cm2:
                why = (
                    f"área não nula na face caudal ({area_cm2:.1f} cm²) acima de "
                    f"{caudal_face_max_cm2:g} cm² (tronco e cerebelo inferior): pescoço, "
                    "tecido extracerebral ou encéfalo truncado"
                )
                return False, volume, why
    if volume > max_nonzero_ml:
        return False, volume, "volume não nulo grande demais para um encéfalo sem crânio"
    if volume <= 0:
        return False, volume, "imagem vazia"
    return True, volume, ""


class LSTAIAdapter(ModelAdapter):
    """Roda o LST-AI (``--segment_only --stripped``) num processo filho."""

    #: comando do processo filho; ``None`` = ``<MEDAI_LSTAI_PYTHON> -I mr_lstai_runner.py``.
    #: Testes substituem por um executável falso (nunca distribuído).
    command: ClassVar[tuple[str, ...] | None] = None

    def __init__(self, manifest: ModelManifest) -> None:
        super().__init__(manifest)
        try:
            self.config = LSTAIConfig.model_validate(manifest.config)
        except ValueError as exc:
            raise ManifestError(f"{manifest.id}: config do LST-AI inválida: {exc}") from exc
        self._root: Path | None = None

    # -- ciclo de vida ---------------------------------------------------- #
    def _env_python(self) -> Path:
        raw = os.environ.get(self.config.env_python_var, "").strip()
        if not raw:
            raise BackendUnavailableError(
                f"{self.config.env_python_var} não definido: aponte para o python do ambiente "
                f"do LST-AI (lst-ai=={self.config.package_version}; ver o manifesto)"
            )
        path = Path(raw)
        if not path.is_file():
            raise BackendUnavailableError(f"{self.config.env_python_var}={raw}: arquivo ausente")
        return path

    def load(self, weights: ResolvedWeights, device: str) -> None:
        for module in ("nibabel", "numpy"):
            if importlib.util.find_spec(module) is None:
                raise BackendUnavailableError(
                    f"{module} não instalado; instale o extra: "
                    "pip install 'radiologyai[volumetric]'"
                )
        if self.command is None:
            self._env_python()
        try:
            bundle = Path(weights.path(self.config.bundle_weight)).resolve()
        except KeyError:
            raise ManifestError(
                f"{self.manifest.id}: config cita peso {self.config.bundle_weight!r} não declarado"
            ) from None
        if not bundle.is_dir():
            raise ManifestError(f"{self.manifest.id}: pacote de dados não é diretório extraído")
        missing = [rel for rel in self.config.bundle_files if not (bundle / rel).is_file()]
        if missing:
            raise ManifestError(f"{self.manifest.id}: pacote extraído sem {missing}")
        root = Path(tempfile.mkdtemp(prefix=f"medai-{self.manifest.id}-"))
        (root / "data").symlink_to(bundle, target_is_directory=True)
        (root / "home").mkdir()
        (root / "work").mkdir()
        (root / "expected_files.json").write_text(
            json.dumps(self.config.bundle_files, sort_keys=True), encoding="utf-8"
        )
        self._root = root
        self.device = device

    def unload(self) -> None:
        if self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)
            self._root = None

    # -- portões ---------------------------------------------------------- #
    def applicability(self, inputs: ModelInputs) -> QAReport:
        base = super().applicability(inputs)
        checks = list(base.checks)
        reasons = list(base.reasons)
        for role in ("t1", "flair"):
            if not inputs.has_role(role):
                continue  # a base já registrou required_roles / MISSING_INPUT
            image = inputs.by_role(role)
            geo = image.spacing_mm is not None and image.affine_lps is not None
            checks.append(QACheck(name=f"geometry[{role}]", passed=geo))
            if not geo:
                reasons.append(AbstentionReason.GEOMETRY)
                continue
            n = int(image.pixels.shape[0]) if image.pixels.ndim == 3 else 0
            ok_n = n >= self.config.min_slices
            checks.append(
                QACheck(
                    name=f"n_slices[{role}]",
                    passed=ok_n,
                    value=float(n),
                    threshold=float(self.config.min_slices),
                )
            )
            if not ok_n:
                reasons.append(AbstentionReason.INPUT)
                continue
            ok, volume, why = looks_skull_stripped(
                image,
                self.config.stripped_max_nonzero_ml,
                caudal_face_max_cm2=self.config.stripped_caudal_face_max_cm2,
                axis_min_abs_cos=self.config.stripped_axis_min_abs_cos,
            )
            checks.append(
                QACheck(
                    name=f"skull_stripped[{role}]",
                    passed=ok,
                    value=volume,
                    threshold=self.config.stripped_max_nonzero_ml,
                    detail=None if ok else f"{why}; o LST-AI aqui só roda com --stripped",
                )
            )
            if not ok:
                reasons.append(AbstentionReason.ACQUISITION)
        unique = tuple(dict.fromkeys(reasons))
        return QAReport(applicable=not unique, checks=tuple(checks), reasons=unique)

    # -- inferência ------------------------------------------------------- #
    def _command(self) -> list[str]:
        if self.command is not None:
            return list(self.command)
        return [str(self._env_python()), "-I", str(_RUNNER)]

    def _env(self) -> dict[str, str]:
        assert self._root is not None
        keep = ("PATH", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT")
        env = {k: v for k, v in os.environ.items() if k in keep or k.startswith("FAKE_")}
        env.update(dict.fromkeys(_PROXY_VARS, DEAD_PROXY))
        env["NO_PROXY"] = env["no_proxy"] = ""
        env["HOME"] = str(self._root / "home")
        env["XDG_CACHE_HOME"] = str(self._root / "home" / ".cache")
        env["LST_AI_DATA_DIR"] = str(self._root / "data")
        env["LST_AI_SKIP_FASTSURFER"] = "1"
        threads = str(self.config.threads)
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = threads
        env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = threads
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def run_lstai(
        self, t1: ImageData, flair: ImageData
    ) -> tuple[npt.NDArray[np.uint8], dict[str, Any]]:
        """Roda o processo filho; devolve (máscara ZYX na grade do FLAIR, JSON lateral)."""
        import nibabel as nib
        import numpy as np

        if self._root is None:
            raise LSTAIRunError(f"{self.manifest.id}: adaptador não carregado")
        work = Path(tempfile.mkdtemp(dir=self._root / "work"))
        try:
            t1_path = work / "t1.nii.gz"
            flair_path = work / "flair.nii.gz"
            write_nifti(t1, t1_path)
            ras = write_nifti(flair, flair_path)
            out_dir = work / "out"
            side = work / "sidecar.json"
            cfg = self.config
            cmd = [
                *self._command(),
                "--t1",
                str(t1_path),
                "--flair",
                str(flair_path),
                "--output-dir",
                str(out_dir),
                "--temp",
                str(work / "tmp"),
                "--sidecar",
                str(side),
                "--expected-files",
                str(self._root / "expected_files.json"),
                "--expect-version",
                cfg.package_version,
                "--device",
                device_arg(self.device),
                "--threads",
                str(cfg.threads),
                "--threshold",
                repr(cfg.threshold),
                "--lesion-threshold",
                str(cfg.lesion_threshold_mm3),
                "--clipping",
                repr(cfg.clipping[0]),
                repr(cfg.clipping[1]),
            ]
            returncode = _run_isolated(cmd, self._env(), cfg.timeout_s, work / "child.log")
            if returncode is None:
                raise LSTAIRunError(f"{self.manifest.id}: excedeu {cfg.timeout_s} s")
            if returncode != 0:
                tail = (work / "child.log").read_text("utf-8", errors="replace")[-2000:]
                raise LSTAIRunError(
                    f"{self.manifest.id}: processo terminou com código {returncode}: {tail}"
                )
            out = out_dir / _OUTPUT_NAME
            if not out.is_file() or not side.is_file():
                raise LSTAIRunError(f"{self.manifest.id}: saída ausente")
            sidecar: dict[str, Any] = json.loads(side.read_text(encoding="utf-8"))
            version = str(sidecar.get("lst_ai_version"))
            if version != cfg.package_version:
                raise LSTAIRunError(
                    f"{self.manifest.id}: lst-ai {version} no filho; manifesto fixa "
                    f"{cfg.package_version}"
                )
            if sidecar.get("mode") != "segment_only+stripped":
                raise LSTAIRunError(f"{self.manifest.id}: modo divergente no filho")
            seg: Any = nib.load(str(out))
            data = np.asarray(seg.dataobj)
            if data.shape != flair.pixels.shape[::-1]:
                raise LSTAIRunError(
                    f"{self.manifest.id}: grade da máscara {data.shape} difere do FLAIR "
                    f"{flair.pixels.shape[::-1]} (x, y, z)"
                )
            if not np.allclose(np.asarray(seg.affine), ras, atol=1e-3):
                raise LSTAIRunError(f"{self.manifest.id}: afim da máscara difere do FLAIR")
            values = set(np.unique(data).tolist())
            if not values <= {0, 1}:
                raise LSTAIRunError(f"{self.manifest.id}: máscara não binária: {sorted(values)}")
            mask: npt.NDArray[np.uint8] = np.ascontiguousarray(
                np.transpose(data, (2, 1, 0)).astype(np.uint8)
            )
            return mask, sidecar
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def predict(self, inputs: ModelInputs) -> AdapterOutput:
        from radiologyai.analysis.biomarkers.geometry import component_volumes_ml, voxel_volume_ml

        t1 = inputs.by_role("t1")
        flair = inputs.by_role("flair")
        flair_idx = inputs.roles["flair"]
        mask, sidecar = self.run_lstai(t1, flair)
        assert flair.spacing_mm is not None
        method = (
            "voxels da máscara binária do LST-AI (ensemble de 3 U-Nets 3D, limiar "
            f"{self.config.threshold} sobre a probabilidade média; --segment_only --stripped) "
            "x volume do voxel na grade do FLAIR de entrada"
        )
        components = component_volumes_ml(mask.astype(bool), flair.spacing_mm) if mask.any() else []
        note = "carga de lesão de substância branca; não é diagnóstico de esclerose múltipla"
        if components:
            largest = ", ".join(f"{v:.2f}" for v in components[:5])
            note += f"; {len(components)} componente(s) conexo(s); maiores (mL): {largest}"
        measurement = RawMeasurement(
            key=VOLUME_KEY,
            value=round(float(mask.sum()) * voxel_volume_ml(flair.spacing_mm), 3),
            unit="mL",
            method=method,
            derived_from=["lst-ai"],
            preconditions={"n_components": str(len(components)), "skull_stripped": "required"},
            note=note,
            image_idx=flair_idx,
        )
        labelmap = LabelMap(
            name="lst-ai", array=mask, labels={1: LESION_LABEL}, image_idx=flair_idx
        )
        return AdapterOutput(
            labelmaps=[labelmap], measurements=[measurement], extras={"runner": sidecar}
        )
