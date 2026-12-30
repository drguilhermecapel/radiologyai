#!/usr/bin/env python
"""PleThora: segmentação de derrame pleural do TotalSegmentator contra máscara de especialista.

Subcomandos::

    predict_ct_plethora.py select    # grava selection.csv (os 78 casos com derrame segmentado)
    predict_ct_plethora.py download  # baixa a série de TC de cada caso do NBIA (TCIA)
    predict_ct_plethora.py orient    # fixa a orientação das máscaras sem olhar o modelo
    predict_ct_plethora.py lineage   # procura os 78 exames entre os 600 de treino do Dataset315
    predict_ct_plethora.py predict   # roda o adaptador REAL por exame; guarda a máscara prevista
    predict_ct_plethora.py evidence  # Dice por caso -> evidence.parquet (desfecho segmentation)

Regras PRÉ-ESPECIFICADAS (escritas antes de qualquer predição):

* Casos: todos os pacientes com ``Effusion.Event == 1`` no CSV do PleThora que têm
  máscara de derrame no pacote ``PleThora-Effusions-June-2020.zip`` (78 esperados).
  Sem amostragem. Unidade = paciente (uma TC por paciente).
* Série: a única série ``CT`` do paciente na coleção NSCLC-Radiomics (NBIA); mais de uma
  série de TC interrompe a seleção.
* Referência: máscara ``*_effusion_first_reviewer`` (revisor primário do CSV; Rad4 em 77 e
  Rad3 em 1), lados direito e esquerdo juntos. A máscara do segundo revisor entra só como
  análise secundária, assim como o Dice entre os dois revisores (teto de concordância).
* Predição: rótulo ``pleural_effusion`` da tarefa ``pleural_pericard_effusion``
  (manifesto ``totalseg-pleural-pericard-effusion``), com o portão ``totalseg-total-3mm``,
  pelo registro e pelo carregador de série do produto. Grade de origem da TC.
* Dice por caso entre predição e referência. Abstenção, erro ou predição vazia contam como
  Dice 0 (o caso não sai da conta). A barra é a do protocolo (Dice médio >= 0,85).
* Orientação das máscaras: conversão fixa RPI -> RAI documentada pelo TCIA (inversão do
  eixo ântero-posterior), igual em todos os casos. Emenda de 30/12/2026, antes de qualquer
  inferência: a regra original (inversão escolhida pela fração de ar na cavidade torácica,
  unânime e com margem >= 0,2) não se sustentou, porque o tórax é quase simétrico entre
  esquerda e direita (margens de 0,07 a 0,2). ``orient`` só gera o controle de qualidade
  (densidade de líquido sob a referência) para as ressalvas.
* Caso cuja TC o carregador do produto recusa (ex.: espaçamento irregular entre cortes) é
  abstenção: Dice 0, no denominador.

Grava em ``/root/medai-cache/eval-preds/totalseg-pleural_pericard_effusion/plethora/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import shutil
import sys
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

DATA = Path("/root/medai-cache/datasets/plethora")
RAW = DATA / "raw"
OUT = Path("/root/medai-cache/eval-preds/totalseg-pleural_pericard_effusion/plethora")
TCIA = "https://www.cancerimagingarchive.net/wp-content/uploads/"
NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
EFFUSIONS_ZIP = "PleThora-Effusions-June-2020.zip"
CAVITIES_ZIP = "PleThora-Thoracic_Cavities-June-2020.zip"
CSV_NAME = "Thoracic-and-Pleural-Effusion-Segmentations-April-2020.csv"
RAW_SHA256 = {
    EFFUSIONS_ZIP: "5dd07c327fb5723c5bbb48f2a02d7f365513d3ad136811fbe4def330ef2d7f6a",
    CAVITIES_ZIP: "6dfcb60e46c7b0ccf240bc5d13acb1c45c8d2f4922223f7b2fbd5e37acff2be0",
    CSV_NAME: "e17eb7c206d4fd2c64131b3736c7c826e0489e8a2a1e257b42b5be71aed629fd",
}
TRAIN_ZIP_NAME = "Dataset315_pleural_pericard_effusion.zip"
TRAIN_ZIP_BYTES = 8993659396
TRAIN_ZIP_MD5 = "b5327e8b7bdf32b841d8810ed1bc43a0"  # API do Zenodo, registro 20272295
TRAIN_ZIP_URL = (
    "https://zenodo.org/records/20272295/files/Dataset315_pleural_pericard_effusion.zip?download=1"
)
N_EXPECTED = 78
#: O TCIA documenta máscaras em RPI e DICOM em RAI: só o eixo ântero-posterior (y) inverte.
RPI_TO_DICOM = (False, True, False)
FLUID_HU = (-100.0, 100.0)
QA_MARGIN = 0.05
LINEAGE_NCC_MATCH = 0.6
LINEAGE_HIGHPASS_SIGMA = 4.0  # voxels de 1,5 mm: tira a silhueta do corpo, comum a todo tórax
LABEL = "pleural_effusion"


# --------------------------------------------------------------------------- arquivos brutos
def fetch_raw() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, digest in RAW_SHA256.items():
        path = RAW / name
        if not path.is_file():
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(TCIA + name, timeout=120) as resp:  # noqa: S310
                tmp.write_bytes(resp.read())
            tmp.replace(path)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != digest:
            raise SystemExit(f"sha256 divergente em {name}: {got}")


def _csv_rows() -> dict[str, dict[str, str]]:
    with (RAW / CSV_NAME).open(newline="", encoding="utf-8") as fh:
        return {r["PatientID"]: r for r in csv.DictReader(fh)}


def _mask_members(zip_name: str) -> dict[str, dict[str, str]]:
    """``{paciente: {papel: membro}}`` do zip de máscaras."""
    out: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(RAW / zip_name) as zf:
        for name in zf.namelist():
            if not name.endswith(".nii.gz"):
                continue
            stem = name.rsplit("/", 1)[-1].removesuffix(".nii.gz")
            pid = stem.split("_", 1)[0]
            role = stem.split("_", 1)[1]
            out.setdefault(pid, {})[role] = name
    return out


def _nbia(path: str) -> Any:
    with urllib.request.urlopen(NBIA + path, timeout=120) as resp:  # noqa: S310
        return json.loads(resp.read() or b"[]")


# --------------------------------------------------------------------------- seleção
def select() -> list[dict[str, Any]]:
    fetch_raw()
    rows = _csv_rows()
    masks = _mask_members(EFFUSIONS_ZIP)
    flagged = {pid for pid, r in rows.items() if r["Effusion.Event"].strip() in {"1", "1.0"}}
    if flagged != set(masks):
        raise SystemExit(
            f"CSV e zip divergem: só no CSV {sorted(flagged - set(masks))}, "
            f"só no zip {sorted(set(masks) - flagged)}"
        )
    out = []
    for pid in sorted(flagged):
        if "effusion_first_reviewer" not in masks[pid]:
            raise SystemExit(f"{pid}: sem máscara do primeiro revisor")
        r = rows[pid]
        out.append(
            {
                "patient_id": pid,
                "primary_reviewer": r["Primary.Effusion.Reviewer"],
                "secondary_reviewer": r["Secondary.Effusion.Reviewer"],
                "right_volume_ml_csv": r["Right.Pleural.Effusion.Volume"],
                "left_volume_ml_csv": r["Left.Pleural.Effusion.Volume"],
                "dsc_rad3_rad4_csv": r["Rad3-Rad4.Effusion.DSC"],
                "dim_xyz_csv": f"{r['Dim.x']}x{r['Dim.y']}x{r['Dim.z']}",
            }
        )
    if len(out) != N_EXPECTED:
        raise SystemExit(f"{len(out)} casos; o pré-registro espera {N_EXPECTED}")
    return out


def write_selection() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    sel = select()
    for row in sel:
        series = [
            s
            for s in _nbia(f"getSeries?Collection=NSCLC-Radiomics&PatientID={row['patient_id']}")
            if s.get("Modality") == "CT"
        ]
        if len(series) != 1:
            raise SystemExit(f"{row['patient_id']}: {len(series)} séries de TC no NBIA")
        row["series_uid"] = series[0]["SeriesInstanceUID"]
        row["image_count"] = int(series[0]["ImageCount"])
        row["manufacturer"] = series[0].get("Manufacturer", "")
        row["model"] = series[0].get("ManufacturerModelName", "")
        row["license"] = series[0].get("LicenseName", "")
    path = OUT / "selection.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sel[0]))
        writer.writeheader()
        writer.writerows(sel)
    return path


def _selection() -> list[dict[str, str]]:
    with (OUT / "selection.csv").open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- download
def series_dir(pid: str) -> Path:
    return DATA / "dicom" / pid / "series"


def download(limit: int | None) -> None:
    for row in _selection()[: limit or None]:
        pid = row["patient_id"]
        dest = series_dir(pid)
        marker = dest.parent / ".medai-series.json"
        if marker.is_file():
            continue
        url = NBIA + f"getImage?SeriesInstanceUID={row['series_uid']}"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=600) as resp:  # noqa: S310
                    blob = resp.read()
                break
            except OSError:
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit(f"{pid}: download falhou")
        staging = dest.parent / ".staging"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            for info in zf.infolist():
                target = (staging / info.filename).resolve()
                if staging.resolve() not in target.parents:
                    raise SystemExit(f"membro inseguro no zip {pid}: {info.filename!r}")
            zf.extractall(staging)  # noqa: S202 - membros validados acima
        files = sorted(staging.rglob("*.dcm"))
        if len(files) != int(row["image_count"]):
            raise SystemExit(f"{pid}: {len(files)} cortes; NBIA declara {row['image_count']}")
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for f in files:
            shutil.move(str(f), str(dest / f.name))
        shutil.rmtree(staging)
        facts = {
            "series_uid": row["series_uid"],
            "n_files": len(files),
            "zip_sha256": hashlib.sha256(blob).hexdigest(),
            "zip_bytes": len(blob),
        }
        marker.write_text(json.dumps(facts, indent=1), encoding="utf-8")
        print(pid, len(files), facts["zip_sha256"][:12], flush=True)


# --------------------------------------------------------------------------- máscaras
def _load_mask(zip_name: str, member: str) -> Any:
    import nibabel as nib
    import numpy as np

    with zipfile.ZipFile(RAW / zip_name) as zf:
        blob = zf.read(member)
    img: Any = nib.Nifti1Image.from_bytes(zlib.decompress(blob, 31))
    return np.asarray(img.dataobj) > 0


def _flip(arr: Any, flips: tuple[bool, bool, bool]) -> Any:
    import numpy as np

    axes = tuple(i for i, f in enumerate(flips) if f)
    return np.flip(arr, axes) if axes else arr


def mask_zyx(mask_xyz: Any, flips: tuple[bool, bool, bool]) -> Any:
    """Máscara XYZ do PleThora -> grade ZYX da TC carregada, após as inversões."""
    import numpy as np

    return np.ascontiguousarray(np.transpose(_flip(mask_xyz, flips), (2, 1, 0)))


def _ct_hu(pid: str) -> Any:
    from radiologyai.analysis.imaging import load_series

    return load_series(series_dir(pid))


def orient() -> Path:
    """Controle de qualidade da conversão fixa RPI -> grade do DICOM (não decide nada).

    Para cada caso, a fração dos voxels da referência com densidade de líquido
    (-100 a 100 HU) sob cada uma das 8 inversões de eixo. A conversão aplicada é sempre
    ``RPI_TO_DICOM``; o relatório só lista os casos em que outra inversão casa melhor com a
    TC, para a ressalva do registro.
    """
    import numpy as np

    eff = _mask_members(EFFUSIONS_ZIP)
    rows = []
    for row in _selection():
        pid = row["patient_id"]
        try:
            pixels = np.asarray(_ct_hu(pid).pixels)
        except Exception as exc:  # noqa: BLE001 - o carregador do produto recusa; registrado
            rows.append({"patient_id": pid, "ct_load_error": f"{type(exc).__name__}: {exc}"})
            continue
        mask = _load_mask(EFFUSIONS_ZIP, eff[pid]["effusion_first_reviewer"])
        if mask.shape != pixels.shape[::-1]:
            raise SystemExit(f"{pid}: máscara {mask.shape} vs TC {pixels.shape[::-1]} (x, y, z)")
        fluid = (pixels >= FLUID_HU[0]) & (pixels <= FLUID_HU[1])
        scores = {
            flips: float(fluid[mask_zyx(mask, flips)].mean())
            for flips in itertools.product((False, True), repeat=3)
        }
        best = max(scores, key=lambda f: scores[f])
        rows.append(
            {
                "patient_id": pid,
                "fluid_fraction_applied": scores[RPI_TO_DICOM],
                "best_flips": list(best),
                "fluid_fraction_best": scores[best],
                "better_by_gt_0_05": scores[best] - scores[RPI_TO_DICOM] > QA_MARGIN,
            }
        )
    applied = [r["fluid_fraction_applied"] for r in rows if "fluid_fraction_applied" in r]
    result = {
        "applied_flips_xyz": list(RPI_TO_DICOM),
        "rule": "conversão fixa RPI -> RAI documentada pelo TCIA (inversão do eixo A-P)",
        "fluid_hu": list(FLUID_HU),
        "median_fluid_fraction_applied": float(np.median(applied)),
        "n_better_by_gt_0_05": sum(bool(r.get("better_by_gt_0_05")) for r in rows),
        "rows": rows,
    }
    path = OUT / "orientation.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- linhagem
def _projections(vol_xyz: Any) -> tuple[Any, Any]:
    """Projeções médias coronal (x, z) e sagital (y, z) do volume passado em filtro passa-alta.

    Sem o filtro, a silhueta do tórax domina e duas TCs quaisquer correlacionam acima de 0,9;
    com ele, sobram costelas, coluna e vasos, que são individuais.
    """
    import numpy as np
    from scipy.ndimage import gaussian_filter

    v = np.clip(vol_xyz.astype(np.float32), -1000, 1000)
    v = v - gaussian_filter(v, LINEAGE_HIGHPASS_SIGMA)
    return v.mean(axis=1), v.mean(axis=0)


def _ncc_max(small: Any, big: Any) -> float:
    """Correlação normalizada máxima de ``small`` deslizando dentro de ``big`` (2D)."""
    import numpy as np
    from scipy.signal import fftconvolve

    if small.size > big.size:
        small, big = big, small
    # o maior precisa cobrir o menor em cada eixo: completa com a média (sem sinal novo)
    pad = [(0, max(0, small.shape[i] - big.shape[i])) for i in range(2)]
    if any(p[1] for p in pad):
        big = np.pad(big, pad, constant_values=float(big.mean()))
    t = small - small.mean()
    tn = float(np.sqrt((t**2).sum()))
    if tn == 0:
        return 0.0
    num = fftconvolve(big, t[::-1, ::-1], mode="valid")
    ones = np.ones_like(small)
    s1 = fftconvolve(big, ones, mode="valid")
    s2 = fftconvolve(big**2, ones, mode="valid")
    var = np.maximum(s2 - s1**2 / small.size, 1e-6)
    return float((num / (np.sqrt(var) * tn)).max())


def _resample_iso(image: Any, mm: float = 1.5) -> Any:
    """TC (ZYX, afim LPS) -> volume XYZ em RAS com espaçamento isotrópico ``mm``."""
    import numpy as np
    from scipy.ndimage import zoom

    vol = np.transpose(np.asarray(image.pixels, dtype=np.float32), (2, 1, 0))
    aff = np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(image.affine_lps)
    spacing = np.sqrt((aff[:3, :3] ** 2).sum(axis=0))
    out = zoom(vol, spacing / mm, order=1)
    for axis in range(3):  # leva cada eixo ao sentido RAS positivo, como o nnU-Net reorientado
        if aff[axis, axis] < 0:
            out = np.flip(out, axis)
    return out


def train_zip() -> Path:
    """Zip de treino do Dataset315, baixado inteiro uma vez e conferido pelo md5 do Zenodo.

    Requisições Range em série esbarram no limite de taxa do Zenodo (HTTP 429); um download
    contínuo, retomável, não.
    """
    path = DATA / TRAIN_ZIP_NAME
    if not path.is_file() or path.stat().st_size != TRAIN_ZIP_BYTES:
        import subprocess

        subprocess.run(
            [
                "curl",
                "-sS",
                "-C",
                "-",
                "--retry",
                "5",
                "--retry-delay",
                "30",
                "-o",
                str(path),
                TRAIN_ZIP_URL,
            ],
            check=True,
        )
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    if digest.hexdigest() != TRAIN_ZIP_MD5:
        raise SystemExit(f"md5 divergente em {path}: {digest.hexdigest()}")
    return path


def train_projections(limit: int | None = None) -> dict[str, Any]:
    """Projeções das imagens de treino do Dataset315 (cache local)."""
    import nibabel as nib
    import numpy as np

    cache = DATA / "ds315_projections_highpass.npz"
    if cache.is_file():
        loaded = np.load(cache, allow_pickle=True)
        return dict(loaded["proj"].item())
    train: dict[str, Any] = {}
    with zipfile.ZipFile(train_zip()) as zf:
        members = [i for i in zf.infolist() if i.filename.startswith("imagesTr/")]
        for k, info in enumerate(members[: limit or None]):
            img: Any = nib.Nifti1Image.from_bytes(zlib.decompress(zf.read(info), 31))
            vol = np.asarray(img.dataobj)
            for axis in range(3):
                if img.affine[axis, axis] < 0:
                    vol = np.flip(vol, axis)
            train[info.filename.split("/")[1][:-12]] = _projections(vol)
            if k % 50 == 0:
                print(f"treino {k}/{len(members)}", flush=True)
    if limit is None:
        np.savez_compressed(cache, proj=np.array(train, dtype=object))
    return train


def lineage(limit: int | None) -> Path:
    """Procura cada TC do PleThora entre as 600 imagens de treino do Dataset315 (Zenodo).

    Independe de coordenadas: projeções coronal e sagital, em passa-alta, da TC reamostrada a
    1,5 mm contra as das imagens de treino, com busca de translação (o treino é recortado). Um
    par com correlação normalizada >= 0,6 nas duas projeções conta como sobreposição.
    Controle positivo por caso: a mesma TC reamostrada por outro caminho (spline cúbica,
    deslocada um voxel) e recortada, como o treino, precisa passar do limiar.
    """
    import numpy as np
    from scipy.ndimage import zoom

    train = train_projections(limit)
    rows = []
    for row in _selection():
        pid = row["patient_id"]
        try:
            vol = _resample_iso(_ct_hu(pid))
        except Exception as exc:  # noqa: BLE001 - registrado; o caso fica sem checagem
            rows.append({"patient_id": pid, "ct_load_error": f"{type(exc).__name__}: {exc}"})
            continue
        cor, sag = _projections(vol)
        alt = zoom(vol[1:, 1:, 1:], 1.0, order=3)
        a = alt.shape
        alt = alt[a[0] // 8 : -a[0] // 8, a[1] // 10 : -a[1] // 10, a[2] // 6 :]
        pcor, psag = _projections(alt)
        positive = min(_ncc_max(pcor, cor), _ncc_max(psag, sag))
        scores = sorted(
            ((min(_ncc_max(tc, cor), _ncc_max(ts, sag)), case) for case, (tc, ts) in train.items()),
            reverse=True,
        )
        rows.append(
            {
                "patient_id": pid,
                "best_case": scores[0][1],
                "best_ncc": scores[0][0],
                "second_ncc": scores[1][0],
                "median_ncc": float(np.median([sc for sc, _ in scores])),
                "positive_control_ncc": positive,
                "match": bool(scores[0][0] >= LINEAGE_NCC_MATCH),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    checked = [r for r in rows if "best_ncc" in r]
    result = {
        "train_zip": TRAIN_ZIP_URL,
        "n_train_images": len(train),
        "rule": f"min(NCC coronal, NCC sagital) em passa-alta >= {LINEAGE_NCC_MATCH}",
        "n_checked": len(checked),
        "n_matches": sum(r["match"] for r in checked),
        "positive_controls_passed": sum(
            r["positive_control_ncc"] >= LINEAGE_NCC_MATCH for r in checked
        ),
        "max_best_ncc": max(r["best_ncc"] for r in checked),
        "rows": rows,
    }
    path = OUT / "lineage.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- predição
def predict_one(pid: str, weights_dir: Path) -> dict[str, Any]:
    import numpy as np

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.registry import Registry
    from radiologyai.catalog.schema import ExamType
    from radiologyai.config.settings import Settings

    registry = Registry(weights_dir=weights_dir, settings=Settings(weights_dir=weights_dir))
    t0 = time.monotonic()
    image = _ct_hu(pid)
    upstream_id = "totalseg-total-3mm"
    total = registry.load(upstream_id)
    base = ModelInputs(images=(image,), exam_type=ExamType.CT_CHEST)
    qa_total = total.applicability(base)
    if not qa_total.applicable:
        raise RuntimeError(f"{upstream_id} não aplicável: {qa_total.reasons}")
    total_out = total.predict(base)
    t_total = time.monotonic() - t0
    eff = registry.load("totalseg-pleural-pericard-effusion")
    inputs = ModelInputs(
        images=(image,), exam_type=ExamType.CT_CHEST, upstream={upstream_id: total_out}
    )
    qa = eff.applicability(inputs)
    row: dict[str, Any] = {
        "patient_id": pid,
        "input_sha256": image.sha256,
        "n_slices": int(image.pixels.shape[0]),
        "spacing_zyx_mm": json.dumps(image.spacing_mm),
        "applicable": qa.applicable,
        "abstention": ",".join(r.value for r in qa.reasons),
        "seconds_total3mm": round(t_total, 1),
    }
    if qa.applicable:
        t1 = time.monotonic()
        out = eff.predict(inputs)
        row["seconds_effusion"] = round(time.monotonic() - t1, 1)
        lm = out.labelmaps[0]
        code = {v: k for k, v in lm.labels.items()}[LABEL]
        pred = np.asarray(lm.array) == code
        masks = OUT / "masks"
        masks.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(masks / f"{pid}.npz", pred=np.packbits(pred), shape=pred.shape)
        meas = {m.key: m for m in out.measurements}
        row["pleural_effusion_volume_ml"] = meas["pleural_effusion_volume_ml"].value
        row["warnings"] = " | ".join(out.warnings)
    registry.unload_all()
    return row


def predict(pids: list[str], weights_dir: Path) -> None:
    rows_dir = OUT / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    for pid in pids:
        target = rows_dir / f"{pid}.json"
        if target.is_file():
            continue
        try:
            row = predict_one(pid, weights_dir)
        except Exception as exc:  # noqa: BLE001 - registrado como falha, nunca substituído
            row = {"patient_id": pid, "error": f"{type(exc).__name__}: {exc}"}
        target.write_text(json.dumps(row, indent=1, default=str), encoding="utf-8")
        print(json.dumps(row, default=str), flush=True)


# --------------------------------------------------------------------------- evidência
def _dice(a: Any, b: Any) -> float:
    import numpy as np

    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return float("nan")
    return 2.0 * int(np.logical_and(a, b).sum()) / denom


def evidence() -> Path:
    """``evidence.parquet``: Dice por paciente (coluna ``dice``) e análises secundárias."""
    import numpy as np
    import pandas as pd

    flips = RPI_TO_DICOM
    eff = _mask_members(EFFUSIONS_ZIP)
    sel = _selection()
    out = []
    for row in sel:
        pid = row["patient_id"]
        ref = mask_zyx(_load_mask(EFFUSIONS_ZIP, eff[pid]["effusion_first_reviewer"]), flips)
        second = mask_zyx(_load_mask(EFFUSIONS_ZIP, eff[pid]["effusion_second_reviewer"]), flips)
        pred_row = json.loads((OUT / "rows" / f"{pid}.json").read_text(encoding="utf-8"))
        npz = OUT / "masks" / f"{pid}.npz"
        if npz.is_file():
            z = np.load(npz)
            shape = tuple(int(s) for s in z["shape"])
            pred = np.unpackbits(z["pred"])[: int(np.prod(shape))].reshape(shape).astype(bool)
            if pred.shape != ref.shape:
                raise SystemExit(f"{pid}: predição {pred.shape} vs referência {ref.shape}")
            d1 = _dice(pred, ref)
            d2 = _dice(pred, second)
            status = "ok" if pred.any() else "empty_prediction"
        else:
            d1 = d2 = 0.0
            status = "error" if "error" in pred_row else "abstained"
        if not ref.any():
            raise SystemExit(f"{pid}: referência vazia")
        out.append(
            {
                "patient_id": pid,
                "image_id": pid,
                "dice": 0.0 if np.isnan(d1) else d1,
                "dice_vs_second_reviewer": 0.0 if np.isnan(d2) else d2,
                "dice_interreader": _dice(ref, second),
                "status": status,
                "ref_voxels": int(ref.sum()),
                "pred_volume_ml": pred_row.get("pleural_effusion_volume_ml"),
            }
        )
    frame = pd.DataFrame(out)
    target = OUT / "evidence.parquet"
    frame.to_parquet(target, index=False)
    print(f"{len(frame)} casos; status: {frame.status.value_counts().to_dict()} -> {target}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    dl = sub.add_parser("download")
    dl.add_argument("--limit", type=int, default=None)
    sub.add_parser("orient")
    ln = sub.add_parser("lineage")
    ln.add_argument("--limit", type=int, default=None)
    pr = sub.add_parser("predict")
    pr.add_argument("--one", action="append", default=[])
    pr.add_argument("--limit", type=int, default=None)
    pr.add_argument("--weights-dir", type=Path, default=Path("/root/medai-cache/weights/registry"))
    sub.add_parser("evidence")
    args = parser.parse_args()
    if args.cmd == "select":
        print(write_selection())
    elif args.cmd == "download":
        download(args.limit)
    elif args.cmd == "orient":
        print(orient())
    elif args.cmd == "lineage":
        print(lineage(args.limit))
    elif args.cmd == "predict":
        pids = args.one or [r["patient_id"] for r in _selection()[: args.limit or None]]
        predict(pids, args.weights_dir)
    elif args.cmd == "evidence":
        evidence()
    return 0


if __name__ == "__main__":
    sys.exit(main())
