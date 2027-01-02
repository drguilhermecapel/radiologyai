#!/usr/bin/env python
"""Colorectal-Liver-Metastases (TCIA): lesões hepáticas do TotalSegmentator contra especialista.

Subcomandos::

    predict_ct_crlm.py select     # grava selection.csv (os 197 pacientes; uma TC e um SEG cada)
    predict_ct_crlm.py download   # baixa a TC e o DICOM SEG de cada paciente do NBIA (TCIA)
    predict_ct_crlm.py reference  # converte os segmentos de tumor do SEG para a grade da TC
    predict_ct_crlm.py lineage    # procura os 197 exames entre as imagens de treino publicadas
    predict_ct_crlm.py msd08-in-ds591  # procura as 443 TC do MSD Task08 no treino do Dataset591
    predict_ct_crlm.py predict    # roda o adaptador REAL por exame; guarda a máscara prevista
    predict_ct_crlm.py evidence   # Dice por caso -> evidence.parquet (desfecho segmentation)

``--model`` escolhe o modelo (``totalseg-liver-lesions``, padrão, ou ``totalseg-liver-vessels``)
para lineage, predict e evidence. As regras pré-especificadas ficam nos itens
``totalseg-liver-lesions@crlm`` e ``totalseg-liver-vessels@crlm`` de
``evidence/measured/plan.yaml`` e no datasheet ``docs/datasheets/crlm.md``.

Seleção e referência são da coorte (``COHORT``); predição, linhagem e evidência ficam no
diretório de cada modelo (``MODELS[...]["out"]``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import predict_ct_plethora as shared  # noqa: E402 - utilitários de linhagem e Dice

DATA = Path("/root/medai-cache/datasets/crlm")
# seleção (selection.csv) e referência (reference/*.npz) pertencem à coorte
COHORT = Path("/root/medai-cache/eval-preds/totalseg-liver_lesions/crlm")
MODELS: dict[str, dict[str, Any]] = {
    "totalseg-liver-lesions": {
        "out": COHORT,
        "label": "liver_lesions",
        "volume_key": "liver_lesions_volume_ml",
        "train": "ds591",
    },
    "totalseg-liver-vessels": {
        "out": Path("/root/medai-cache/eval-preds/totalseg-liver_vessels/crlm"),
        "label": "liver_tumor",
        "volume_key": "liver_tumor_volume_ml",
        "train": "msd08",
    },
}
MODEL_ID = "totalseg-liver-lesions"  # main() troca por --model
OUT = MODELS[MODEL_ID]["out"]
MSD08_PROJ = Path("/root/medai-cache/datasets/msd-task08/msd08_projections_highpass.npz")
N_MSD08_TRAIN, N_MSD08_TEST = 303, 140
NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
COLLECTION = "Colorectal-Liver-Metastases"
N_EXPECTED = 197
TRAIN_ZIP_URL = "https://zenodo.org/api/records/20272572/files/Dataset591_liver_lesions.zip/content"
TRAIN_ZIP_BYTES = 38869495182
TRAIN_ZIP_MD5 = "011600e99ba0fee03ffc10115df00e30"
N_TRAIN_EXPECTED = 842


# --------------------------------------------------------------------------- seleção
def _nbia(path: str) -> Any:
    with urllib.request.urlopen(NBIA + path, timeout=120) as resp:  # noqa: S310
        return json.loads(resp.read())


def select() -> list[dict[str, Any]]:
    """Uma série CT e uma série SEG por paciente; qualquer outro arranjo interrompe."""
    series = _nbia(f"getSeries?Collection={COLLECTION}")
    by_pid: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for s in series:
        by_pid.setdefault(s["PatientID"], {}).setdefault(s["Modality"], []).append(s)
    rows = []
    for pid in sorted(by_pid):
        mods = by_pid[pid]
        if sorted(mods) != ["CT", "SEG"] or len(mods["CT"]) != 1 or len(mods["SEG"]) != 1:
            raise SystemExit(f"{pid}: séries inesperadas {[(m, len(v)) for m, v in mods.items()]}")
        ct, seg = mods["CT"][0], mods["SEG"][0]
        if ct["StudyInstanceUID"] != seg["StudyInstanceUID"]:
            raise SystemExit(f"{pid}: SEG em outro estudo")
        rows.append(
            {
                "patient_id": pid,
                "ct_series_uid": ct["SeriesInstanceUID"],
                "ct_image_count": int(ct["ImageCount"]),
                "seg_series_uid": seg["SeriesInstanceUID"],
                "manufacturer": ct.get("Manufacturer", ""),
                "model": ct.get("ManufacturerModelName", ""),
            }
        )
    if len(rows) != N_EXPECTED:
        raise SystemExit(f"{len(rows)} pacientes; esperados {N_EXPECTED}")
    return rows


def write_selection() -> Path:
    rows = select()
    COHORT.mkdir(parents=True, exist_ok=True)
    path = COHORT / "selection.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _selection() -> list[dict[str, str]]:
    with (COHORT / "selection.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def ct_dir(pid: str) -> Path:
    return DATA / "dicom" / pid / "ct"


def seg_dir(pid: str) -> Path:
    return DATA / "dicom" / pid / "seg"


def _fetch_series(uid: str, dest: Path, expected: int | None) -> dict[str, Any]:
    url = NBIA + f"getImage?SeriesInstanceUID={uid}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=900) as resp:  # noqa: S310
                blob = resp.read()
            break
        except OSError:
            time.sleep(15 * (attempt + 1))
    else:
        raise SystemExit(f"{uid}: download falhou")
    staging = dest.parent / f".staging-{dest.name}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for info in zf.infolist():
            target = (staging / info.filename).resolve()
            if staging.resolve() not in target.parents:
                raise SystemExit(f"membro inseguro no zip {uid}: {info.filename!r}")
        zf.extractall(staging)  # noqa: S202 - membros validados acima
    files = sorted(staging.rglob("*.dcm"))
    if expected is not None and len(files) != expected:
        raise SystemExit(f"{uid}: {len(files)} arquivos; NBIA declara {expected}")
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for f in files:
        shutil.move(str(f), str(dest / f.name))
    shutil.rmtree(staging)
    return {
        "series_uid": uid,
        "n_files": len(files),
        "zip_sha256": hashlib.sha256(blob).hexdigest(),
        "zip_bytes": len(blob),
    }


def download(limit: int | None) -> None:
    for row in _selection()[: limit or None]:
        pid = row["patient_id"]
        marker = DATA / "dicom" / pid / ".medai-series.json"
        if marker.is_file():
            continue
        facts = {
            "ct": _fetch_series(row["ct_series_uid"], ct_dir(pid), int(row["ct_image_count"])),
            "seg": _fetch_series(row["seg_series_uid"], seg_dir(pid), 1),
        }
        marker.write_text(json.dumps(facts, indent=1), encoding="utf-8")
        print(pid, facts["ct"]["n_files"], facts["ct"]["zip_sha256"][:12], flush=True)


# --------------------------------------------------------------------------- referência
TUMOR_CODE = "4147007"  # SNOMED CT "Mass": segmentos Tumor_N do SEG


def _ct_hu(pid: str) -> Any:
    from radiologyai.analysis.imaging import load_series

    return load_series(ct_dir(pid))


def seg_tumor_mask(seg_path: Path, image: Any) -> tuple[Any, dict[str, Any]]:
    """União dos segmentos de tumor do DICOM SEG na grade ZYX da TC carregada pelo produto."""
    import numpy as np

    def tumors(ds: Any) -> set[int]:
        return {
            int(s.SegmentNumber)
            for s in ds.SegmentSequence
            if s.SegmentedPropertyTypeCodeSequence[0].CodeValue == TUMOR_CODE
        }

    mask, tumor_numbers, n_frames = seg_segments_mask(seg_path, image, tumors, "tumor")
    aff = np.asarray(image.affine_lps, dtype=float)
    facts = {
        "n_tumor_segments": len(tumor_numbers),
        "n_tumor_frames": n_frames,
        "tumor_voxels": int(mask.sum()),
        "tumor_volume_ml": float(mask.sum() * abs(np.linalg.det(aff[:3, :3])) / 1000.0),
    }
    return mask, facts


def seg_segments_mask(
    seg_path: Path, image: Any, pick: Any, what: str
) -> tuple[Any, set[int], int]:
    """União dos segmentos escolhidos por ``pick(ds)`` na grade ZYX da TC do produto.

    Cada voxel marcado no SEG vai para a TC pelas coordenadas do paciente: posição e
    orientação DICOM do quadro (ImagePositionPatient, ImageOrientationPatient, PixelSpacing)
    e o inverso da afim da TC. O índice resultante precisa ser inteiro (tolerância de 0,01
    voxel) e cair dentro da TC; qualquer divergência interrompe. Devolve a máscara, os
    números de segmento escolhidos e o número de quadros deles.
    """
    import numpy as np
    import pydicom

    ds = pydicom.dcmread(seg_path)
    if ds.SegmentationType != "BINARY":
        raise SystemExit(f"{seg_path}: SEG {ds.SegmentationType}")
    numbers = set(pick(ds))
    if not numbers:
        raise SystemExit(f"{seg_path}: sem segmento de {what}")
    aff = np.asarray(image.affine_lps, dtype=float)
    inv = np.linalg.inv(aff)
    shape = tuple(int(v) for v in np.asarray(image.pixels).shape)  # z, y, x
    shared_fg = ds.SharedFunctionalGroupsSequence[0]

    def geometry(fg: Any) -> tuple[Any, Any, Any, float, float]:
        po = getattr(fg, "PlaneOrientationSequence", None) or shared_fg.PlaneOrientationSequence
        pm = getattr(fg, "PixelMeasuresSequence", None) or shared_fg.PixelMeasuresSequence
        iop = np.asarray([float(v) for v in po[0].ImageOrientationPatient])
        dr, dc = (float(v) for v in pm[0].PixelSpacing)  # entre linhas, entre colunas
        ipp = np.asarray([float(v) for v in fg.PlanePositionSequence[0].ImagePositionPatient])
        return ipp, iop[:3], iop[3:], dr, dc

    frames = np.asarray(ds.pixel_array).astype(bool)
    if frames.ndim == 2:
        frames = frames[None]
    mask = np.zeros(shape, dtype=bool)
    n_frames = 0
    for k, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        number = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        if number not in numbers:
            continue
        n_frames += 1
        rows, cols = np.nonzero(frames[k])
        if rows.size == 0:
            continue
        ipp, u_col, v_row, dr, dc = geometry(fg)
        world = (
            ipp[None, :] + cols[:, None] * dc * u_col[None, :] + rows[:, None] * dr * v_row[None, :]
        )
        idx = (inv @ np.c_[world, np.ones(len(world))].T)[:3].T  # x, y, z da TC
        rounded = np.rint(idx)
        if np.abs(idx - rounded).max() > 0.01:
            raise SystemExit(f"{seg_path}: quadro {k} não cai em voxels inteiros da TC")
        xi, yi, zi = (rounded[:, i].astype(int) for i in range(3))
        if (
            xi.min() < 0
            or yi.min() < 0
            or zi.min() < 0
            or xi.max() >= shape[2]
            or yi.max() >= shape[1]
            or zi.max() >= shape[0]
        ):
            raise SystemExit(f"{seg_path}: quadro {k} fora da TC")
        mask[zi, yi, xi] = True
    return mask, numbers, n_frames


def reference() -> Path:
    """Grava a máscara de referência de cada paciente (sem olhar o modelo)."""
    import numpy as np

    out_dir = COHORT / "reference"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in _selection():
        pid = row["patient_id"]
        target = out_dir / f"{pid}.npz"
        try:
            image = _ct_hu(pid)
        except Exception as exc:  # noqa: BLE001 - recusa do carregador: registrada, Dice 0
            rows.append({"patient_id": pid, "ct_load_error": f"{type(exc).__name__}: {exc}"})
            print(json.dumps(rows[-1]), flush=True)
            continue
        seg_files = sorted(seg_dir(pid).glob("*.dcm"))
        mask, facts = seg_tumor_mask(seg_files[0], image)
        np.savez_compressed(target, ref=np.packbits(mask), shape=mask.shape)
        rows.append({"patient_id": pid, **facts})
        print(json.dumps(rows[-1]), flush=True)
    path = COHORT / "reference.json"
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return path


def _load_packed(path: Path, key: str) -> Any:
    import numpy as np

    z = np.load(path)
    shape = tuple(int(s) for s in z["shape"])
    return np.unpackbits(z[key])[: int(np.prod(shape))].reshape(shape).astype(bool)


# --------------------------------------------------------------------------- linhagem
def _nifti_iso(img: Any, mm: float = 1.5) -> Any:
    """Volume NIfTI (XYZ, afim RAS do nibabel) -> XYZ em RAS com espaçamento isotrópico."""
    import numpy as np
    from scipy.ndimage import zoom

    vol = np.asarray(img.dataobj, dtype=np.float32)
    aff = np.asarray(img.affine, dtype=float)
    spacing = np.sqrt((aff[:3, :3] ** 2).sum(axis=0))
    out = zoom(vol, spacing / mm, order=1)
    for axis in range(3):
        if aff[axis, axis] < 0:
            out = np.flip(out, axis)
    return out


def _stream_members(stream: Any, digest: Any, offset: int = 0) -> Any:
    """Percorre um zip lido em fluxo (cabeçalhos locais com tamanhos, sem descritor de dados).

    ``offset`` é a posição em bytes do primeiro cabeçalho local no arquivo (retomada por
    Range). Gera ``(nome, bytes_descomprimidos, posição_do_próximo_membro)``, conferindo o
    CRC32 de cada membro; ao achar o diretório central, consome o resto do fluxo para o md5.
    """
    import struct
    import zlib

    pos = offset

    def read(n: int) -> bytes:
        nonlocal pos
        chunks = []
        while n:
            chunk = stream.read(min(n, 1 << 22))
            if not chunk:
                raise ConnectionError(f"fluxo do zip terminou no meio de um membro (byte {pos})")
            digest.update(chunk)
            chunks.append(chunk)
            n -= len(chunk)
            pos += len(chunk)
        return b"".join(chunks)

    first = True
    while True:
        sig = read(4)
        if first and sig != b"PK\x03\x04":
            raise SystemExit(f"o fluxo não começa por um membro de zip: {sig!r}")
        first = False
        if sig != b"PK\x03\x04":
            while True:  # diretório central e fim: só conta para o md5
                chunk = stream.read(1 << 22)
                if not chunk:
                    return
                digest.update(chunk)
        header = read(26)
        _ver, flag, method, _t, _d, crc, csize, usize, nlen, elen = struct.unpack(
            "<HHHHHIIIHH", header
        )
        name = read(nlen).decode("utf-8")
        read(elen)
        if flag & 0x08 or csize == 0xFFFFFFFF:
            raise SystemExit(f"{name}: membro sem tamanho no cabeçalho local")
        data = read(csize)
        if method == 8:
            data = zlib.decompress(data, -15)
        elif method != 0:
            raise SystemExit(f"{name}: compressão {method}")
        if len(data) != usize:
            raise SystemExit(f"{name}: {len(data)} bytes; cabeçalho declara {usize}")
        if zlib.crc32(data) != crc:
            raise SystemExit(f"{name}: CRC32 divergente")
        yield name, data, pos


def train_projections(max_attempts: int = 20) -> dict[str, Any]:
    """Projeções em passa-alta das imagens de treino do Dataset591, lidas em fluxo do Zenodo.

    O zip (38,9 GB) não cabe no disco junto com a coorte: cada imagem é descomprimida,
    reamostrada a 1,5 mm e reduzida às duas projeções. O CRC32 de cada membro é conferido;
    o md5 do arquivo só fecha num fluxo sem interrupção. Se a conexão cair, o parcial fica em
    disco com a posição do próximo membro, e a retomada pede só o resto (uma requisição Range).
    """
    import subprocess
    import zlib

    import nibabel as nib
    import numpy as np

    cache = DATA / "ds591_projections_highpass.npz"
    partial = DATA / "ds591_projections_partial.npz"
    if cache.is_file():
        return dict(np.load(cache, allow_pickle=True)["proj"].item())
    DATA.mkdir(parents=True, exist_ok=True)
    train: dict[str, Any] = {}
    offset = 0
    resumed = False
    if partial.is_file():
        z = np.load(partial, allow_pickle=True)
        train, offset, resumed = dict(z["proj"].item()), int(z["offset"]), True

    def save_partial() -> None:
        np.savez(partial, proj=np.array(train, dtype=object), offset=offset)

    digest = hashlib.md5(usedforsecurity=False)
    for attempt in range(max_attempts):
        # -f: resposta de erro (ex.: 429) não entra no fluxo; a nova tentativa começa limpa
        cmd = ["curl", "-fsS", "-L", "--retry", "8", "--retry-delay", "120"]
        if offset:
            cmd += ["-r", f"{offset}-"]
        cmd.append(TRAIN_ZIP_URL)
        try:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:  # noqa: S603
                assert proc.stdout is not None
                for name, data, next_pos in _stream_members(proc.stdout, digest, offset):
                    if name.startswith("imagesTr/"):
                        img: Any = nib.Nifti1Image.from_bytes(zlib.decompress(data, 31))
                        key = name.split("/")[1][: -len("_0000.nii.gz")]
                        train[key] = shared._projections(_nifti_iso(img))
                        if len(train) % 25 == 0:
                            print(f"treino {len(train)}", flush=True)
                    offset = next_pos
                    if name.startswith("imagesTr/") and len(train) % 25 == 0:
                        save_partial()
                if proc.wait() != 0:
                    raise ConnectionError(f"curl terminou com {proc.returncode}")
            break
        except ConnectionError as exc:
            save_partial()
            resumed = True
            digest = hashlib.md5(usedforsecurity=False)
            print(f"tentativa {attempt + 1}: {exc}; retomando do byte {offset}", flush=True)
            time.sleep(120)
    else:
        raise SystemExit("fluxo do treino não terminou")
    if not resumed and digest.hexdigest() != TRAIN_ZIP_MD5:
        raise SystemExit(f"md5 do fluxo {digest.hexdigest()} diverge do Zenodo {TRAIN_ZIP_MD5}")
    if len(train) != N_TRAIN_EXPECTED:
        raise SystemExit(f"{len(train)} imagens de treino; esperadas {N_TRAIN_EXPECTED}")
    np.savez_compressed(cache, proj=np.array(train, dtype=object))
    (DATA / "ds591_integrity.json").write_text(
        json.dumps(
            {
                "members_crc32_verified": True,
                "md5_verified": not resumed,
                "md5_expected": TRAIN_ZIP_MD5,
                "n_images": len(train),
            }
        ),
        encoding="utf-8",
    )
    partial.unlink(missing_ok=True)
    return train


def msd08_projections() -> tuple[dict[str, Any], dict[str, Any]]:
    """(treino, teste) do MSD Task08: {case_id: (coronal, sagital)} em passa-alta a 1,5 mm."""
    import numpy as np

    z = np.load(MSD08_PROJ, allow_pickle=True)
    proj, split = dict(z["proj"].item()), dict(z["split"].item())
    tr = {k: v for k, v in proj.items() if split[k] == "imagesTr"}
    ts = {k: v for k, v in proj.items() if split[k] == "imagesTs"}
    if len(tr) != N_MSD08_TRAIN or len(ts) != N_MSD08_TEST:
        raise SystemExit(f"MSD08: {len(tr)}/{len(ts)}; esperados {N_MSD08_TRAIN}/{N_MSD08_TEST}")
    return tr, ts


def _best(query: tuple[Any, Any], pool: dict[str, Any]) -> list[tuple[float, str]]:
    cor, sag = query
    return sorted(
        (
            (min(shared._ncc_max(tc, cor), shared._ncc_max(ts, sag)), case)
            for case, (tc, ts) in pool.items()
        ),
        reverse=True,
    )


def msd08_in_ds591() -> Path:
    """Procura cada TC do MSD Task08 (treino e teste) entre as 842 imagens do Dataset591.

    Mesmo critério da linhagem (min das NCC coronal e sagital em passa-alta >= 0,6). O MSD
    Task08 inclui a série de ressecções de CRLM do MSKCC de que deriva a coleção CRLM
    (Simpson 2017, doi:10.1245/s10434-017-5896-1); uma imagem do MSD no Dataset591 liga o
    treino do liver_lesions a essa série mesmo sem correspondência direta com o CRLM.
    """
    import numpy as np

    train = train_projections()
    tr, ts = msd08_projections()
    rows = []
    for split, pool in (("imagesTr", tr), ("imagesTs", ts)):
        for case, proj in pool.items():
            scores = _best(proj, train)
            rows.append(
                {
                    "msd08_case": case,
                    "split": split,
                    "best_ds591": scores[0][1],
                    "best_ncc": scores[0][0],
                    "second_ncc": scores[1][0],
                    "median_ncc": float(np.median([sc for sc, _ in scores])),
                    "match": bool(scores[0][0] >= shared.LINEAGE_NCC_MATCH),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    result = {
        "rule": f"min(NCC coronal, NCC sagital) em passa-alta >= {shared.LINEAGE_NCC_MATCH}",
        "n_msd08": len(rows),
        "n_matches": sum(r["match"] for r in rows),
        "max_best_ncc": max(r["best_ncc"] for r in rows),
        "rows": rows,
    }
    COHORT.mkdir(parents=True, exist_ok=True)
    path = COHORT / "msd08_in_ds591.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path


def lineage() -> Path:
    """Procura cada TC da coorte entre as 842 imagens de treino (critério do PleThora).

    Projeções coronal e sagital em passa-alta, a 1,5 mm, com busca de translação; um par com
    correlação normalizada >= 0,6 nas duas conta como sobreposição. Controle positivo por
    caso: a mesma TC reamostrada por outro caminho e recortada precisa passar do limiar.
    """
    import numpy as np
    from scipy.ndimage import zoom

    extra: dict[str, Any] = {}
    if MODELS[MODEL_ID]["train"] == "ds591":
        train = train_projections()
        source = TRAIN_ZIP_URL
    else:
        train, extra = msd08_projections()  # imagesTs: informativo, não é treino
        source = str(MSD08_PROJ)
    rows = []
    for row in _selection():
        pid = row["patient_id"]
        try:
            vol = shared._resample_iso(_ct_hu(pid))
        except Exception as exc:  # noqa: BLE001 - registrado; o caso fica sem checagem
            rows.append({"patient_id": pid, "ct_load_error": f"{type(exc).__name__}: {exc}"})
            continue
        cor, sag = shared._projections(vol)
        alt = zoom(vol[1:, 1:, 1:], 1.0, order=3)
        a = alt.shape
        alt = alt[a[0] // 8 : -a[0] // 8, a[1] // 10 : -a[1] // 10, a[2] // 6 :]
        pcor, psag = shared._projections(alt)
        positive = min(shared._ncc_max(pcor, cor), shared._ncc_max(psag, sag))
        scores = _best((cor, sag), train)
        rows.append(
            {
                "patient_id": pid,
                "best_case": scores[0][1],
                "best_ncc": scores[0][0],
                "second_ncc": scores[1][0],
                "median_ncc": float(np.median([sc for sc, _ in scores])),
                "positive_control_ncc": positive,
                "match": bool(scores[0][0] >= shared.LINEAGE_NCC_MATCH),
            }
        )
        if extra:
            best_ts = _best((cor, sag), extra)[0]
            rows[-1]["best_test_case"], rows[-1]["best_test_ncc"] = best_ts[1], best_ts[0]
        print(json.dumps(rows[-1]), flush=True)
    checked = [r for r in rows if "best_ncc" in r]
    result = {
        "train_source": source,
        "n_train_images": len(train),
        "rule": f"min(NCC coronal, NCC sagital) em passa-alta >= {shared.LINEAGE_NCC_MATCH}",
        "n_checked": len(checked),
        "n_matches": sum(r["match"] for r in checked),
        "positive_controls_passed": sum(
            r["positive_control_ncc"] >= shared.LINEAGE_NCC_MATCH for r in checked
        ),
        "max_best_ncc": max(r["best_ncc"] for r in checked),
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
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
    base = ModelInputs(images=(image,), exam_type=ExamType.CT_ABDOMEN)
    qa_total = total.applicability(base)
    if not qa_total.applicable:
        raise RuntimeError(f"{upstream_id} não aplicável: {qa_total.reasons}")
    total_out = total.predict(base)
    t_total = time.monotonic() - t0
    model = registry.load(MODEL_ID)
    inputs = ModelInputs(
        images=(image,), exam_type=ExamType.CT_ABDOMEN, upstream={upstream_id: total_out}
    )
    qa = model.applicability(inputs)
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
        out = model.predict(inputs)
        row["seconds_model"] = round(time.monotonic() - t1, 1)
        lm = out.labelmaps[0]
        code = {v: k for k, v in lm.labels.items()}[MODELS[MODEL_ID]["label"]]
        pred = np.asarray(lm.array) == code
        masks = OUT / "masks"
        masks.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(masks / f"{pid}.npz", pred=np.packbits(pred), shape=pred.shape)
        meas = {m.key: m for m in out.measurements}
        key = MODELS[MODEL_ID]["volume_key"]
        row[key] = meas[key].value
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
def lesion_counts(pred: Any, ref: Any) -> dict[str, int]:
    """Análise secundária por lesão (conectividade 26).

    Lesão de referência detectada = algum voxel previsto dentro dela; componente previsto sem
    nenhum voxel de referência = falso positivo.
    """
    import numpy as np
    from scipy.ndimage import label

    structure = np.ones((3, 3, 3), dtype=bool)
    ref_lab, n_ref = label(ref, structure=structure)
    pred_lab, n_pred = label(pred, structure=structure)
    hit = set(np.unique(ref_lab[pred & ref]).tolist()) - {0}
    pred_hit = set(np.unique(pred_lab[pred & ref]).tolist()) - {0}
    return {
        "ref_lesions": int(n_ref),
        "ref_lesions_detected": len(hit),
        "pred_components": int(n_pred),
        "pred_components_false_positive": int(n_pred - len(pred_hit)),
    }


def infra_failed(pid: str, out: Path | None = None, archive: Path | None = None) -> bool:
    """Caso com falha de bancada arquivada (linha original de OOM guardada antes da refação).

    O nome do arquivo segue ``<rótulo>__<paciente>__oom.json``, com o rótulo tirado do
    diretório do modelo (``totalseg-liver_lesions`` -> ``liver_lesions``).
    """
    base = out or OUT
    label = base.parent.name.removeprefix("totalseg-")
    # eval-preds/<totalseg-modelo>/<dataset> -> eval-preds/infra-failures
    archive = archive or base.parent.parent / "infra-failures"
    return (archive / f"{label}__{pid}__oom.json").is_file()


def sensitivity_frame(frame: Any) -> Any:
    """Análise conservadora da emenda de 01/01/2027: falha de bancada refeita conta como Dice 0."""
    cons = frame.copy()
    mask = cons["infra_rerun"].astype(bool)
    cons.loc[mask, "dice"] = 0.0
    cons.loc[mask, "status"] = "infra_failure_as_error"
    return cons


def evidence() -> Path:
    """``evidence.parquet``: Dice por paciente (coluna ``dice``) e análises secundárias.

    Também grava ``evidence_conservative.parquet``, igual exceto que os casos com falha de
    bancada refeita (``infra_rerun``) contam como Dice 0 (emenda de 01/01/2027).
    """
    import numpy as np
    import pandas as pd

    out = []
    for row in _selection():
        pid = row["patient_id"]
        pred_row = json.loads((OUT / "rows" / f"{pid}.json").read_text(encoding="utf-8"))
        ref_path = COHORT / "reference" / f"{pid}.npz"
        ref = _load_packed(ref_path, "ref") if ref_path.is_file() else None
        npz = OUT / "masks" / f"{pid}.npz"
        record: dict[str, Any] = {"patient_id": pid, "image_id": pid}
        if ref is not None and not ref.any():
            raise SystemExit(f"{pid}: referência vazia")
        if npz.is_file() and ref is not None:
            pred = _load_packed(npz, "pred")
            if pred.shape != ref.shape:
                raise SystemExit(f"{pid}: predição {pred.shape} vs referência {ref.shape}")
            d = shared._dice(pred, ref)
            record["dice"] = 0.0 if np.isnan(d) else d
            record["status"] = "ok" if pred.any() else "empty_prediction"
            record.update(lesion_counts(pred, ref))
        else:
            record["dice"] = 0.0
            record["status"] = "error" if "error" in pred_row else "abstained"
        record["ref_voxels"] = int(ref.sum()) if ref is not None else None
        record["pred_volume_ml"] = pred_row.get(MODELS[MODEL_ID]["volume_key"])
        record["infra_rerun"] = infra_failed(pid)
        out.append(record)
    frame = pd.DataFrame(out)
    target = OUT / "evidence.parquet"
    frame.to_parquet(target, index=False)
    sensitivity_frame(frame).to_parquet(OUT / "evidence_conservative.parquet", index=False)
    print(f"falhas de bancada refeitas: {int(frame.infra_rerun.sum())}")
    print(f"{len(frame)} casos; status: {frame.status.value_counts().to_dict()} -> {target}")
    return target


def main() -> int:
    global MODEL_ID, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default="totalseg-liver-lesions")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    dl = sub.add_parser("download")
    dl.add_argument("--limit", type=int, default=None)
    sub.add_parser("reference")
    sub.add_parser("train-projections")
    sub.add_parser("lineage")
    sub.add_parser("msd08-in-ds591")
    pr = sub.add_parser("predict")
    pr.add_argument("--one", action="append", default=[])
    pr.add_argument("--limit", type=int, default=None)
    pr.add_argument("--weights-dir", type=Path, default=Path("/root/medai-cache/weights/registry"))
    sub.add_parser("evidence")
    args = parser.parse_args()
    MODEL_ID, OUT = args.model, MODELS[args.model]["out"]
    cohort_cmds = {"select", "download", "reference", "train-projections", "msd08-in-ds591"}
    if args.cmd in cohort_cmds and MODEL_ID != "totalseg-liver-lesions":
        raise SystemExit(f"{args.cmd} é da coorte ou do Dataset591; rode sem --model")
    if args.cmd == "select":
        print(write_selection())
    elif args.cmd == "download":
        download(args.limit)
    elif args.cmd == "reference":
        print(reference())
    elif args.cmd == "train-projections":
        print(len(train_projections()))
    elif args.cmd == "lineage":
        print(lineage())
    elif args.cmd == "msd08-in-ds591":
        print(msd08_in_ds591())
    elif args.cmd == "predict":
        pids = args.one or [r["patient_id"] for r in _selection()[: args.limit or None]]
        predict(pids, args.weights_dir)
    elif args.cmd == "evidence":
        evidence()
    return 0


if __name__ == "__main__":
    sys.exit(main())
