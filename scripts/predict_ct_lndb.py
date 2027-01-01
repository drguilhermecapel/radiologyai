#!/usr/bin/env python
"""LNDb (CHUSJ, Porto): detecção de nódulo pulmonar por TC com o TotalSegmentator ``lung_nodules``.

Subcomandos::

    predict_ct_lndb.py download-meta   # CSV, README, scripts e masks.rar do Zenodo (md5 + sha256)
    predict_ct_lndb.py select          # grava selection.csv/selection.json (população do item)
    predict_ct_lndb.py download        # lê cada .rar em fluxo (sha256/md5 do arquivo inteiro),
                                       # extrai só as TC necessárias e converte para NIfTI
    predict_ct_lndb.py convert         # máscaras dos leitores -> NIfTI e TC deixadas no staging
    predict_ct_lndb.py fetch-deferred  # TC adiadas por falta de disco, por Range, conferidas
                                       # contra o sha256 do bloco gravado no passe completo
    predict_ct_lndb.py reference       # tabela de lesões e conferência das máscaras (sem modelo)
    predict_ct_lndb.py status          # progresso (convertidas, adiadas, disco livre)
    predict_ct_lndb.py predict         # roda o adaptador REAL por TC; guarda a máscara prevista
    predict_ct_lndb.py evidence        # decisão por TC -> evidence.parquet (desfecho detection)

Regras PRÉ-ESPECIFICADAS no item ``totalseg-lung-nodules@lndb`` de
``evidence/measured/plan.yaml`` e em ``docs/datasheets/lndb.md`` (30/12/2026, antes de qualquer
inferência no LNDb):

* Elegíveis: as 236 TC de treino com anotação pública lidas por >= 2 radiologistas
  (``RadN`` de ``trainCTs.csv``). Positiva: >= 1 achado de ``trainNodules_gt.csv`` com
  ``Nodule = 1``, ``AgrLevel >= 2`` e volume de consenso >= 100 mm³. Negativa: nenhum leitor
  marcou, em ``trainNodules.csv``, achado ``Nodule = 1`` com volume >= 100 mm³. As demais
  elegíveis são ambíguas e ficam de fora; as de leitor único também.
* Decisão: volume segmentado total ``lung_nodules_volume_ml`` >= 0,1 mL (ponto
  ``any_volume_ge_0_1ml`` do manifesto), com o portão ``totalseg-total-3mm``.
* Abstenção, erro ou TC recusada contam como ERRO NOS DOIS BRAÇOS: ``y_score = 1 - y_true``
  (falso negativo na positiva, falso positivo na negativa), e ficam no denominador.
* Conversão ``.mhd/.raw`` -> NIfTI sem perdas, no tipo original (int16), com a afim de
  ``Offset``/``ElementSpacing``/``TransformMatrix`` (convenção do ITK: a linha ``i`` da
  ``TransformMatrix`` é a direção do eixo ``i``; LPS -> RAS), conferida por ida e volta: voxels
  relidos idênticos (sha256 dos bytes == sha256 do ``.raw``), afim relida e afim do SimpleITK.
* Secundárias, sem julgamento: negativas limpas (nenhum nódulo >= 3 mm por nenhum leitor);
  sensibilidade por lesão dos nódulos >= 3 mm marcados por >= 2 leitores (detectado = algum
  voxel previsto dentro da segmentação de algum leitor que o marcou), por diâmetro equivalente
  do volume de consenso (3-6, 6-10, >= 10 mm), textura (classes do ``calcFleischner.py`` do
  LNDb: < 7/3 vidro fosco, [7/3, 11/3) parcialmente sólido, >= 11/3 sólido) e concordância;
  componentes previstos (conectividade 26) sem voxel em nenhuma segmentação de leitor; Dice por
  nódulo contra cada leitor (descritivo); o mesmo desfecho só nas TC de 3 leitores.

Licença CC BY-NC-ND 4.0 (a mais restritiva das declaradas no Zenodo 8348419): nada daqui é
redistribuído; dados em ``/root/medai-cache/datasets/lndb``, predições em
``/root/medai-cache/eval-preds/totalseg-lung_nodules/lndb``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import IO, Any

DATA = Path("/root/medai-cache/datasets/lndb")
OUT = Path("/root/medai-cache/eval-preds/totalseg-lung_nodules/lndb")
META = DATA / "meta"
TRAINSET = META / "trainset"
NIFTI = DATA / "nifti"
MASKS = DATA / "masks"
RECORDS = DATA / "records"
STAGING = DATA / "_staging"

ZENODO_RECORD = 8348419
URL = "https://zenodo.org/api/records/8348419/files/{name}/content"
USER_AGENT = "research-data-client"
# tamanho e md5 publicados no registro Zenodo 8348419 (v4)
ARCHIVES: dict[str, tuple[int, str]] = {
    "data0.rar": (4189217680, "2d244a4c76b1fbab9cf584f5e361d406"),
    "data1.rar": (4163750903, "5b06e281e78bb1dbbe0a8e2faf3f0b3f"),
    "data2.rar": (3934490230, "3c6c17ef25fb12e33a1460644dd7d446"),
    "data3.rar": (4144404834, "8412cfed179b61f967f10e61dba45e70"),
    "data4.rar": (3987794633, "9fa346394ca2c26100bb630c0db01205"),
    "data5.rar": (3836274937, "aa67b68d1cf2e9182cdd94636aabc0b8"),
}
META_FILES: dict[str, tuple[int, str]] = {
    "trainset_csv.zip": (77967, "c7ac298821f6d856aa2d4580911746b4"),
    "masks.rar": (22320774, "858fe9380cc5c665f610a21fd04cf34e"),
    "allNods.csv": (162354, "2b7c1ff0e77502dfacea193004a50e96"),
    "chars_trainNodules.csv": (69837, "05fede4fac34fa74197073ee1f533232"),
    "LNDbAcqParams.csv": (43719, "a8358f22f61438260e9f68edfd7a4f92"),
    "README.pdf": (390599, "018aaa7efab85942cff978c6c9cf2a05"),
    "help.txt": (2344, "03b3913eedfa67bd0f1e787ff3d18fc4"),
    "scripts.zip": (7686, "bcaaa8aedfe318a6d29456e92d065fc6"),
}

POSITIVE_MIN_MM3 = 100.0
# nódulo < 3 mm: só centroide, volume fixo de uma esfera de 3 mm (README do LNDb)
SMALL_NODULE_MM3 = 4.0 / 3.0 * math.pi * 1.5**3
RULE_ML = 0.1
MODEL_ID = "totalseg-lung-nodules"
UPSTREAM_ID = "totalseg-total-3mm"
PRED_LABEL = "lung_nodules"
VOLUME_KEY = "lung_nodules_volume_ml"
TEXTURE_THRESHOLDS = (7.0 / 3.0, 11.0 / 3.0)  # calcNodTexClass do calcFleischner.py do LNDb
EXPECTED_COUNTS = {"positive": 59, "negative": 81, "ambiguous": 37, "single_reader": 59}

FREE_FLOOR = 5 * 1024**3  # nunca deixar o disco abaixo disto
FREE_MARGIN = 2 * 1024**3  # folga para membros em trânsito (até 3 fluxos em paralelo)
NIFTI_RATIO = 0.75  # .nii.gz / .raw (medido ~0,68 na TC 1; folga para cima)
EST_NIFTI_BYTES = 140 * 1024**2  # estimativa para TC ainda não vista

RAR_MARKER = b"Rar!\x1a\x07\x00"
RAR_END = bytes.fromhex("c43d7b00400700")

MET_DTYPES = {
    "MET_CHAR": "i1",
    "MET_UCHAR": "u1",
    "MET_SHORT": "i2",
    "MET_USHORT": "u2",
    "MET_INT": "i4",
    "MET_UINT": "u4",
    "MET_FLOAT": "f4",
    "MET_DOUBLE": "f8",
}


LOG_PREFIX = ""


def _log(*parts: Any) -> None:
    print(time.strftime("%H:%M:%S"), LOG_PREFIX, *parts, flush=True)


def lndb_id(case: int) -> str:
    return f"LNDb-{case:04d}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _free_bytes() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(DATA).free


# --------------------------------------------------------------------------- metadados
def download_meta() -> Path:
    """Baixa os arquivos pequenos do registro (curl -f, retomável) e confere md5 e tamanho."""
    META.mkdir(parents=True, exist_ok=True)
    record_path = RECORDS / "meta.json"
    record = _read_json(record_path) if record_path.is_file() else {}
    for name, (size, md5) in META_FILES.items():
        target = META / name
        if name in record and target.is_file() and target.stat().st_size == size:
            continue
        part = target.with_name(f"{name}.part")
        if target.is_file() and target.stat().st_size == size:
            target.replace(part)  # já baixado (ex.: à mão): só confere md5 e registra
        else:
            cmd = ["curl", "-fsSL", "--retry", "8", "--retry-delay", "30", "--retry-all-errors"]
            cmd += ["-C", "-", "-A", USER_AGENT, "-o", str(part), URL.format(name=name)]
            subprocess.run(cmd, check=True)
        got_md5 = hashlib.md5(part.read_bytes(), usedforsecurity=False).hexdigest()
        if part.stat().st_size != size or got_md5 != md5:
            part.unlink()
            raise SystemExit(f"{name}: tamanho/md5 divergem do Zenodo ({got_md5} != {md5})")
        part.replace(target)
        record[name] = {"bytes": size, "md5": md5, "sha256": _sha256_file(target)}
        _log("meta", name, record[name]["sha256"])
    with zipfile.ZipFile(META / "trainset_csv.zip") as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if info.is_dir() or not name.endswith(".csv") or name != info.filename:
                raise SystemExit(f"membro inesperado em trainset_csv.zip: {info.filename!r}")
        TRAINSET.mkdir(parents=True, exist_ok=True)
        for info in zf.infolist():
            (TRAINSET / info.filename).write_bytes(zf.read(info))
    record["trainset_csv"] = {p.name: _sha256_file(p) for p in sorted(TRAINSET.glob("*.csv"))}
    _write_json(record_path, record)
    return record_path


def _csv(name: str) -> list[dict[str, str]]:
    path = TRAINSET / name
    if not path.is_file():
        raise SystemExit(f"{path} ausente: rode 'download-meta' antes")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- seleção
def _segmented(volume: float) -> bool:
    """Nódulo >= 3 mm (segmentado); < 3 mm tem o volume fixo da esfera de 3 mm."""
    return abs(volume - SMALL_NODULE_MM3) > 1e-3


def _split_ints(value: str) -> list[int]:
    return [int(float(v)) for v in str(value).split(",") if v.strip()]


def texture_class(texture: float) -> str:
    lo, hi = TEXTURE_THRESHOLDS
    if texture < lo:
        return "ground_glass"
    if texture < hi:
        return "part_solid"
    return "solid"


def diameter_bin(diameter_mm: float) -> str:
    """Faixas do plano pelo diâmetro equivalente do volume de consenso.

    Nódulo segmentado (>= 3 mm no maior eixo axial, critério do leitor) pode ter diâmetro
    equivalente < 3 mm; fica na primeira faixa.
    """
    if diameter_mm < 6.0:
        return "3-6"
    if diameter_mm < 10.0:
        return "6-10"
    return ">=10"


def eligible_lesions(
    nodule_rows: Iterable[dict[str, str]], gt_rows: Iterable[dict[str, str]]
) -> list[dict[str, Any]]:
    """Nódulos >= 3 mm marcados por >= 2 leitores (secundária por lesão).

    Cada linha de ``trainNodules_gt.csv`` com ``Nodule = 1`` e ``AgrLevel >= 2`` em que ao
    menos um dos leitores que a marcaram segmentou o achado (volume diferente da esfera fixa
    de 3 mm em ``trainNodules.csv``).
    """
    by_reader = {(int(r["LNDbID"]), int(r["RadID"]), int(r["FindingID"])): r for r in nodule_rows}
    out = []
    for g in gt_rows:
        if int(g["Nodule"]) != 1 or int(g["AgrLevel"]) < 2:
            continue
        case = int(g["LNDbID"])
        rads = _split_ints(g["RadID"])
        fids = _split_ints(g["RadFindingID"])
        if len(rads) != len(fids):
            raise SystemExit(f"{case}: RadID {rads} e RadFindingID {fids} desalinhados")
        readers = []
        for rad, fid in zip(rads, fids, strict=True):
            row = by_reader.get((case, rad, fid))
            if row is None:
                raise SystemExit(f"{case}: leitor {rad} achado {fid} ausente em trainNodules")
            readers.append(
                {
                    "rad": rad,
                    "rad_finding_id": fid,
                    "nodule": int(row["Nodule"]),
                    "volume_mm3": float(row["Volume"]),
                    "segmented": int(row["Nodule"]) == 1 and _segmented(float(row["Volume"])),
                }
            )
        n_seg = sum(r["segmented"] for r in readers)
        if n_seg == 0:
            continue
        volume = float(g["Volume"])
        diameter = (6.0 * volume / math.pi) ** (1.0 / 3.0)
        texture = float(g["Text"])
        out.append(
            {
                "case": case,
                "finding_id": int(g["FindingID"]),
                "agreement": int(g["AgrLevel"]),
                "readers": readers,
                "n_readers_segmented": n_seg,
                "consensus_volume_mm3": volume,
                "eq_diameter_mm": diameter,
                "diameter_bin": diameter_bin(diameter),
                "texture_mean": texture,
                "texture_class": texture_class(texture),
                "x": float(g["x"]),
                "y": float(g["y"]),
                "z": float(g["z"]),
            }
        )
    return out


def classify_population(
    ct_rows: Iterable[dict[str, str]],
    nodule_rows: Iterable[dict[str, str]],
    gt_rows: Iterable[dict[str, str]],
) -> list[dict[str, Any]]:
    """Classe de cada TC pela regra do plano (ver docstring do módulo)."""
    nodule_rows = list(nodule_rows)
    gt_rows = list(gt_rows)
    lesions = eligible_lesions(nodule_rows, gt_rows)
    n_lesions: dict[int, int] = {}
    for les in lesions:
        n_lesions[les["case"]] = n_lesions.get(les["case"], 0) + 1
    max_reader: dict[int, float] = {}
    seg_any: set[int] = set()
    n_nod: dict[int, int] = {}
    for r in nodule_rows:
        case = int(r["LNDbID"])
        if int(r["Nodule"]) != 1:
            continue
        vol = float(r["Volume"])
        n_nod[case] = n_nod.get(case, 0) + 1
        max_reader[case] = max(max_reader.get(case, 0.0), vol)
        if _segmented(vol):
            seg_any.add(case)
    max_consensus: dict[int, float] = {}
    for g in gt_rows:
        if int(g["Nodule"]) == 1 and int(g["AgrLevel"]) >= 2:
            case = int(g["LNDbID"])
            max_consensus[case] = max(max_consensus.get(case, 0.0), float(g["Volume"]))
    out = []
    for row in ct_rows:
        case = int(row["LNDbID"])
        n_readers = int(row["RadN"])
        big_consensus = max_consensus.get(case, 0.0) >= POSITIVE_MIN_MM3
        big_any = max_reader.get(case, 0.0) >= POSITIVE_MIN_MM3
        if n_readers < 2:
            cls = "single_reader"
        elif big_consensus:
            cls = "positive"
        elif not big_any:
            cls = "negative"
        else:
            cls = "ambiguous"
        in_population = cls in ("positive", "negative")
        priority = 1 if in_population else (2 if n_lesions.get(case) and n_readers >= 2 else 0)
        out.append(
            {
                "case": case,
                "lndb_id": lndb_id(case),
                "n_readers": n_readers,
                "class": cls,
                "in_population": in_population,
                "y_true": {"positive": 1, "negative": 0}.get(cls),
                "priority": priority,
                "three_reader": n_readers == 3,
                "clean_negative": cls == "negative" and case not in seg_any,
                "n_nodules_any_reader": n_nod.get(case, 0),
                "max_reader_volume_mm3": round(max_reader.get(case, 0.0), 3),
                "max_consensus_volume_2r_mm3": round(max_consensus.get(case, 0.0), 3),
                "n_eligible_lesions": n_lesions.get(case, 0),
            }
        )
    out.sort(key=lambda r: r["case"])
    return out


def select() -> list[dict[str, Any]]:
    return classify_population(
        _csv("trainCTs.csv"), _csv("trainNodules.csv"), _csv("trainNodules_gt.csv")
    )


def write_selection() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    sel = select()
    path = OUT / "selection.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sel[0]))
        writer.writeheader()
        writer.writerows(sel)
    counts = {k: sum(r["class"] == k for r in sel) for k in EXPECTED_COUNTS}
    lesions = eligible_lesions(_csv("trainNodules.csv"), _csv("trainNodules_gt.csv"))
    summary = {
        "n_cts": len(sel),
        "counts": counts,
        "expected_in_plan": EXPECTED_COUNTS,
        "matches_plan": counts == EXPECTED_COUNTS,
        "eligible_2plus_readers": sum(r["n_readers"] >= 2 for r in sel),
        "clean_negative": sum(r["clean_negative"] for r in sel),
        "three_reader": {
            k: sum(r["three_reader"] and r["class"] == k for r in sel) for k in EXPECTED_COUNTS
        },
        "eligible_lesions": len(lesions),
        "eligible_lesions_by_ct_class": {
            k: sum(1 for les in lesions if _class_of(sel, les["case"]) == k)
            for k in EXPECTED_COUNTS
        },
        "cts_with_eligible_lesions": len({les["case"] for les in lesions}),
        "secondary_only_cts": sum(r["priority"] == 2 for r in sel),
        "inputs_sha256": {
            n: _sha256_file(TRAINSET / n)
            for n in ("trainCTs.csv", "trainNodules.csv", "trainNodules_gt.csv")
        },
    }
    _write_json(OUT / "selection.json", summary)
    print(json.dumps(summary, indent=1))
    return path


def _class_of(sel: list[dict[str, Any]], case: int) -> str:
    return next(r["class"] for r in sel if r["case"] == case)


def _selection() -> list[dict[str, Any]]:
    path = OUT / "selection.csv"
    if not path.is_file():
        write_selection()
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["case"] = int(r["case"])
        r["n_readers"] = int(r["n_readers"])
        r["priority"] = int(r["priority"])
        r["y_true"] = int(r["y_true"]) if r["y_true"] not in ("", "None") else None
        for k in ("in_population", "three_reader", "clean_negative"):
            r[k] = r[k] == "True"
    return rows


def needed_cases() -> dict[int, int]:
    """TC a converter -> prioridade (1 = população primária; 2 = só secundária por lesão)."""
    return {r["case"]: r["priority"] for r in _selection() if r["priority"] > 0}


# --------------------------------------------------------------------------- MetaImage
def parse_mhd(text: str) -> dict[str, str]:
    header = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            header[key.strip()] = value.strip()
    return header


def mhd_affine_ras(header: dict[str, str]) -> Any:
    """Afim voxel (i, j, k) -> mundo RAS (mm) do cabeçalho MetaImage.

    Convenção do ITK/SimpleITK (leitor de referência do LNDb, ``utils.py``): a linha ``i``
    da ``TransformMatrix`` é a direção do eixo ``i`` em LPS; mundo LPS = Offset +
    D · diag(ElementSpacing) · índice, com D = TransformMatrix(3x3)ᵀ. RAS = diag(-1, -1, 1) · LPS.
    """
    import numpy as np

    tm = np.array([float(v) for v in header.get("TransformMatrix", "1 0 0 0 1 0 0 0 1").split()])
    spacing = np.array([float(v) for v in header["ElementSpacing"].split()])
    offset = np.array(
        [float(v) for v in (header.get("Offset") or header.get("Position", "0 0 0")).split()]
    )
    if tm.size != 9 or spacing.size != 3 or offset.size != 3:
        raise ValueError("cabeçalho MetaImage 3D incompleto")
    direction = tm.reshape(3, 3).T
    lps = np.eye(4)
    lps[:3, :3] = direction * spacing[None, :]
    lps[:3, 3] = offset
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps


def _byte_order(header: dict[str, str]) -> str:
    msb = header.get("BinaryDataByteOrderMSB", header.get("ElementByteOrderMSB", "False"))
    return ">" if msb.lower() == "true" else "<"


def read_mhd(mhd_path: Path) -> tuple[Any, dict[str, str]]:
    """Lê ``.mhd/.raw`` sem compressão; devolve o volume em ordem (x, y, z) e o cabeçalho."""
    import numpy as np

    header = parse_mhd(mhd_path.read_text(encoding="latin-1"))
    if header.get("NDims") != "3":
        raise ValueError(f"{mhd_path.name}: NDims {header.get('NDims')}")
    if header.get("CompressedData", "False").lower() == "true":
        raise ValueError(f"{mhd_path.name}: CompressedData não suportado")
    if header.get("ElementNumberOfChannels", "1") != "1":
        raise ValueError(f"{mhd_path.name}: mais de um canal")
    if header.get("HeaderSize", "0") not in ("0", ""):
        raise ValueError(f"{mhd_path.name}: HeaderSize não suportado")
    data_file = header.get("ElementDataFile", "")
    if not data_file or Path(data_file).name != data_file or data_file in ("LOCAL", "LIST"):
        raise ValueError(f"{mhd_path.name}: ElementDataFile {data_file!r}")
    dtype = np.dtype(MET_DTYPES[header["ElementType"]]).newbyteorder(_byte_order(header))
    dims = [int(v) for v in header["DimSize"].split()]
    raw = mhd_path.parent / data_file
    expected = int(np.prod(dims)) * dtype.itemsize
    if raw.stat().st_size != expected:
        raise ValueError(f"{raw.name}: {raw.stat().st_size} bytes; cabeçalho exige {expected}")
    arr = np.fromfile(raw, dtype=dtype).reshape(dims[::-1]).transpose(2, 1, 0)
    return arr.astype(dtype.newbyteorder("="), copy=False), header


def mhd_to_nifti(mhd_path: Path, out_path: Path) -> dict[str, Any]:
    """Converte sem perdas e confere a ida e volta; devolve o registro da conversão.

    Conferências (qualquer falha levanta ``ValueError`` e nada fica em ``out_path``):
    voxels relidos do NIfTI idênticos e com o mesmo tipo; sha256 dos voxels relidos, na ordem
    e no endianness do ``.raw``, igual ao sha256 do ``.raw``; afim relida igual à do cabeçalho
    até 1e-3 mm (sform) e 1e-2 mm (qform); espaçamento do NIfTI igual ao ``ElementSpacing``;
    afim do cabeçalho igual à do SimpleITK (quando instalado) até 1e-6 mm.
    """
    import nibabel as nib
    import numpy as np

    arr, header = read_mhd(mhd_path)
    raw = mhd_path.parent / header["ElementDataFile"]
    raw_sha = _sha256_file(raw)
    affine = mhd_affine_ras(header)
    img = nib.Nifti1Image(arr, affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    img.header.set_data_dtype(arr.dtype)
    img.header.set_xyzt_units("mm")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name[: -len('.nii.gz')]}.tmp.nii.gz")
    nib.save(img, str(tmp))
    dtype, shape = arr.dtype, arr.shape
    vmin, vmax = float(arr.min()), float(arr.max())
    del img, arr  # memória: a igualdade é provada pelo sha256 contra o .raw
    try:
        back = nib.load(str(tmp))
        data = np.asarray(back.dataobj)
        if data.dtype != dtype or data.shape != shape:
            raise ValueError(f"NIfTI relido com tipo/forma {data.dtype} {data.shape}")
        file_dtype = data.dtype.newbyteorder(_byte_order(header))
        h = hashlib.sha256()
        for k in range(data.shape[2]):  # ordem do .raw: z, y, x (x mais rápido)
            h.update(np.ascontiguousarray(data[:, :, k].T).astype(file_dtype, copy=False))
        if h.hexdigest() != raw_sha:
            raise ValueError("voxels relidos do NIfTI diferem do .raw (sha256)")
        del data
        sform_err = float(np.abs(back.affine - affine).max())
        qform_err = float(np.abs(back.get_qform() - affine).max())
        spacing = [float(v) for v in header["ElementSpacing"].split()]
        zoom_err = float(np.abs(np.array(back.header.get_zooms()[:3]) - spacing).max())
        # a sform (código 1) é a afim que o nibabel e o ingestor do produto usam; a qform é um
        # quatérnio em float32 e, em matriz oblíqua quase ortonormal, erra ~1e-4 a 1e-3 mm
        if sform_err > 1e-3 or qform_err > 1e-2 or zoom_err > 1e-4:
            raise ValueError(f"afim relida difere: sform {sform_err} qform {qform_err}")
        sitk_err = _sitk_affine_error(mhd_path, affine)
        if sitk_err is not None and sitk_err > 1e-6:
            raise ValueError(f"afim difere da leitura do SimpleITK em {sitk_err} mm")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out_path)
    return {
        "source_mhd": mhd_path.name,
        "header": header,
        "dtype": str(dtype),
        "shape_xyz": list(shape),
        "min": vmin,
        "max": vmax,
        "affine_ras": affine.tolist(),
        "raw_sha256": raw_sha,
        "nifti": str(out_path),
        "nifti_sha256": _sha256_file(out_path),
        "roundtrip": {
            "voxels_equal": True,
            "voxel_bytes_sha256_equals_raw": True,
            "sform_max_abs_err_mm": sform_err,
            "qform_max_abs_err_mm": qform_err,
            "zoom_max_abs_err_mm": zoom_err,
            "sitk_affine_max_abs_err_mm": sitk_err,
        },
    }


def _sitk_affine_error(mhd_path: Path, affine: Any) -> float | None:
    """Afim do SimpleITK (só cabeçalho, sem pixels) contra a nossa; None se não instalado."""
    try:
        import SimpleITK as sitk  # noqa: N813 - nome do pacote
    except ImportError:
        return None
    import numpy as np

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(mhd_path))
    reader.ReadImageInformation()
    direction = np.array(reader.GetDirection()).reshape(3, 3)
    lps = np.eye(4)
    lps[:3, :3] = direction * np.array(reader.GetSpacing())[None, :]
    lps[:3, 3] = reader.GetOrigin()
    ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps
    return float(np.abs(ras - affine).max())


# --------------------------------------------------------------------------- RAR em fluxo
class StreamReader:
    """Leitura sequencial com retomada por posição (``open_at(offset)``) e hashes do todo."""

    def __init__(
        self, open_at: Callable[[int], IO[bytes]], size: int | None, max_reopen: int = 60
    ) -> None:
        self._open_at = open_at
        self.size = size
        self.pos = 0
        self.sha256 = hashlib.sha256()
        self.md5 = hashlib.md5(usedforsecurity=False)
        self.reopens = 0
        self._max_reopen = max_reopen
        self._fh: IO[bytes] | None = None

    def _reopen(self, why: str) -> None:
        if self._fh is not None:
            with contextlib.suppress(Exception):
                self._fh.close()
        self._fh = None
        if self.reopens >= self._max_reopen:
            raise ConnectionError(f"reconexões esgotadas no byte {self.pos}: {why}")
        self.reopens += 1
        if self.pos:
            _log(f"reconectando no byte {self.pos} ({why})")
        self._fh = self._open_at(self.pos)

    def _chunk(self, n: int) -> bytes:
        while True:
            if self._fh is None:
                self._reopen("início")
            assert self._fh is not None
            try:
                chunk = self._fh.read(n)
            except Exception as exc:  # noqa: BLE001 - OSError, IncompleteRead e afins: retomar
                self._reopen(f"{type(exc).__name__}: {exc}")
                continue
            if chunk:
                return chunk
            if self.size is not None and self.pos < self.size:
                self._reopen("fim prematuro do fluxo")
                continue
            return b""

    def read_into(self, n: int, sinks: Iterable[Callable[[bytes], Any]] = ()) -> bytes | None:
        """Lê ``n`` bytes; com ``sinks``, entrega aos sinks e não acumula (devolve None)."""
        sinks = list(sinks)
        parts: list[bytes] = []
        while n:
            chunk = self._chunk(min(n, 1 << 22))
            if not chunk:
                raise EOFError(f"fluxo terminou no byte {self.pos}, faltando {n}")
            self.sha256.update(chunk)
            self.md5.update(chunk)
            self.pos += len(chunk)
            n -= len(chunk)
            if sinks:
                for sink in sinks:
                    sink(chunk)
            else:
                parts.append(chunk)
        return None if sinks else b"".join(parts)

    def read(self, n: int) -> bytes:
        data = self.read_into(n)
        assert data is not None
        return data

    def at_eof(self) -> bool:
        if self.size is not None:
            return self.pos >= self.size
        return False

    def drain(self) -> int:
        n = 0
        while True:
            chunk = self._chunk(1 << 22)
            if not chunk:
                return n
            self.sha256.update(chunk)
            self.md5.update(chunk)
            self.pos += len(chunk)
            n += len(chunk)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def walk_rar(
    reader: StreamReader,
    choose: Callable[[dict[str, Any]], IO[bytes] | None],
    done: Callable[[dict[str, Any], IO[bytes]], None],
) -> dict[str, Any]:
    """Percorre um RAR 1.5-4.x em fluxo (sem sólido, sem volumes, sem cifra).

    Para cada arquivo, ``choose(membro)`` devolve um destino (ou None); o destino recebe
    marcador + cabeçalho principal + bloco do membro (um RAR mínimo, que o ``unrar`` extrai e
    confere pelo CRC32), e ``done(membro, destino)`` é chamado ao fim do bloco. Devolve o
    índice dos membros com posição, tamanhos e sha256 do bloco (cabeçalho + dados).
    """
    if reader.read(7) != RAR_MARKER:
        raise ValueError("não é RAR 1.5-4.x")
    main: bytes | None = None
    members: list[dict[str, Any]] = []
    while True:
        if reader.at_eof():
            break
        pos = reader.pos
        base = reader.read(7)
        _crc, typ, flags, hsize = struct.unpack("<HBHH", base)
        if hsize < 7:
            raise ValueError(f"cabeçalho RAR inválido no byte {pos}")
        header = base + reader.read(hsize - 7)
        if typ == 0x73:
            if flags & (0x0001 | 0x0008 | 0x0080):
                raise ValueError(f"RAR em volumes, sólido ou com cabeçalho cifrado (0x{flags:x})")
            main = header
            continue
        if typ == 0x7B:
            reader.drain()
            break
        if typ != 0x74:
            add = struct.unpack_from("<I", header, 7)[0] if flags & 0x8000 else 0
            if add:
                reader.read_into(add, [lambda _c: None])
            continue
        if main is None:
            raise ValueError("membro antes do cabeçalho principal")
        pack, unp, _os, fcrc, _ft, _uv, method, nsize, _attr = struct.unpack_from(
            "<IIBIIBBHI", header, 7
        )
        off = 32
        if flags & 0x100:
            hp, hu = struct.unpack_from("<II", header, 32)
            pack |= hp << 32
            unp |= hu << 32
            off = 40
        raw_name = header[off : off + nsize]
        if flags & 0x200:
            raw_name = raw_name.split(b"\0", 1)[0]
        name = raw_name.decode("latin-1").replace("\\", "/")
        if flags & 0x07:
            raise ValueError(f"{name}: membro dividido em volumes ou cifrado (0x{flags:x})")
        if flags & 0x10:
            raise ValueError(f"{name}: membro sólido")
        member = {
            "name": name,
            "pos": pos,
            "hsize": hsize,
            "pack": pack,
            "unp": unp,
            "crc32": f"{fcrc:08x}",
            "method": method,
            "is_dir": (flags & 0xE0) == 0xE0,
        }
        block_hash = hashlib.sha256(header)
        sink = None if member["is_dir"] else choose(member)
        sinks: list[Callable[[bytes], Any]] = [block_hash.update]
        if sink is not None:
            sink.write(RAR_MARKER + main + header)
            sinks.append(sink.write)
        if pack:
            reader.read_into(pack, sinks)
        member["block_sha256"] = block_hash.hexdigest()
        if sink is not None:
            sink.write(RAR_END)
            done(member, sink)
        members.append(member)
    return {"main_header_hex": main.hex() if main else None, "members": members}


def _http_open(url: str) -> Callable[[int], IO[bytes]]:
    def open_at(offset: int) -> IO[bytes]:
        for attempt in range(1, 21):
            headers = {"User-Agent": USER_AGENT}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            try:
                resp = urllib.request.urlopen(  # noqa: S310 - URL fixa do Zenodo
                    urllib.request.Request(url, headers=headers), timeout=180
                )
                if offset and resp.status != 206:
                    resp.close()
                    raise ConnectionError(f"servidor ignorou Range (HTTP {resp.status})")
                return resp  # type: ignore[no-any-return]
            except urllib.error.HTTPError as exc:
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = int(retry_after) if retry_after and retry_after.isdigit() else 0
                wait = max(wait, min(900, 30 * attempt))
                _log(f"HTTP {exc.code} em {url} (byte {offset}); nova tentativa em {wait} s")
            except (urllib.error.URLError, OSError, ConnectionError) as exc:
                wait = min(600, 15 * attempt)
                _log(f"{type(exc).__name__}: {exc}; nova tentativa em {wait} s")
            time.sleep(wait)
        raise ConnectionError(f"{url}: sem resposta após 20 tentativas")

    return open_at


# --------------------------------------------------------------------------- download/conversão
_CASE_MEMBER = re.compile(r"^(LNDb-(\d{4}))\.(mhd|raw)$")


def _ct_record_path(case: int) -> Path:
    return RECORDS / "ct" / f"{lndb_id(case)}.json"


def ct_converted(case: int) -> bool:
    path = _ct_record_path(case)
    if not path.is_file() or not (NIFTI / f"{lndb_id(case)}.nii.gz").is_file():
        return False
    return "error" not in _read_json(path)


def _deferred() -> dict[str, Any]:
    """TC adiadas por falta de disco (um arquivo por TC: fluxos paralelos não colidem)."""
    folder = RECORDS / "deferred"
    return {p.stem: _read_json(p) for p in sorted(folder.glob("LNDb-*.json"))}


def _set_deferred(case: int, info: dict[str, Any] | None) -> None:
    path = RECORDS / "deferred" / f"{lndb_id(case)}.json"
    if info is None:
        path.unlink(missing_ok=True)
    else:
        _write_json(path, info)


@contextlib.contextmanager
def _convert_lock() -> Any:
    """Uma conversão por vez entre processos (memória: a máquina roda outras inferências)."""
    import fcntl

    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / ".convert.lock").open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _unrar(archive: Path, dest: Path, members: list[str] | None = None) -> list[Path]:
    """Extrai sem caminhos (``unrar e``) num diretório novo e vazio; confere o que saiu."""
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f"{dest} não está vazio")
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["unrar", "e", "-inul", "-o-", "-y", str(archive), *(members or []), f"{dest}/"]
    subprocess.run(cmd, check=True)
    got = sorted(dest.iterdir())
    for p in got:
        if not p.is_file() or p.is_symlink():
            raise RuntimeError(f"entrada inesperada extraída: {p}")
    return got


def _convert_staged_ct(
    case: int, staged: Path, archive: str, members: list[dict[str, Any]]
) -> None:
    lid = lndb_id(case)
    mhd = staged / f"{lid}.mhd"
    t0 = time.monotonic()
    try:
        header = parse_mhd(mhd.read_text(encoding="latin-1"))
        if header.get("ElementDataFile") != f"{lid}.raw":
            raise ValueError(f"ElementDataFile {header.get('ElementDataFile')!r}")
        with _convert_lock():
            rec = mhd_to_nifti(mhd, NIFTI / f"{lid}.nii.gz")
    except Exception as exc:  # noqa: BLE001 - registrado; a TC fica sem NIfTI
        rec = {"error": f"{type(exc).__name__}: {exc}"}
    rec.update(
        {
            "case": case,
            "lndb_id": lid,
            "archive": archive,
            "members": members,
            "seconds": round(time.monotonic() - t0, 1),
            "converted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    )
    _write_json(_ct_record_path(case), rec)
    shutil.rmtree(staged, ignore_errors=True)
    _log(lid, "ERRO " + rec["error"] if "error" in rec else f"ok {rec['seconds']} s")


class _ArchiveJob:
    """Estado de um passe em fluxo por um ``dataN.rar``."""

    def __init__(self, archive: str, wanted: dict[int, int]) -> None:
        self.archive = archive
        self.wanted = wanted  # caso -> prioridade
        self.pending: Future[None] | None = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.members: dict[int, list[dict[str, Any]]] = {}
        self.minis: dict[str, Path] = {}
        self.deferred: set[int] = set()

    def _reserve(self, case: int) -> int:
        """Espaço reservado para as TC de prioridade 1 ainda não convertidas (fora ``case``)."""
        n = sum(
            1
            for c, p in self.wanted.items()
            if p == 1 and c != case and c not in self.deferred and not ct_converted(c)
        )
        return n * EST_NIFTI_BYTES

    def _wait(self) -> None:
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def choose(self, member: dict[str, Any]) -> IO[bytes] | None:
        m = _CASE_MEMBER.match(Path(member["name"]).name)
        if not m:
            return None
        case = int(m.group(2))
        if case not in self.wanted or case in self.deferred or ct_converted(case):
            return None
        if m.group(3) == "raw":
            self._wait()
            need = member["pack"] + member["unp"] + int(member["unp"] * NIFTI_RATIO)
            reserve = self._reserve(case) if self.wanted[case] == 2 else 0
            free = _free_bytes()
            if free - need - reserve < FREE_FLOOR + FREE_MARGIN:
                self.deferred.add(case)
                _set_deferred(
                    case,
                    {
                        "archive": self.archive,
                        "priority": self.wanted[case],
                        "reason": f"disco: livre {free / 1e9:.1f} GB, precisa {need / 1e9:.2f} "
                        f"GB + reserva {reserve / 1e9:.1f} GB + piso {FREE_FLOOR / 1e9:.1f} GB",
                    },
                )
                _log(lndb_id(case), "ADIADA por disco", f"livre {free / 1e9:.1f} GB")
                shutil.rmtree(STAGING / lndb_id(case), ignore_errors=True)
                return None
        STAGING.mkdir(parents=True, exist_ok=True)
        mini = STAGING / f"{Path(member['name']).name}.rar"
        self.minis[member["name"]] = mini
        return mini.open("wb")

    def done(self, member: dict[str, Any], sink: IO[bytes]) -> None:
        sink.close()
        name = Path(member["name"]).name
        m = _CASE_MEMBER.match(name)
        assert m
        case = int(m.group(2))
        self.members.setdefault(case, []).append(member)
        mini = self.minis.pop(member["name"])
        self._wait()
        self.pending = self.pool.submit(self._extract, case, mini, name)

    def _extract(self, case: int, mini: Path, name: str) -> None:
        lid = lndb_id(case)
        staged = STAGING / lid
        tmp = STAGING / f".x-{name}"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            got = _unrar(mini, tmp)
            if [p.name for p in got] != [name]:
                raise RuntimeError(f"{mini.name}: extraiu {[p.name for p in got]}")
            staged.mkdir(parents=True, exist_ok=True)
            got[0].replace(staged / name)
        except Exception as exc:  # noqa: BLE001 - registrado como erro da TC
            err = f"extração de {name}: {type(exc).__name__}: {exc}"
            rec = {"case": case, "lndb_id": lid, "archive": self.archive, "error": err}
            _write_json(_ct_record_path(case), rec)
            _log(lid, "ERRO na extração", exc)
            return
        finally:
            mini.unlink(missing_ok=True)
            shutil.rmtree(tmp, ignore_errors=True)
        if (staged / f"{lid}.mhd").is_file() and (staged / f"{lid}.raw").is_file():
            _convert_staged_ct(case, staged, self.archive, self.members.get(case, []))

    def finish(self) -> None:
        self._wait()
        self.pool.shutdown(wait=True)


def _archive_record_path(archive: str) -> Path:
    return RECORDS / "archives" / f"{archive}.json"


def _cases_in_archive(archive: str) -> set[int] | None:
    path = _archive_record_path(archive)
    if not path.is_file():
        return None
    rec = _read_json(path)
    out = set()
    for m in rec["members"]:
        mm = _CASE_MEMBER.match(Path(m["name"]).name)
        if mm:
            out.add(int(mm.group(2)))
    return out


def stream_archive(archive: str, wanted: dict[int, int]) -> dict[str, Any]:
    size, md5 = ARCHIVES[archive]
    known = _cases_in_archive(archive)
    todo = {c for c in wanted if not ct_converted(c)}
    if known is not None and not (todo & known):
        _log(archive, "já conferido e sem TC pendente; pulando")
        return _read_json(_archive_record_path(archive))
    _log(archive, f"fluxo de {size / 1e9:.2f} GB; TC pendentes no total: {len(todo)}")
    reader = StreamReader(_http_open(URL.format(name=archive)), size)
    job = _ArchiveJob(archive, wanted)
    t0 = time.monotonic()
    try:
        index = walk_rar(reader, job.choose, job.done)
    finally:
        job.finish()
        reader.close()
    rec = {
        "archive": archive,
        "zenodo_record": ZENODO_RECORD,
        "url": URL.format(name=archive),
        "bytes_expected": size,
        "bytes_read": reader.pos,
        "md5_expected": md5,
        "md5": reader.md5.hexdigest(),
        "sha256": reader.sha256.hexdigest(),
        "md5_ok": reader.md5.hexdigest() == md5 and reader.pos == size,
        "reconnects": reader.reopens - 1,
        "seconds": round(time.monotonic() - t0, 1),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **index,
    }
    _write_json(_archive_record_path(archive), rec)
    # pares incompletos (ex.: .raw sem .mhd por adiamento) não ficam no staging
    for case in job.members:
        staged = STAGING / lndb_id(case)
        if staged.exists() and not ct_converted(case):
            shutil.rmtree(staged, ignore_errors=True)
            if case not in job.deferred:
                err = "par .mhd/.raw incompleto no arquivo"
                rec_err = {"case": case, "lndb_id": lndb_id(case), "archive": archive, "error": err}
                _write_json(_ct_record_path(case), rec_err)
    if not rec["md5_ok"]:
        raise SystemExit(f"{archive}: md5/tamanho divergem do Zenodo: {rec['md5']} ({reader.pos})")
    _log(archive, "sha256", rec["sha256"], "md5 ok", f"{rec['seconds']} s")
    return rec


def _clean_staging() -> None:
    """Remove restos de um passe interrompido (sem registro, nada ali é confiável).

    Só roda no processo principal, antes de abrir fluxos: pares parciais, RAR mínimos e
    NIfTI temporários. A TC volta a ser extraída e conferida no próximo passe do arquivo.
    """
    if STAGING.is_dir():
        for entry in sorted(STAGING.iterdir()):
            _log("staging: removendo resto de passe interrompido", entry.name)
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    for folder in (NIFTI, MASKS):
        for tmp in folder.glob(".*.tmp.nii.gz"):
            _log("removendo NIfTI temporário", tmp.name)
            tmp.unlink()


def download(archives: list[str], jobs: int = 1, prep: bool = True) -> int:
    """Metadados, seleção, fluxo dos arquivos (até ``jobs`` em paralelo) e máscaras.

    Com ``jobs > 1`` cada arquivo roda num subprocesso (``download --no-prep --archive``); as
    conversões são serializadas entre processos por uma trava (memória). As máscaras são
    convertidas no processo principal enquanto os fluxos correm.
    """
    if prep:
        download_meta()
        write_selection()
        _clean_staging()
    wanted = needed_cases()
    if jobs <= 1 or len(archives) == 1:
        if prep:
            convert_masks()
        for archive in archives:
            stream_archive(archive, wanted)
        _log("download concluído:", json.dumps(status(), default=str))
        return 0
    queue = list(archives)
    procs: list[tuple[str, subprocess.Popen[bytes]]] = []
    failed: list[str] = []
    masks_done = not prep
    while queue or procs:
        while queue and len(procs) < jobs:
            archive = queue.pop(0)
            cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "download"]
            cmd += ["--no-prep", "--archive", archive]
            procs.append((archive, subprocess.Popen(cmd)))
            time.sleep(15)  # escalonado: evita rajada de pedidos (HTTP 429)
        if not masks_done:
            convert_masks()
            masks_done = True
        for item in list(procs):
            if item[1].poll() is not None:
                procs.remove(item)
                if item[1].returncode:
                    failed.append(item[0])
                    _log(item[0], f"FALHOU (código {item[1].returncode})")
        time.sleep(5)
    _log("download concluído:", json.dumps(status(), default=str))
    if failed:
        _log("arquivos com falha (rode de novo; o que já foi convertido é pulado):", failed)
        return 1
    return 0


def convert_masks() -> Path:
    """Máscaras dos leitores das TC necessárias -> NIfTI uint8 (valor = id do achado)."""
    rec_path = RECORDS / "masks.json"
    recs: dict[str, Any] = _read_json(rec_path) if rec_path.is_file() else {}
    archive = META / "masks.rar"
    for row in _selection():
        if row["priority"] == 0:  # só as TC que entram em alguma análise
            continue
        lid = row["lndb_id"]
        todo = [
            r
            for r in range(1, row["n_readers"] + 1)
            if f"{lid}_rad{r}" not in recs or not (MASKS / f"{lid}_rad{r}.nii.gz").is_file()
        ]
        if not todo:
            continue
        need = sum(int(1.2 * 2**30) for _ in todo)  # .raw de até ~330 MB por leitor + folga
        if _free_bytes() - need < FREE_FLOOR + FREE_MARGIN:
            raise SystemExit("disco insuficiente para extrair máscaras com o piso de 5 GB")
        staged = STAGING / f"masks-{lid}"
        shutil.rmtree(staged, ignore_errors=True)
        names = [f"masks/{lid}_rad{r}.{ext}" for r in todo for ext in ("mhd", "raw")]
        got = _unrar(archive, staged, names)
        expected = sorted(Path(n).name for n in names)
        if sorted(p.name for p in got) != expected:
            raise SystemExit(f"{lid}: máscaras extraídas {[p.name for p in got]}")
        for r in todo:
            key = f"{lid}_rad{r}"
            try:
                with _convert_lock():
                    rec = mhd_to_nifti(staged / f"{key}.mhd", MASKS / f"{key}.nii.gz")
                rec["finding_ids"] = _mask_ids(MASKS / f"{key}.nii.gz")
            except Exception as exc:  # noqa: BLE001 - registrado
                rec = {"error": f"{type(exc).__name__}: {exc}"}
            recs[key] = rec
        shutil.rmtree(staged, ignore_errors=True)
        _write_json(rec_path, recs)
        _log("máscaras", lid, todo)
    return rec_path


def _mask_ids(path: Path) -> dict[str, int]:
    import nibabel as nib
    import numpy as np

    data = np.asarray(nib.load(str(path)).dataobj)
    ids, counts = np.unique(data, return_counts=True)
    return {str(int(i)): int(c) for i, c in zip(ids, counts, strict=True) if i != 0}


def convert_staged() -> None:
    """Converte pares ``.mhd/.raw`` completos deixados no staging (recuperação)."""
    if not STAGING.is_dir():
        return
    for staged in sorted(STAGING.glob("LNDb-*")):
        lid = staged.name
        case = int(lid.split("-")[1])
        if (staged / f"{lid}.mhd").is_file() and (staged / f"{lid}.raw").is_file():
            _convert_staged_ct(case, staged, "staging", [])


def fetch_deferred(cases: list[int] | None = None) -> None:
    """Busca TC adiadas por Range, com o índice e o sha256 de bloco do passe completo."""
    wanted = needed_cases()
    deferred = _deferred()
    todo = cases or sorted(int(k.split("-")[1]) for k, v in deferred.items() if "archive" in v)
    for case in sorted(todo, key=lambda c: (wanted.get(c, 9), c)):
        if ct_converted(case):
            _set_deferred(case, None)
            continue
        lid = lndb_id(case)
        found = None
        for archive in ARCHIVES:
            path = _archive_record_path(archive)
            if path.is_file():
                rec = _read_json(path)
                mem = [m for m in rec["members"] if Path(m["name"]).name.startswith(f"{lid}.")]
                if mem:
                    found = (archive, rec, mem)
                    break
        if found is None:
            _log(lid, "sem índice: rode 'download' para o arquivo que a contém")
            continue
        archive, rec, mem = found
        need = sum(m["pack"] + m["unp"] for m in mem) + int(
            sum(m["unp"] for m in mem) * NIFTI_RATIO
        )
        free = _free_bytes()
        if free - need < FREE_FLOOR + FREE_MARGIN:
            _log(lid, f"ainda sem disco (livre {free / 1e9:.1f} GB); parando")
            return
        main = bytes.fromhex(rec["main_header_hex"])
        staged = STAGING / lid
        shutil.rmtree(staged, ignore_errors=True)
        staged.mkdir(parents=True)
        for m in mem:
            n = m["hsize"] + m["pack"]
            reader = StreamReader(
                _http_range(URL.format(name=archive), m["pos"], n), n, max_reopen=20
            )
            mini = STAGING / f"{Path(m['name']).name}.rar"
            h = hashlib.sha256()
            with mini.open("wb") as fh:
                fh.write(RAR_MARKER + main)
                reader.read_into(n, [h.update, fh.write])
                fh.write(RAR_END)
            reader.close()
            if h.hexdigest() != m["block_sha256"]:
                mini.unlink()
                raise SystemExit(f"{m['name']}: sha256 do bloco difere do passe completo")
            tmp = STAGING / f".x-{Path(m['name']).name}"
            shutil.rmtree(tmp, ignore_errors=True)
            got = _unrar(mini, tmp)
            got[0].replace(staged / Path(m["name"]).name)
            mini.unlink()
            shutil.rmtree(tmp, ignore_errors=True)
        _convert_staged_ct(case, staged, archive, mem)
        if ct_converted(case):
            _set_deferred(case, None)


def _http_range(url: str, start: int, length: int) -> Callable[[int], IO[bytes]]:
    """``open_at`` para um trecho [start, start+length) do arquivo remoto."""
    base = _http_open(url)

    def open_at(offset: int) -> IO[bytes]:
        resp = base(start + offset)
        return _Limited(resp, length - offset)

    return open_at


class _Limited(io.RawIOBase):
    def __init__(self, fh: IO[bytes], n: int) -> None:
        self._fh, self._n = fh, n

    def read(self, size: int = -1) -> bytes:
        if self._n <= 0:
            return b""
        size = self._n if size < 0 else min(size, self._n)
        data = self._fh.read(size)
        self._n -= len(data)
        return data

    def close(self) -> None:
        self._fh.close()
        super().close()


def status() -> dict[str, Any]:
    wanted = needed_cases()
    conv = [c for c in wanted if ct_converted(c)]
    errors = {
        lndb_id(c): _read_json(_ct_record_path(c)).get("error")
        for c in wanted
        if _ct_record_path(c).is_file() and "error" in _read_json(_ct_record_path(c))
    }
    archives = {
        a: {k: _read_json(_archive_record_path(a)).get(k) for k in ("sha256", "md5_ok")}
        for a in ARCHIVES
        if _archive_record_path(a).is_file()
    }
    masks = _read_json(RECORDS / "masks.json") if (RECORDS / "masks.json").is_file() else {}
    return {
        "needed": {f"priority{k}": sum(p == k for p in wanted.values()) for k in (1, 2)},
        "converted": {f"priority{k}": sum(wanted[c] == k for c in conv) for k in (1, 2)},
        "errors": errors,
        "deferred": _deferred(),
        "archives": archives,
        "masks_converted": sum("error" not in v for v in masks.values()),
        "mask_errors": {k: v["error"] for k, v in masks.items() if "error" in v},
        "free_gb": round(_free_bytes() / 1e9, 1),
    }


# --------------------------------------------------------------------------- referência
def _load_mask_zyx(path: Path) -> Any:
    import nibabel as nib
    import numpy as np

    return np.ascontiguousarray(np.asarray(nib.load(str(path)).dataobj).transpose(2, 1, 0))


def reference() -> Path:
    """Tabela de lesões elegíveis e conferência das máscaras de leitor (sem modelo).

    Para cada lesão e leitor que a segmentou: voxels com o id do achado na máscara do leitor e
    volume correspondente contra o ``Volume`` do CSV; geometria da máscara contra a da TC.
    """
    import numpy as np

    sel = {r["case"]: r for r in _selection()}
    masks = _read_json(RECORDS / "masks.json")
    lesions = eligible_lesions(_csv("trainNodules.csv"), _csv("trainNodules_gt.csv"))
    rows = []
    geometry = {}
    for case in sorted(c for c, r in sel.items() if r["priority"] > 0):
        lid = lndb_id(case)
        ct_rec = _read_json(_ct_record_path(case)) if ct_converted(case) else None
        for r in range(1, sel[case]["n_readers"] + 1):
            m = masks.get(f"{lid}_rad{r}", {})
            if ct_rec is not None and "header" in m:
                same = all(
                    m["header"].get(k) == ct_rec["header"].get(k)
                    for k in ("DimSize", "ElementSpacing", "Offset", "TransformMatrix")
                )
                geometry[f"{lid}_rad{r}"] = same
    for les in lesions:
        lid = lndb_id(les["case"])
        for rd in les["readers"]:
            m = masks.get(f"{lid}_rad{rd['rad']}", {})
            nvox = (m.get("finding_ids") or {}).get(str(rd["rad_finding_id"]), 0)
            vox_mm3 = (
                abs(float(np.linalg.det(np.array(m["affine_ras"])[:3, :3])))
                if "affine_ras" in m
                else float("nan")
            )
            rows.append(
                {
                    "case": les["case"],
                    "finding_id": les["finding_id"],
                    "ct_class": sel[les["case"]]["class"],
                    "agreement": les["agreement"],
                    "rad": rd["rad"],
                    "rad_finding_id": rd["rad_finding_id"],
                    "segmented_in_csv": rd["segmented"],
                    "csv_volume_mm3": rd["volume_mm3"],
                    "mask_voxels": nvox,
                    "mask_volume_mm3": nvox * vox_mm3,
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "reference_lesions.csv"
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    seg = [r for r in rows if r["segmented_in_csv"]]
    rel = [
        abs(r["mask_volume_mm3"] - r["csv_volume_mm3"]) / r["csv_volume_mm3"]
        for r in seg
        if r["mask_voxels"]
    ]
    summary = {
        "eligible_lesions": len(lesions),
        "reader_marks": len(rows),
        "segmented_marks": len(seg),
        "segmented_marks_without_mask_voxels": sum(1 for r in seg if not r["mask_voxels"]),
        "small_marks_with_mask_voxels": sum(
            1 for r in rows if not r["segmented_in_csv"] and r["mask_voxels"]
        ),
        "mask_vs_csv_volume_rel_err_median": float(np.median(rel)) if rel else None,
        "mask_vs_csv_volume_rel_err_max": float(np.max(rel)) if rel else None,
        "mask_geometry_checked": len(geometry),
        "mask_geometry_mismatch": sorted(k for k, v in geometry.items() if not v),
    }
    _write_json(OUT / "reference.json", summary)
    print(json.dumps(summary, indent=1))
    return target


# --------------------------------------------------------------------------- predição
def acq_meta(case: int) -> dict[str, Any]:
    """Fatos de aquisição publicados no ``LNDbAcqParams.csv`` (campos vazios ficam fora)."""
    path = META / "LNDbAcqParams.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        row = next((r for r in csv.DictReader(fh) if int(r["LNDbID"]) == case), None)
    if row is None:
        return {}
    out: dict[str, Any] = {}
    for key, col, cast in (
        ("slice_thickness_mm", "SliceThickness", float),
        ("kvp", "KVP", float),
        ("convolution_kernel", "ConvolutionKernel", str),
        ("manufacturer", "Manufacturer", str),
        ("manufacturer_model", "ManufacturerModelName", str),
    ):
        value = (row.get(col) or "").strip()
        if value:
            out[key] = cast(value)
    return out


def predict_one(case: int, weights_dir: Path) -> dict[str, Any]:
    """Roda o adaptador real (registro + portão do ``totalseg-total-3mm``) sobre uma TC."""
    import numpy as np

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.registry import Registry
    from radiologyai.analysis.types import Modality
    from radiologyai.catalog.schema import ExamType
    from radiologyai.config.settings import Settings

    lid = lndb_id(case)
    registry = Registry(weights_dir=weights_dir, settings=Settings(weights_dir=weights_dir))
    t0 = time.monotonic()
    # LNDb: TC sem contraste por critério de inclusão (Pedrosa et al. 2019) — fato documentado;
    # demais fatos de aquisição do LNDbAcqParams.csv oficial (o NIfTI não os carrega)
    image = load_nifti(
        NIFTI / f"{lid}.nii.gz", modality=Modality.CT, contrast_phase="none", **acq_meta(case)
    )
    total = registry.load(UPSTREAM_ID)
    base = ModelInputs(images=(image,), exam_type=ExamType.CT_CHEST)
    qa_total = total.applicability(base)
    if not qa_total.applicable:
        raise RuntimeError(f"{UPSTREAM_ID} não aplicável: {qa_total.reasons}")
    total_out = total.predict(base)
    t_total = time.monotonic() - t0
    model = registry.load(MODEL_ID)
    inputs = ModelInputs(
        images=(image,), exam_type=ExamType.CT_CHEST, upstream={UPSTREAM_ID: total_out}
    )
    qa = model.applicability(inputs)
    row: dict[str, Any] = {
        "case": case,
        "lndb_id": lid,
        "input_sha256": image.sha256,
        "shape_zyx": list(image.pixels.shape),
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
        code = {v: k for k, v in lm.labels.items()}[PRED_LABEL]
        pred = np.asarray(lm.array) == code
        if pred.shape != image.pixels.shape:
            raise RuntimeError(f"máscara {pred.shape} fora da grade da TC {image.pixels.shape}")
        masks = OUT / "masks"
        masks.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(masks / f"{lid}.npz", pred=np.packbits(pred), shape=pred.shape)
        meas = {m.key: m for m in out.measurements}
        row[VOLUME_KEY] = meas[VOLUME_KEY].value
        row["components_note"] = meas[VOLUME_KEY].note
        row["warnings"] = " | ".join(out.warnings)
    registry.unload_all()
    return row


def predict(cases: list[int], weights_dir: Path) -> None:
    rows_dir = OUT / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        lid = lndb_id(case)
        target = rows_dir / f"{lid}.json"
        if target.is_file():
            continue
        rec_path = _ct_record_path(case)
        if rec_path.is_file() and "error" in _read_json(rec_path):
            # TC recusada na conversão: conta como erro (nos dois braços), não some
            row: dict[str, Any] = {
                "case": case,
                "lndb_id": lid,
                "error": f"conversão: {_read_json(rec_path)['error']}",
            }
        elif not ct_converted(case):
            _log(lid, "sem NIfTI (ainda não baixada ou adiada); pulando")
            continue
        else:
            try:
                row = predict_one(case, weights_dir)
            except Exception as exc:  # noqa: BLE001 - registrado como falha, nunca substituído
                row = {"case": case, "lndb_id": lid, "error": f"{type(exc).__name__}: {exc}"}
        target.write_text(json.dumps(row, indent=1, default=str), encoding="utf-8")
        print(json.dumps(row, default=str), flush=True)


# --------------------------------------------------------------------------- evidência
def row_status(row: dict[str, Any] | None) -> str:
    if row is None:
        return "missing"
    if "error" in row:
        return "error"
    if not row.get("applicable"):
        return "abstained"
    if row.get(VOLUME_KEY) is None:
        return "error"
    return "ok"


def decide(y_true: int, status: str, volume_ml: float | None) -> int:
    """Decisão 0/1 pela regra; abstenção/erro/recusa = erro nos dois braços (1 - y_true)."""
    if y_true not in (0, 1):
        raise ValueError(f"y_true {y_true!r}")
    if status == "ok":
        if volume_ml is None or not math.isfinite(volume_ml):
            raise ValueError("status ok sem volume")
        return int(volume_ml >= RULE_ML)
    if status in ("abstained", "error"):
        return 1 - y_true
    raise ValueError(f"status {status!r} não entra na conta (rode predict)")


def _dice(a_count: int, b_count: int, inter: int) -> float:
    total = a_count + b_count
    return float("nan") if total == 0 else 2.0 * inter / total


def match_lesions(
    pred: Any | None,
    reader_masks: dict[int, Any],
    lesions: list[dict[str, Any]],
    nodule_ids: dict[int, set[int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Secundárias por lesão numa TC (máscaras na mesma grade ZYX).

    ``reader_masks``: leitor -> máscara com o id do achado do leitor (``trainNodules.csv``).
    Lesão detectada = algum voxel previsto dentro da segmentação de algum leitor que a marcou
    (e segmentou). Dice por leitor: componentes previstos (conectividade 26) que tocam a
    segmentação daquele leitor contra ela; 0 sem toque; NaN se o leitor não a segmentou.
    ``pred`` None (abstenção/erro): nada detectado, Dice 0 e componentes indefinidos.
    ``nodule_ids``: leitor -> ids dos achados com ``Nodule = 1``; um componente previsto sem
    voxel em nenhuma dessas marcas é "sem correspondência" (None = qualquer voxel > 0 conta).
    """
    import numpy as np
    from scipy.ndimage import label

    structure = np.ones((3, 3, 3), dtype=bool)
    if pred is not None:
        pred = np.asarray(pred, dtype=bool)
        pred_lab, n_pred = label(pred, structure=structure)
        sizes = np.bincount(pred_lab.ravel(), minlength=n_pred + 1)
    # correspondência dos componentes: marcas de NÓDULO de qualquer leitor (segmentação >= 3 mm
    # e a esfera fixa < 3 mm); o centroide de 1 voxel dos não nódulos não conta
    union_all = None
    for rad, m in reader_masks.items():
        if nodule_ids is None:
            marks = m > 0
        else:
            marks = np.isin(m, sorted(nodule_ids.get(rad, set()))) if nodule_ids.get(rad) else None
        if marks is not None:
            union_all = marks if union_all is None else (union_all | marks)
    rows = []
    for les in lesions:
        segs: dict[int, Any] = {}
        for rd in les["readers"]:
            if rd["segmented"] and rd["rad"] in reader_masks:
                segs[rd["rad"]] = reader_masks[rd["rad"]] == rd["rad_finding_id"]
        lesion_seg = None
        for s in segs.values():
            lesion_seg = s if lesion_seg is None else (lesion_seg | s)
        ref_voxels = int(lesion_seg.sum()) if lesion_seg is not None else 0
        detected = bool(pred is not None and lesion_seg is not None and pred[lesion_seg].any())
        row: dict[str, Any] = {
            "case": les["case"],
            "finding_id": les["finding_id"],
            "agreement": les["agreement"],
            "n_readers_segmented": les["n_readers_segmented"],
            "consensus_volume_mm3": les["consensus_volume_mm3"],
            "eq_diameter_mm": les["eq_diameter_mm"],
            "diameter_bin": les["diameter_bin"],
            "texture_mean": les["texture_mean"],
            "texture_class": les["texture_class"],
            "ref_voxels_union": ref_voxels,
            "detected": detected,
        }
        for rad in (1, 2, 3):
            s = segs.get(rad)
            if s is None or not s.any():
                row[f"dice_rad{rad}"] = float("nan")
                row[f"ref_voxels_rad{rad}"] = 0 if s is None else int(s.sum())
                continue
            row[f"ref_voxels_rad{rad}"] = int(s.sum())
            if pred is None:
                row[f"dice_rad{rad}"] = 0.0
                continue
            touched = np.unique(pred_lab[s])
            touched = touched[touched > 0]
            pred_count = int(sizes[touched].sum())
            inter = int(pred[s].sum())
            row[f"dice_rad{rad}"] = _dice(pred_count, int(s.sum()), inter)
        pair = [
            _dice(int(segs[a].sum()), int(segs[b].sum()), int((segs[a] & segs[b]).sum()))
            for i, a in enumerate(sorted(segs))
            for b in sorted(segs)[i + 1 :]
        ]
        row["reader_pair_dice_mean"] = float(np.nanmean(pair)) if pair else float("nan")
        rows.append(row)
    summary: dict[str, Any]
    if pred is None:
        summary = {"pred_components": None, "pred_components_unmatched": None}
    else:
        if union_all is None:
            matched: set[int] = set()
        else:
            matched = set(np.unique(pred_lab[union_all]).tolist()) - {0}
        summary = {
            "pred_components": int(n_pred),
            "pred_components_unmatched": int(n_pred - len(matched)),
        }
    summary["eligible_lesions"] = len(rows)
    summary["eligible_lesions_detected"] = sum(r["detected"] for r in rows)
    return rows, summary


def _load_packed(path: Path, key: str) -> Any:
    import numpy as np

    z = np.load(path)
    shape = tuple(int(s) for s in z["shape"])
    return np.unpackbits(z[key])[: int(np.prod(shape))].reshape(shape).astype(bool)


def infra_failed(lid: str, out: Path | None = None, archive: Path | None = None) -> bool:
    """Se a TC teve falha de bancada (processo morto por memória) arquivada e refeita."""
    base = out or OUT
    label = base.parent.name.removeprefix("totalseg-")
    # eval-preds/<totalseg-modelo>/<dataset> -> eval-preds/infra-failures
    archive = archive or base.parent.parent / "infra-failures"
    return (archive / f"{label}__{lid}__oom.json").is_file()


def conservative_frame(frame: Any) -> Any:
    """Análise conservadora da emenda de 01/01/2027: falha de bancada conta como erro."""
    cons = frame.copy()
    mask = cons["infra_rerun"].astype(bool)
    cons.loc[mask, "y_score"] = (1 - cons.loc[mask, "y_true"]).astype(float)
    cons.loc[mask, "status"] = "infra_failure_as_error"
    cons.loc[mask, "forced_error"] = True
    return cons


def evidence() -> Path:
    """``evidence.parquet`` (população primária, desfecho detection) e ``lesions.parquet``.

    ``y_score`` = decisão 0/1 da regra; abstenção, erro ou recusa = ``1 - y_true`` (erro nos
    dois braços). Nenhuma métrica é calculada aqui: a medição é do executor do plano.
    """
    import pandas as pd

    sel = _selection()
    lesions = eligible_lesions(_csv("trainNodules.csv"), _csv("trainNodules_gt.csv"))
    by_case: dict[int, list[dict[str, Any]]] = {}
    for les in lesions:
        by_case.setdefault(les["case"], []).append(les)
    nodule_ids: dict[int, dict[int, set[int]]] = {}
    for n in _csv("trainNodules.csv"):
        if int(n["Nodule"]) == 1:
            per_case = nodule_ids.setdefault(int(n["LNDbID"]), {})
            per_case.setdefault(int(n["RadID"]), set()).add(int(n["FindingID"]))
    population = [r for r in sel if r["in_population"]]
    missing = [
        r["lndb_id"] for r in population if not (OUT / "rows" / f"{r['lndb_id']}.json").is_file()
    ]
    if missing:
        raise SystemExit(f"população incompleta: {len(missing)} TC sem linha de predição")
    ct_rows, lesion_rows = [], []
    for r in sel:
        if r["priority"] == 0:
            continue
        lid = r["lndb_id"]
        path = OUT / "rows" / f"{lid}.json"
        pred_row = _read_json(path) if path.is_file() else None
        status = row_status(pred_row)
        npz = OUT / "masks" / f"{lid}.npz"
        pred = _load_packed(npz, "pred") if status == "ok" and npz.is_file() else None
        if status == "ok" and pred is None:
            raise SystemExit(f"{lid}: linha ok sem máscara prevista")
        reader_masks = {}
        for rad in range(1, r["n_readers"] + 1):
            mpath = MASKS / f"{lid}_rad{rad}.nii.gz"
            if not mpath.is_file():
                raise SystemExit(f"{mpath} ausente: rode 'convert'")
            reader_masks[rad] = _load_mask_zyx(mpath)
            if pred is not None and reader_masks[rad].shape != pred.shape:
                raise SystemExit(f"{lid}: máscara do leitor {rad} fora da grade da predição")
        les_out, summary = match_lesions(
            pred if status == "ok" else None,
            reader_masks,
            by_case.get(r["case"], []),
            nodule_ids.get(r["case"], {}),
        )
        for row in les_out:
            row["lndb_id"] = lid
            row["ct_class"] = r["class"]
            row["in_population"] = r["in_population"]
            row["three_reader"] = r["three_reader"]
            row["ct_status"] = status
        lesion_rows.extend(les_out)
        if not r["in_population"]:
            continue
        volume = pred_row.get(VOLUME_KEY) if pred_row else None
        ct_rows.append(
            {
                "image_id": lid,
                "patient_id": lid,  # uma TC por paciente no LNDb
                "y_true": int(r["y_true"]),
                "y_score": float(decide(int(r["y_true"]), status, volume)),
                "status": status,
                "forced_error": status != "ok",
                "infra_rerun": infra_failed(lid),
                "pred_volume_ml": volume,
                "n_readers": r["n_readers"],
                "three_reader": r["three_reader"],
                "clean_negative": r["clean_negative"],
                **summary,
            }
        )
    frame = pd.DataFrame(ct_rows)
    target = OUT / "evidence.parquet"
    frame.to_parquet(target, index=False)
    conservative_frame(frame).to_parquet(OUT / "evidence_conservative.parquet", index=False)
    print(f"falhas de bancada refeitas: {int(frame.infra_rerun.sum())}", flush=True)
    pd.DataFrame(lesion_rows).to_parquet(OUT / "lesions.parquet", index=False)
    meta = {
        "model_id": MODEL_ID,
        "dataset": "LNDb (Zenodo 8348419), CC BY-NC-ND 4.0",
        "rule": f"{VOLUME_KEY} >= {RULE_ML} (any_volume_ge_0_1ml)",
        "error_rule": "abstenção/erro/recusa: y_score = 1 - y_true (erro nos dois braços)",
        "n_rows": len(frame),
        "status_by_class": {
            str(k): v for k, v in frame.groupby(["y_true", "status"]).size().to_dict().items()
        },
        "n_lesion_rows": len(lesion_rows),
        "script": "scripts/predict_ct_lndb.py",
    }
    _write_json(OUT / "evidence.meta.json", meta)
    print(f"{len(frame)} TC; status por classe: {meta['status_by_class']} -> {target}")
    return target


# --------------------------------------------------------------------------- CLI
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download-meta")
    sub.add_parser("select")
    dl = sub.add_parser("download")
    dl.add_argument("--archive", action="append", choices=sorted(ARCHIVES), default=[])
    dl.add_argument("--jobs", type=int, default=1, help="arquivos em paralelo (máx. 3)")
    dl.add_argument("--no-prep", action="store_true", help="pula metadados/seleção/máscaras")
    sub.add_parser("convert")
    fd = sub.add_parser("fetch-deferred")
    fd.add_argument("--case", type=int, action="append", default=[])
    sub.add_parser("reference")
    sub.add_parser("status")
    pr = sub.add_parser("predict")
    pr.add_argument("--one", type=int, action="append", default=[])
    pr.add_argument("--limit", type=int, default=None)
    pr.add_argument("--population-only", action="store_true")
    pr.add_argument("--weights-dir", type=Path, default=Path("/root/medai-cache/weights/registry"))
    sub.add_parser("evidence")
    args = parser.parse_args()
    if args.cmd == "download-meta":
        print(download_meta())
    elif args.cmd == "select":
        print(write_selection())
    elif args.cmd == "download":
        global LOG_PREFIX
        if args.no_prep and len(args.archive) == 1:
            LOG_PREFIX = f"[{args.archive[0]}]"
        return download(args.archive or sorted(ARCHIVES), min(args.jobs, 3), not args.no_prep)
    elif args.cmd == "convert":
        convert_masks()
        convert_staged()
    elif args.cmd == "fetch-deferred":
        fetch_deferred(args.case or None)
    elif args.cmd == "reference":
        print(reference())
    elif args.cmd == "status":
        print(json.dumps(status(), indent=1, default=str))
    elif args.cmd == "predict":
        sel = sorted(
            (
                r
                for r in _selection()
                if r["priority"] in ((1,) if args.population_only else (1, 2))
            ),
            key=lambda r: (r["priority"], r["case"]),
        )
        cases = args.one or [r["case"] for r in sel][: args.limit or None]
        predict(cases, args.weights_dir)
    elif args.cmd == "evidence":
        evidence()
    return 0


if __name__ == "__main__":
    sys.exit(main())
