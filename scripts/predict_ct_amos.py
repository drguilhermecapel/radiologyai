#!/usr/bin/env python3
"""Volume esplênico do ``ct-biomarkers`` no AMOS-CT: seleção, referência, predição, linhagem.

Conjunto: AMOS 2022 (Ji et al., NeurIPS 2022 Datasets and Benchmarks, arXiv:2206.08023),
Zenodo 7262581 (``amos22.zip``, 24.234.336.519 bytes, md5
``67717b2a483ac0744c89c3016b7aaef7``). O registro do Zenodo declara CC BY 4.0; o
``dataset.json`` dentro do zip declara CC-BY-SA 4.0. Vale a mais restritiva (BY-SA).
São 300 TC rotuladas (``labelsTr`` 200 + ``labelsVa`` 100, ids < 500), de dois hospitais de
Longgang (Shenzhen), 2018-2021, com 15 órgãos; baço = rótulo 1.

O zip nunca vai inteiro para o disco: o diretório central é lido por Range HTTP e cada
membro é extraído sozinho (o ``zipfile`` confere o CRC-32 do membro; o sha256 do arquivo
extraído fica na linha do caso).

Subcomandos
-----------
``select``      membros das TC rotuladas -> ``selection.csv`` (id, membros, tamanho, CRC).
``labels``      extrai os 300 rótulos de TC e o ``dataset.json``.
``reference``   só o PADRÃO DE REFERÊNCIA: volume do baço e do fígado, vazio, cortado pelo FOV.
                Grava ``reference.json`` (fora do git). Imprime só contagens.
``predict``     para cada caso elegível: extrai a TC, roda ``totalseg-total-3mm`` e
                ``ct-biomarkers`` pelo registro do produto, grava baço, fígado e as
                projeções da linhagem, apaga a TC. Retomável (uma linha por caso).
``smoke``       o mesmo caminho numa TC de ``imagesTs`` (sem rótulo, fora da população).
``lineage``     cada TC elegível contra as 1939 TC do TotalSegmentator v3 (critério do
                PleThora/KiTS23; projeções do TS v3 reaproveitadas do cache do KiTS23).
``evidence``    ``evidence.parquet`` (baço) e ``evidence_liver.parquet`` (fígado), y_true e y_pred.
                Nenhuma métrica é calculada aqui.

Regras PRÉ-ESPECIFICADAS (01/01/2027, antes de qualquer predição no AMOS)
------------------------------------------------------------------------
* População: as TC rotuladas cujo baço de referência não está vazio e não encosta na
  primeira nem na última fatia de nenhum eixo (a mesma regra ``touches_border`` que o
  produto aplica à máscara prevista). Contagem pela referência, sem modelo: 290 elegíveis,
  2 com baço vazio e 8 com baço cortado.
* Unidade = paciente (cada id do AMOS é um paciente).
* ``y_true`` = voxels do rótulo 1 x volume do voxel da afim do NIfTI (mL).
  ``y_pred`` = ``spleen_volume_ml`` do ``ct-biomarkers`` sobre o mapa ``total`` do
  ``totalseg-total-3mm``. Abstenção, erro, recusa do carregador ou da aplicabilidade =
  NaN (conta no denominador; o protocolo 2026-11-v1 não tolera abstenção).
* Secundária descritiva, sem julgamento: concordância da decisão no limiar do manifesto
  (314,47 mL) entre referência e produto. Pela referência: 38 elegíveis acima e 252 abaixo.
* Linhagem: qualquer TC elegível com min(NCC coronal, NCC sagital) >= 0,6 contra alguma
  das 1939 TC do TotalSegmentator v3 torna o vazamento do item conhecido (teto C).

Emenda de 02/01/2027 (antes de qualquer predição no AMOS): volume hepático
-------------------------------------------------------------------------
* Segundo item, ``ct-biomarkers@amos-ct#hepatomegaly``: a mesma regra de população aplicada
  ao fígado (rótulo 6). Contagem pela referência, sem modelo: 277 elegíveis, 0 com fígado
  vazio e 23 com fígado cortado; 274 elegíveis também para o baço, 3 só para o fígado.
* ``y_true`` = voxels do rótulo 6 x volume do voxel; ``y_pred`` = ``liver_volume_ml`` do
  mesmo ``ct-biomarkers`` na mesma passada. Medida pura: nenhum limiar, nenhuma decisão.
* A predição roda na união das duas populações; cada linha grava as duas medidas. A linhagem
  confere a união e conta as correspondências separadamente por população (a regra de
  vazamento de cada item olha só a sua população).
* O diâmetro da aorta abdominal ficou fora: o produto delimita a região abdominal pelas
  vértebras T12/L1 do próprio modelo e o AMOS não tem rótulo de vértebra, então a referência
  não seria independente.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

DATA = Path("/root/medai-cache/datasets/amos22")
OUT = Path("/root/medai-cache/eval-preds/ct-biomarkers/amos-ct")
ZIP_URL = "https://zenodo.org/api/records/7262581/files/amos22.zip/content"
ZIP_BYTES = 24234336519
ZIP_MD5 = "67717b2a483ac0744c89c3016b7aaef7"
WEIGHTS = Path("/root/medai-cache/weights/registry")
MODEL_ID = "ct-biomarkers"
UPSTREAM_ID = "totalseg-total-3mm"
MEASUREMENT = "spleen_volume_ml"
LIVER_MEASUREMENT = "liver_volume_ml"
SPLEEN = 1
LIVER = 6
THRESHOLD_ML = 314.47  # ponto de operação do manifesto (descritivo aqui)
PLAN_COUNTS = {"eligible": 290, "empty": 2, "truncated": 8}
PLAN_COUNTS_LIVER = {"eligible": 277, "empty": 0, "truncated": 23}  # emenda de 02/01/2027
MAX_CT_ID = 500  # ids < 500 são TC no AMOS
_MEMBER = re.compile(
    r"^amos22/(imagesTr|imagesVa|labelsTr|labelsVa|imagesTs)/amos_(\d{4})\.nii\.gz$"
)


class HTTPFile(io.RawIOBase):
    """Arquivo remoto somente leitura por Range HTTP (para o ``zipfile``)."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos = url, size, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        headers = {"Range": f"bytes={self.pos}-{end}"}
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data: bytes = resp.read()
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2**attempt)
        self.pos += len(data)
        return data

    def readinto(self, b: Any) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def open_zip() -> Any:
    import zipfile

    return zipfile.ZipFile(io.BufferedReader(HTTPFile(ZIP_URL, ZIP_BYTES), buffer_size=1 << 22))


def parse_member(name: str) -> tuple[str, int] | None:
    """``(pasta, id)`` de um membro NIfTI do AMOS; None para o resto (inclui ``__MACOSX``)."""
    m = _MEMBER.match(name)
    return (m.group(1), int(m.group(2))) if m else None


def case_id(number: int) -> str:
    return f"amos_{number:04d}"


# --------------------------------------------------------------------------- seleção
def select_rows(infos: list[Any]) -> list[dict[str, Any]]:
    """TC (id < 500) com imagem e rótulo em Tr/Va, em ordem de id."""
    images: dict[int, Any] = {}
    labels: dict[int, Any] = {}
    for info in infos:
        parsed = parse_member(info.filename)
        if not parsed or parsed[1] >= MAX_CT_ID:
            continue
        folder, number = parsed
        if folder in ("imagesTr", "imagesVa"):
            images[number] = info
        elif folder in ("labelsTr", "labelsVa"):
            labels[number] = info
    rows = []
    for number in sorted(images.keys() & labels.keys()):
        img, lab = images[number], labels[number]
        rows.append(
            {
                "case_id": case_id(number),
                "split": "Tr" if "imagesTr" in img.filename else "Va",
                "image_member": img.filename,
                "image_bytes": img.file_size,
                "image_crc32": f"{img.CRC:08x}",
                "label_member": lab.filename,
                "label_bytes": lab.file_size,
                "label_crc32": f"{lab.CRC:08x}",
            }
        )
    return rows


def write_selection() -> Path:
    rows = select_rows(open_zip().infolist())
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "selection.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _selection() -> list[dict[str, str]]:
    with (DATA / "selection.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def label_path(sel: dict[str, str]) -> Path:
    return DATA / sel["label_member"]


def extract_labels() -> int:
    z = open_zip()
    n = 0
    for sel in _selection():
        target = label_path(sel)
        if not (target.is_file() and target.stat().st_size == int(sel["label_bytes"])):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(sel["label_member"]))  # CRC-32 conferido
        n += 1
    meta = DATA / "amos22" / "dataset.json"
    if not meta.is_file():
        meta.write_bytes(z.read("amos22/dataset.json"))
    return n


# --------------------------------------------------------------------------- referência
def organ_reference(arr: Any, affine: Any, label: int) -> dict[str, Any]:
    """Volume (mL) e elegibilidade de um órgão de referência num rótulo AMOS."""
    import numpy as np

    from radiologyai.analysis.biomarkers.geometry import touches_border

    organ = np.asarray(arr) == label
    voxels = int(organ.sum())
    voxel_ml = float(abs(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000.0
    if voxels == 0:
        status = "empty"
    elif touches_border(organ):
        status = "truncated"
    else:
        status = "eligible"
    return {"status": status, "voxels": voxels, "volume_ml": voxels * voxel_ml}


def spleen_reference(arr: Any, affine: Any) -> dict[str, Any]:
    """Volume (mL) e elegibilidade do baço de referência num rótulo AMOS."""
    return organ_reference(arr, affine, SPLEEN)


def liver_fields(arr: Any, affine: Any) -> dict[str, Any]:
    """Campos ``liver_*`` da linha de referência (emenda de 02/01/2027)."""
    ref = organ_reference(arr, affine, LIVER)
    return {f"liver_{k}": v for k, v in ref.items()}


def reference() -> Path:
    import nibabel as nib

    rows = []
    for sel in _selection():
        img = nib.load(str(label_path(sel)))
        arr = img.dataobj
        ref = spleen_reference(arr, img.affine)
        rows.append(
            {
                "case_id": sel["case_id"],
                "split": sel["split"],
                **ref,
                **liver_fields(arr, img.affine),
            }
        )
    counts = {k: sum(r["status"] == k for r in rows) for k in PLAN_COUNTS}
    liver_counts = {k: sum(r["liver_status"] == k for r in rows) for k in PLAN_COUNTS}
    eligible = [r for r in rows if r["status"] == "eligible"]
    summary = {
        "counts": counts,
        "liver_counts": liver_counts,
        "matches_plan": counts == PLAN_COUNTS and liver_counts == PLAN_COUNTS_LIVER,
        "eligible_at_or_above_threshold": sum(r["volume_ml"] >= THRESHOLD_ML for r in eligible),
        "eligible_below_threshold": sum(r["volume_ml"] < THRESHOLD_ML for r in eligible),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "reference.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return path


def _reference() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((OUT / "reference.json").read_text(encoding="utf-8"))
    return data


# --------------------------------------------------------------------------- imagem
@contextlib.contextmanager
def case_image(z: Any, member: str, name: str) -> Iterator[tuple[Path, str]]:
    """Extrai um membro para um temporário (CRC-32 conferido), devolve o sha256 e apaga."""
    tmp = DATA / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    target = tmp / f"{name}.nii.gz"
    try:
        digest = hashlib.sha256()
        with z.open(member) as src, target.open("wb") as dst:
            for chunk in iter(lambda: src.read(1 << 22), b""):
                digest.update(chunk)
                dst.write(chunk)
        yield target, digest.hexdigest()
    finally:
        target.unlink(missing_ok=True)


def proj_path(case: str) -> Path:
    return DATA / "amos_proj" / f"{case}.npz"


def cache_projection(case: str, image_path: Path) -> Path:
    import nibabel as nib
    import numpy as np
    import predict_ct_kits23 as kits

    target = proj_path(case)
    target.parent.mkdir(parents=True, exist_ok=True)
    proj = kits.projection_with_control(kits.canonical_iso(nib.load(str(image_path))))
    tmp = target.with_name(f".partial.{target.name}")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **proj)
    tmp.replace(target)
    return target


# --------------------------------------------------------------------------- predição
def predict_one(case: str, image_path: Path, weights_dir: Path) -> dict[str, Any]:
    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.registry import Registry
    from radiologyai.analysis.types import Modality
    from radiologyai.catalog.schema import ExamType
    from radiologyai.config.settings import Settings

    t0 = time.monotonic()
    try:
        image = load_nifti(image_path, modality=Modality.CT)
    except Exception as exc:  # noqa: BLE001 - recusa do carregador: abstenção
        return {"case_id": case, "stage": "loader", "error": f"{type(exc).__name__}: {exc}"}
    registry = Registry(weights_dir=weights_dir, settings=Settings(weights_dir=weights_dir))
    try:
        total = registry.load(UPSTREAM_ID)
        base = ModelInputs(images=(image,), exam_type=ExamType.CT_ABDOMEN)
        qa_total = total.applicability(base)
        row: dict[str, Any] = {
            "case_id": case,
            "input_sha256": image.sha256,
            "shape_product_grid": list(image.pixels.shape),
            "spacing_mm_product_grid": json.dumps(image.spacing_mm),
        }
        if not qa_total.applicable:
            row["abstention"] = "upstream:" + ",".join(r.value for r in qa_total.reasons)
            return row
        total_out = total.predict(base)
        row["seconds_total3mm"] = round(time.monotonic() - t0, 1)
        model = registry.load(MODEL_ID)
        inputs = ModelInputs(
            images=(image,), exam_type=ExamType.CT_ABDOMEN, upstream={UPSTREAM_ID: total_out}
        )
        qa = model.applicability(inputs)
        if not qa.applicable:
            row["abstention"] = ",".join(r.value for r in qa.reasons)
            return row
        out = model.predict(inputs)
        meas = {m.key: m for m in out.measurements}
        m = meas[MEASUREMENT]
        row[MEASUREMENT] = m.value
        row["abstention"] = None if m.abstention is None else str(m.abstention)
        row["note"] = m.note
        lv = meas[LIVER_MEASUREMENT]
        row[LIVER_MEASUREMENT] = lv.value
        row["liver_abstention"] = None if lv.abstention is None else str(lv.abstention)
        row["liver_note"] = lv.note
        row["warnings"] = " | ".join(out.warnings)
    finally:
        registry.unload_all()
    return row


def union_cases(ref_rows: list[dict[str, Any]]) -> list[str]:
    """Casos elegíveis para o baço ou para o fígado (a predição roda uma vez por caso)."""
    return [
        r["case_id"]
        for r in ref_rows
        if r["status"] == "eligible" or r.get("liver_status") == "eligible"
    ]


def pending(cases: list[str], rows_dir: Path) -> list[str]:
    return [c for c in cases if not (rows_dir / f"{c}.json").is_file()]


def predict(only: list[str], weights_dir: Path) -> None:
    ref = _reference()
    if not ref["summary"]["matches_plan"]:
        raise SystemExit(f"contagem {ref['summary']['counts']} difere do plano; emende antes")
    eligible = union_cases(ref["rows"])
    if only:
        eligible = [c for c in eligible if c in set(only)]
    members = {s["case_id"]: s["image_member"] for s in _selection()}
    rows_dir = OUT / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    z = open_zip()
    for case in pending(eligible, rows_dir):
        try:
            with case_image(z, members[case], case) as (path, sha):
                row = predict_one(case, path, weights_dir)
                row["download_sha256"] = sha
                if not proj_path(case).is_file():
                    try:  # aproveita a TC extraída para a linhagem; nunca afeta a linha
                        cache_projection(case, path)
                    except Exception as exc:  # noqa: BLE001
                        row["projection_error"] = f"{type(exc).__name__}: {exc}"
        except BaseException as exc:  # noqa: BLE001 - registrado como erro do caso
            if isinstance(exc, KeyboardInterrupt):
                raise
            row = {"case_id": case, "stage": "run", "error": f"{type(exc).__name__}: {exc}"}
        (rows_dir / f"{case}.json").write_text(
            json.dumps(row, indent=1, default=str), encoding="utf-8"
        )
        print(json.dumps({k: row.get(k) for k in ("case_id", "stage", "error")}), flush=True)


def smoke(weights_dir: Path) -> Path:
    """Caminho completo numa TC de ``imagesTs`` (sem rótulo; fora de qualquer população)."""
    z = open_zip()
    names = sorted(
        i.filename
        for i in z.infolist()
        if (p := parse_member(i.filename)) and p[0] == "imagesTs" and p[1] < MAX_CT_ID
    )
    member = names[0]
    with case_image(z, member, "smoke") as (path, sha):
        row = predict_one(member, path, weights_dir)
        row["download_sha256"] = sha
    target = OUT / "smoke.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(row, indent=1, default=str), encoding="utf-8")
    return target


# --------------------------------------------------------------------------- linhagem
def lineage() -> Path:
    import numpy as np
    import predict_ct_kits23 as kits
    import predict_ct_plethora as shared

    pool = kits.ts_projections()
    if len(pool) != kits.N_TS_CT:
        raise SystemExit(f"{len(pool)} projeções do TS v3; esperadas {kits.N_TS_CT}")
    kits._POOL.clear()
    kits._POOL.update(pool)
    ref = _reference()
    eligible = union_cases(ref["rows"])
    spleen_pop = {r["case_id"] for r in ref["rows"] if r["status"] == "eligible"}
    liver_pop = {r["case_id"] for r in ref["rows"] if r.get("liver_status") == "eligible"}
    rows = []
    for case in eligible:
        row: dict[str, Any] = {"case_id": case}
        if not proj_path(case).is_file():
            row["error"] = "projeção ausente (a predição do caso não rodou)"
        else:
            z = np.load(proj_path(case))
            row.update(kits.lineage_case({k: z[k] for k in z.files}, set()))
        rows.append(row)
    checked = [r for r in rows if "best_ncc" in r]
    result = {
        "train_source": kits.TS_ZIP_URL,
        "n_train_images": len(pool),
        "rule": f"min(NCC coronal, NCC sagital) em passa-alta >= {shared.LINEAGE_NCC_MATCH}",
        "n_cases": len(eligible),
        "n_checked": len(checked),
        "n_errors": len(rows) - len(checked),
        "n_matches": sum(r["match"] for r in checked),
        "n_matches_spleen_population": sum(
            r["match"] for r in checked if r["case_id"] in spleen_pop
        ),
        "n_matches_liver_population": sum(r["match"] for r in checked if r["case_id"] in liver_pop),
        "positive_controls_passed": sum(
            r["positive_control_ncc"] >= shared.LINEAGE_NCC_MATCH for r in checked
        ),
        "max_best_ncc": max((r["best_ncc"] for r in checked), default=None),
        "rows": rows,
    }
    path = OUT / "lineage.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- evidência
def evidence_frame(ref_rows: list[dict[str, Any]], pred_rows: dict[str, dict[str, Any]]) -> Any:
    """Uma linha por caso elegível; sem linha, erro ou abstenção => ``y_pred`` NaN."""
    import math

    import pandas as pd

    out = []
    for r in ref_rows:
        if r["status"] != "eligible":
            continue
        p = pred_rows.get(r["case_id"], {})
        value = p.get(MEASUREMENT)
        ok = value is not None and not p.get("error") and not p.get("abstention")
        y_pred = float(value) if ok else math.nan
        out.append(
            {
                "patient_id": r["case_id"],
                "split": r["split"],
                "y_true": r["volume_ml"],
                "y_pred": y_pred,
                "abstention": (
                    p.get("abstention") or p.get("error") or (None if ok else "sem linha")
                ),
                "ref_above_threshold": r["volume_ml"] >= THRESHOLD_ML,
                "pred_above_threshold": None if not ok else y_pred >= THRESHOLD_ML,
            }
        )
    return pd.DataFrame(out)


def liver_evidence_frame(
    ref_rows: list[dict[str, Any]], pred_rows: dict[str, dict[str, Any]]
) -> Any:
    """Item do fígado: uma linha por caso elegível; sem medida => ``y_pred`` NaN."""
    import math

    import pandas as pd

    out = []
    for r in ref_rows:
        if r.get("liver_status") != "eligible":
            continue
        p = pred_rows.get(r["case_id"], {})
        value = p.get(LIVER_MEASUREMENT)
        upstream = str(p.get("abstention") or "").startswith("upstream:")
        ok = (
            value is not None
            and not p.get("error")
            and not p.get("liver_abstention")
            and not upstream
        )
        reason = p.get("liver_abstention") or p.get("error")
        if upstream:
            reason = p.get("abstention")
        out.append(
            {
                "patient_id": r["case_id"],
                "split": r["split"],
                "y_true": r["liver_volume_ml"],
                "y_pred": float(value) if ok else math.nan,
                "abstention": reason or (None if ok else "sem linha"),
            }
        )
    return pd.DataFrame(out)


def evidence() -> Path:
    ref = _reference()
    rows_dir = OUT / "rows"
    preds = {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(rows_dir.glob("*.json"))
    }
    frame = evidence_frame(ref["rows"], preds)
    path = OUT / "evidence.parquet"
    frame.to_parquet(path, index=False)
    print(f"baço: {len(frame)} casos; sem medida: {int(frame['y_pred'].isna().sum())}")
    liver = liver_evidence_frame(ref["rows"], preds)
    liver.to_parquet(OUT / "evidence_liver.parquet", index=False)
    print(f"fígado: {len(liver)} casos; sem medida: {int(liver['y_pred'].isna().sum())}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("select", "labels", "reference", "lineage", "evidence"):
        sub.add_parser(name)
    for name in ("predict", "smoke"):
        p = sub.add_parser(name)
        p.add_argument("--weights-dir", type=Path, default=WEIGHTS)
        if name == "predict":
            p.add_argument("--one", action="append", default=[])
    args = parser.parse_args()
    if args.cmd == "select":
        print(write_selection())
    elif args.cmd == "labels":
        print(extract_labels())
    elif args.cmd == "reference":
        print(reference())
    elif args.cmd == "predict":
        predict(args.one, args.weights_dir)
    elif args.cmd == "smoke":
        print(smoke(args.weights_dir))
    elif args.cmd == "lineage":
        print(lineage())
    elif args.cmd == "evidence":
        print(evidence())
    return 0


if __name__ == "__main__":
    sys.exit(main())
