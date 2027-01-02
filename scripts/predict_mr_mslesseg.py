#!/usr/bin/env python3
"""Carga de lesão de substância branca do ``lst-ai`` no MSLesSeg: seleção, referência, predição.

Conjunto: MSLesSeg (Guarnera, Rondinella et al., Scientific Data 2025,
doi:10.1038/s41597-025-05250-y), figshare 27919209 v1, CC BY 4.0. Arquivo usado:
``MSLesSeg Dataset.zip`` (1.473.284.755 bytes, md5 ``cb30cfb13b0981443c300a5e51dd91cd``,
id 52771814). São 75 pacientes de EM (Hospital Garibaldi, Catânia; aparelhos de 1,5 e
3 T), 115 exames com T1, T2, FLAIR e máscara de lesão, já registrados ao MNI152 de 1 mm
(FLIRT, afim de 12 graus de liberdade) e sem crânio (FSL BET); treino 53 pacientes (P1-P53,
1 a 4 tempos em ``train/P<n>/T<k>/``) e teste 22 (P54-P75, um tempo em ``test/P<n>/``). As
máscaras do teste ESTÃO no zip público.

Subcomandos
-----------
``download``   baixa o zip para ``download/`` (se ausente) e confere tamanho e md5.
``select``     um exame por paciente -> ``selection.csv``; extrai só FLAIR, T1 e máscara
               desses exames e as tabelas de ``info_dataset`` para ``extracted/``.
``reference``  só o PADRÃO DE REFERÊNCIA e a entrada: volume da máscara, geometria,
               binaridade, portão "sem crânio" do produto (regra emendada) nas duas entradas. Grava
               ``reference.json`` (fora do git). Imprime só contagens e agregados.
``predict``    para cada caso elegível: ``lst-ai`` pelo registro do produto (recusa enquanto
               o manifesto estiver ``planned``), grava ``white_matter_lesion_volume_ml``.
               Retomável (uma linha por caso).
``evidence``   ``evidence.parquet`` com ``y_true`` (referência) e ``y_pred`` (produto).
               Nenhuma métrica é calculada aqui.

Regras PRÉ-ESPECIFICADAS (02/01/2027, antes de qualquer predição no MSLesSeg)
-------------------------------------------------------------------------
* Um exame por paciente: o PRIMEIRO tempo (``T1`` do treino; o único exame do teste).
  Sem troca para um tempo posterior: primeiro tempo incompleto => paciente fora, contado.
* Treino e teste entram juntos (o LST-AI não treinou em nenhum dos dois); ``split`` fica
  como coluna descritiva.
* Elegível: FLAIR, T1 e máscara presentes, mesma grade e mesma afim (tolerância 1e-3),
  máscara só com 0 e 1. Máscara vazia continua elegível (0 mL é valor de referência
  legítimo) e é contada à parte.
* Unidade = paciente (``patient_id`` = ``P<n>``).
* ``y_true`` = voxels da máscara x volume do voxel pela afim do NIfTI (mL, espaço MNI152
  do conjunto). ``y_pred`` = ``white_matter_lesion_volume_ml`` do ``lst-ai`` na grade do
  FLAIR de entrada (o mesmo espaço). Abstenção (inclusive o portão "sem crânio"), erro ou
  recusa = NaN (conta no denominador; o protocolo 2026-11-v1 não tolera abstenção).
* Item só de medida (REQ-134): nenhum limiar nem ponto de operação é avaliado.

Contagem só da referência e da entrada, sem modelo (02/01/2027)
---------------------------------------------------------------
75 pacientes, 75 elegíveis (53 do treino, 22 do teste), nenhuma máscara vazia, nenhuma
divergência de grade ou afim, nenhuma máscara não binária; o volume calculado confere em 1%
com a coluna ``Lesion Volume`` (mm³) da tabela clínica nos 75. O portão "sem crânio" do
produto (faces do volume em zero e volume não nulo <= 2500 mL, congelado no manifesto antes
desta contagem) reprova 67 dos 75 pacientes: sinal na face inferior do volume (z = -72 mm;
compatível com tronco e cerebelo cortados pelo campo, não conferido visualmente) em 37 FLAIR
e 59 T1, e 1 T1 acima de 2500 mL. Com o portão de hoje o item reprovaria por abstenção;
qualquer mudança no portão é emenda separada, antes da predição, justificada fora dos
desfechos do MSLesSeg.

Emenda de 02/01/2027, antes de qualquer predição: portão "sem crânio" por anatomia
--------------------------------------------------------------------------------
O próprio manifesto do ``lst-ai`` cita entradas como as do MSLesSeg como uso previsto, e o
encéfalo sem crânio não termina no crânio (tronco e cerebelo inferior seguem pelo forame
magno). A regra nova (``looks_skull_stripped``) libera só a face CAUDAL do volume, identificada
pela afim (nunca pela ordem dos eixos), até 30 cm² de sinal (forame magno ~8 cm²; cerebelo
inferior com tronco ~28 cm²; pescoço adulto 80 a 140 cm²); as outras cinco faces seguem em zero,
o volume não nulo segue <= 2500 mL (volume intracraniano adulto ~1100-1900 mL; cabeça inteira
> 3000 mL) e orientação incerta (sem afim, afim degenerada ou eixo a mais de ~26 graus do
craniocaudal) mantém a regra estrita. Os limiares (``stripped_caudal_face_max_cm2`` 30,
``stripped_axis_min_abs_cos`` 0,9, ``stripped_max_nonzero_ml`` 2500) foram escritos no
manifesto e testados ANTES da recontagem abaixo e não mudam depois dela.

Recontagem só da entrada com a regra emendada (T1 e FLAIR dos 75 primeiros exames; sem
modelo, sem máscara): face caudal reconhecida (fatia 0 do eixo z, índice crescente para o
superior) nas 150 imagens; passam 68 FLAIR e 31 T1, **31 pacientes com as duas**; 44 reprovam
(todos pelo T1; 7 também pelo FLAIR): 43 T1 e 7 FLAIR por área na face caudal acima de 30 cm²
(30,9 a 181,2 cm² no T1, 31,5 a 68,9 cm² no FLAIR; não conferido visualmente se é tecido
extracerebral deixado pelo BET ou cerebelo mais largo no nível do corte) e 1 T1 acima de
2500 mL. Como o protocolo não tolera abstenção (``max_abstention_fraction`` 0), o item AINDA
reprova pelas regras; o limiar não é reajustado depois desta contagem.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

DATA = Path("/root/medai-cache/datasets/mslesseg")
ZIP = DATA / "download" / "MSLesSeg_Dataset.zip"
EXTRACTED = DATA / "extracted"
OUT = Path("/root/medai-cache/eval-preds/lst-ai/mslesseg")
ZIP_URL = "https://ndownloader.figshare.com/files/52771814"
ZIP_BYTES = 1473284755
ZIP_MD5 = "cb30cfb13b0981443c300a5e51dd91cd"
WEIGHTS = Path("/root/medai-cache/weights/registry")
MODEL_ID = "lst-ai"
MEASUREMENT = "white_matter_lesion_volume_ml"
STRIPPED_MAX_ML = 2500.0  # config.stripped_max_nonzero_ml do manifesto, congelado antes do QC
# config.stripped_caudal_face_max_cm2 e .stripped_axis_min_abs_cos (emenda de 02/01/2027,
# fixados pela anatomia antes da recontagem)
STRIPPED_CAUDAL_MAX_CM2 = 30.0
STRIPPED_AXIS_MIN_COS = 0.9
AFFINE_ATOL = 1e-3
REQUIRED = ("FLAIR", "T1", "MASK")
STATUSES = ("eligible", "incomplete", "geometry", "nonbinary")
PLAN_COUNTS = {"eligible": 75, "incomplete": 0, "geometry": 0, "nonbinary": 0}
PLAN_EMPTY_MASKS = 0
# portão "sem crânio" emendado (02/01/2027); descritivo. Regra estrita anterior: 37 e 60.
PLAN_GATE_FAIL = {"flair": 7, "t1": 44}
INFO_MEMBERS = (
    "MSLesSeg Dataset/info_dataset/clinical_data.csv",
    "MSLesSeg Dataset/info_dataset/patient_scanners_info/patient_scanners_info_FLAIR.csv",
    "MSLesSeg Dataset/info_dataset/patient_scanners_info/patient_scanners_info_T1.csv",
)
_TRAIN = re.compile(
    r"^MSLesSeg Dataset/train/P(\d+)/T(\d+)/P(\d+)_T(\d+)_(FLAIR|T1|T2|MASK)\.nii\.gz$"
)
_TEST = re.compile(r"^MSLesSeg Dataset/test/P(\d+)/P(\d+)_(FLAIR|T1|T2|MASK)\.nii\.gz$")


def parse_member(name: str) -> tuple[str, int, int, str] | None:
    """``(split, paciente, tempo, tipo)`` de um NIfTI do MSLesSeg; None para o resto."""
    m = _TRAIN.match(name)
    if m:
        p, t, p2, t2, kind = m.groups()
        if p != p2 or t != t2:
            return None
        return "train", int(p), int(t), kind
    m = _TEST.match(name)
    if m:
        p, p2, kind = m.groups()
        if p != p2:
            return None
        return "test", int(p), 1, kind
    return None


def patient_id(number: int) -> str:
    return f"P{number}"


# --------------------------------------------------------------------------- download
def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download() -> Path:
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not ZIP.is_file():
        tmp = ZIP.with_name(f".partial.{ZIP.name}")
        with urllib.request.urlopen(ZIP_URL, timeout=120) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh, 1 << 22)
        tmp.replace(ZIP)
    size = ZIP.stat().st_size
    if size != ZIP_BYTES or md5_file(ZIP) != ZIP_MD5:
        raise SystemExit(f"{ZIP}: tamanho/md5 não conferem com o figshare ({size} bytes)")
    return ZIP


# --------------------------------------------------------------------------- seleção
def select_rows(infos: list[Any]) -> list[dict[str, Any]]:
    """Um exame por paciente: o primeiro tempo, com os membros exigidos (ou marcado)."""
    exams: dict[int, dict[int, dict[str, Any]]] = {}
    splits: dict[int, str] = {}
    for info in infos:
        parsed = parse_member(info.filename)
        if not parsed:
            continue
        split, number, tp, kind = parsed
        exams.setdefault(number, {}).setdefault(tp, {})[kind] = info
        splits[number] = split
    rows = []
    for number in sorted(exams):
        first = min(exams[number])
        members = exams[number][first]
        row: dict[str, Any] = {
            "patient_id": patient_id(number),
            "split": splits[number],
            "timepoint": f"T{first}",
            "n_timepoints": len(exams[number]),
            "complete": all(k in members for k in REQUIRED),
        }
        for kind in REQUIRED:
            info = members.get(kind)
            key = kind.lower()
            row[f"{key}_member"] = info.filename if info else ""
            row[f"{key}_bytes"] = info.file_size if info else 0
            row[f"{key}_crc32"] = f"{info.CRC:08x}" if info else ""
        rows.append(row)
    return rows


def write_selection() -> Path:
    import zipfile

    with zipfile.ZipFile(ZIP) as z:
        rows = select_rows(z.infolist())
        EXTRACTED.mkdir(parents=True, exist_ok=True)
        for member in INFO_MEMBERS:
            z.extract(member, EXTRACTED)  # CRC-32 conferido pelo zipfile
        for row in rows:
            for kind in REQUIRED:
                member = row[f"{kind.lower()}_member"]
                target = EXTRACTED / member
                if member and not (
                    target.is_file() and target.stat().st_size == row[f"{kind.lower()}_bytes"]
                ):
                    z.extract(member, EXTRACTED)
    path = DATA / "selection.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _selection() -> list[dict[str, str]]:
    with (DATA / "selection.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def member_path(sel: dict[str, str], kind: str) -> Path:
    return EXTRACTED / sel[f"{kind.lower()}_member"]


# --------------------------------------------------------------------------- referência
def lesion_reference(
    mask: Any, mask_affine: Any, flair: tuple[Any, Any], t1: tuple[Any, Any]
) -> dict[str, Any]:
    """Volume (mL) e elegibilidade da máscara de referência.

    ``flair`` e ``t1`` são ``(shape, afim)`` das entradas, conferidos contra a máscara.
    """
    import numpy as np

    arr = np.asarray(mask)
    affine = np.asarray(mask_affine, dtype=np.float64)
    same_grid = all(
        tuple(shape) == arr.shape and np.allclose(np.asarray(aff), affine, atol=AFFINE_ATOL)
        for shape, aff in (flair, t1)
    )
    values = set(np.unique(arr).tolist())
    voxels = int(np.count_nonzero(arr))
    voxel_ml = float(abs(np.linalg.det(affine[:3, :3]))) / 1000.0
    if not same_grid:
        status = "geometry"
    elif not values <= {0, 1}:
        status = "nonbinary"
    else:
        status = "eligible"
    return {
        "status": status,
        "voxels": voxels,
        "volume_ml": voxels * voxel_ml,
        "empty": voxels == 0,
    }


def _clinical_volumes() -> dict[tuple[str, str], float]:
    """``(paciente, tempo) -> 'Lesion Volume'`` da tabela clínica (unidade não declarada)."""
    path = EXTRACTED / INFO_MEMBERS[0]
    out: dict[tuple[str, str], float] = {}
    with path.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            raw = (row.get("Lesion Volume") or "").strip().replace(",", ".")
            if raw:
                out[(row["Patient"].strip(), row["Timepoint"].strip())] = float(raw)
    return out


def reference() -> Path:
    import nibabel as nib
    import numpy as np

    from radiologyai.analysis.adapters.mr_lstai import looks_skull_stripped
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.types import Modality

    rows = []
    for sel in _selection():
        row: dict[str, Any] = {k: sel[k] for k in ("patient_id", "split", "timepoint")}
        if sel["complete"] != "True":
            rows.append({**row, "status": "incomplete"})
            continue
        heads = {k: nib.load(str(member_path(sel, k))) for k in REQUIRED}
        ref = lesion_reference(
            heads["MASK"].dataobj,
            heads["MASK"].affine,
            (heads["FLAIR"].shape, heads["FLAIR"].affine),
            (heads["T1"].shape, heads["T1"].affine),
        )
        row.update(ref)
        for kind in ("FLAIR", "T1"):  # portão do produto, só sobre a entrada
            image = load_nifti(member_path(sel, kind), modality=Modality.MR)
            ok, nonzero_ml, _ = looks_skull_stripped(
                image,
                STRIPPED_MAX_ML,
                caudal_face_max_cm2=STRIPPED_CAUDAL_MAX_CM2,
                axis_min_abs_cos=STRIPPED_AXIS_MIN_COS,
            )
            row[f"stripped_gate_{kind.lower()}"] = ok
            row[f"nonzero_ml_{kind.lower()}"] = nonzero_ml
        rows.append(row)
    counts = {k: sum(r["status"] == k for r in rows) for k in STATUSES}
    eligible = [r for r in rows if r["status"] == "eligible"]
    empty = sum(r["empty"] for r in eligible)
    clinical = _clinical_volumes()
    ratios = [
        r["volume_ml"] * 1000.0 / clinical[(r["patient_id"], r["timepoint"])]
        for r in eligible
        if clinical.get((r["patient_id"], r["timepoint"]))
    ]
    nonzero = [r["nonzero_ml_flair"] for r in eligible]
    gate_fail = {k: sum(not r[f"stripped_gate_{k}"] for r in eligible) for k in ("flair", "t1")}
    summary = {
        "n_patients": len(rows),
        "counts": counts,
        "empty_masks_among_eligible": empty,
        "matches_plan": counts == PLAN_COUNTS and empty == PLAN_EMPTY_MASKS,
        "eligible_by_split": {s: sum(r["split"] == s for r in eligible) for s in ("train", "test")},
        "stripped_gate_fail": gate_fail,
        "stripped_gate_fail_matches_plan": gate_fail == PLAN_GATE_FAIL,
        "stripped_gate_fail_either": sum(
            not (r["stripped_gate_flair"] and r["stripped_gate_t1"]) for r in eligible
        ),
        "flair_nonzero_ml_range": [min(nonzero), max(nonzero)] if nonzero else None,
        "clinical_table_rows_matched": len(ratios),
        "clinical_table_ratio_mm3_median": float(np.median(ratios)) if ratios else None,
        "clinical_table_within_1pct": sum(abs(x - 1.0) <= 0.01 for x in ratios),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "reference.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return path


def _reference() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((OUT / "reference.json").read_text(encoding="utf-8"))
    return data


# --------------------------------------------------------------------------- predição
def clinical_ages(path: Path) -> dict[tuple[str, str], float]:
    """Idade por (paciente, exame) de ``info_dataset/clinical_data.csv`` (``;``, vírgula decimal).

    Emenda de 02/01/2027, antes de qualquer predição: o manifesto do lst-ai exige idade
    adulta (``adult_only``) e NIfTI não traz idade, então sem isto todo caso se absteria por
    ``unvalidated_population``. Exame sem idade na tabela segue sem idade e se abstém.
    """
    import csv

    ages: dict[tuple[str, str], float] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for rec in csv.DictReader(fh, delimiter=";"):
            raw = (rec.get("Age") or "").strip().replace(",", ".")
            try:
                ages[(str(rec["Patient"]).strip(), str(rec["Timepoint"]).strip())] = float(raw)
            except ValueError:
                continue
    return ages


def predict_one(
    case: str, flair_path: Path, t1_path: Path, model: Any, age_years: float | None = None
) -> dict[str, Any]:
    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.types import Modality
    from radiologyai.catalog.schema import ExamType

    t0 = time.monotonic()
    try:
        t1 = load_nifti(t1_path, modality=Modality.MR, patient_age_years=age_years)
        flair = load_nifti(flair_path, modality=Modality.MR, patient_age_years=age_years)
    except Exception as exc:  # noqa: BLE001 - recusa do carregador: abstenção
        return {"case_id": case, "stage": "loader", "error": f"{type(exc).__name__}: {exc}"}
    inputs = ModelInputs(
        images=(t1, flair), exam_type=ExamType.MR_BRAIN, roles={"t1": 0, "flair": 1}
    )
    row: dict[str, Any] = {
        "case_id": case,
        "input_sha256_t1": t1.sha256,
        "input_sha256_flair": flair.sha256,
    }
    qa = model.applicability(inputs)
    if not qa.applicable:
        row["abstention"] = ",".join(r.value for r in qa.reasons)
        return row
    out = model.predict(inputs)
    m = {x.key: x for x in out.measurements}[MEASUREMENT]
    row[MEASUREMENT] = m.value
    row["abstention"] = None if m.abstention is None else str(m.abstention)
    row["note"] = m.note
    row["warnings"] = " | ".join(out.warnings)
    row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def pending(cases: list[str], rows_dir: Path) -> list[str]:
    return [c for c in cases if not (rows_dir / f"{c}.json").is_file()]


def predict(only: list[str], weights_dir: Path) -> None:
    from radiologyai.analysis.registry import Registry
    from radiologyai.config.settings import Settings

    ref = _reference()
    if not ref["summary"]["matches_plan"]:
        raise SystemExit(f"contagem {ref['summary']['counts']} difere do plano; emende antes")
    registry = Registry(weights_dir=weights_dir, settings=Settings(weights_dir=weights_dir))
    if registry.manifest(MODEL_ID).status != "available":
        raise SystemExit(
            f"{MODEL_ID} ainda não está available no manifesto; a predição só roda pelo "
            "registro do produto depois da execução ponta a ponta fora do MSLesSeg"
        )
    eligible = [r["patient_id"] for r in ref["rows"] if r["status"] == "eligible"]
    if only:
        eligible = [c for c in eligible if c in set(only)]
    sel = {s["patient_id"]: s for s in _selection()}
    rows_dir = OUT / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    ages = clinical_ages(EXTRACTED / "MSLesSeg Dataset" / "info_dataset" / "clinical_data.csv")
    try:
        model = registry.load(MODEL_ID)
        for case in pending(eligible, rows_dir):
            try:
                row = predict_one(
                    case,
                    member_path(sel[case], "FLAIR"),
                    member_path(sel[case], "T1"),
                    model,
                    ages.get((case, sel[case]["timepoint"])),
                )
            except BaseException as exc:  # noqa: BLE001 - registrado como erro do caso
                if isinstance(exc, KeyboardInterrupt):
                    raise
                row = {"case_id": case, "stage": "run", "error": f"{type(exc).__name__}: {exc}"}
            (rows_dir / f"{case}.json").write_text(
                json.dumps(row, indent=1, default=str), encoding="utf-8"
            )
            print(json.dumps({k: row.get(k) for k in ("case_id", "stage", "error")}), flush=True)
    finally:
        registry.unload_all()


# --------------------------------------------------------------------------- evidência
def evidence_frame(ref_rows: list[dict[str, Any]], pred_rows: dict[str, dict[str, Any]]) -> Any:
    """Uma linha por paciente elegível; sem linha, erro ou abstenção => ``y_pred`` NaN."""
    import math

    import pandas as pd

    out = []
    for r in ref_rows:
        if r["status"] != "eligible":
            continue
        p = pred_rows.get(r["patient_id"], {})
        value = p.get(MEASUREMENT)
        ok = value is not None and not p.get("error") and not p.get("abstention")
        out.append(
            {
                "patient_id": r["patient_id"],
                "split": r["split"],
                "timepoint": r["timepoint"],
                "y_true": r["volume_ml"],
                "y_pred": float(value) if ok else math.nan,
                "abstention": (
                    p.get("abstention") or p.get("error") or (None if ok else "sem linha")
                ),
                "reference_empty": r["empty"],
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
    print(f"{len(frame)} pacientes; sem medida do produto: {int(frame['y_pred'].isna().sum())}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("download", "select", "reference", "evidence"):
        sub.add_parser(name)
    p = sub.add_parser("predict")
    p.add_argument("--weights-dir", type=Path, default=WEIGHTS)
    p.add_argument("--one", action="append", default=[])
    args = parser.parse_args()
    if args.cmd == "download":
        print(download())
    elif args.cmd == "select":
        print(write_selection())
    elif args.cmd == "reference":
        print(reference())
    elif args.cmd == "predict":
        predict(args.one, args.weights_dir)
    elif args.cmd == "evidence":
        print(evidence())
    return 0


if __name__ == "__main__":
    sys.exit(main())
