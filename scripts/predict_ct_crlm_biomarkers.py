#!/usr/bin/env python3
"""Atenuação hepática em fase portal do ``ct-biomarkers`` no CRLM: referência, predição, linhagem.

Conjunto: coleção TCIA ``Colorectal-Liver-Metastases`` (Simpson et al. 2024, *Scientific
Data*, doi:10.1038/s41597-024-02981-2; doi da coleção 10.7937/QXK2-QG03; CC BY 4.0), os
mesmos 197 pacientes, a mesma TC e o mesmo DICOM SEG já baixados para os itens de lesão
hepática (``scripts/predict_ct_crlm.py select`` e ``download``). Todas as TC são portais
pré-operatórias (GE LightSpeed 16/VCT, atraso de 80 s, declarado no artigo de dados).

Subcomandos
-----------
``reference``   só o PADRÃO DE REFERÊNCIA: HU médio do parênquima hepático de referência
                (segmento ``Liver`` do SEG menos os segmentos ``Tumor_N``) erodido 5 mm, na grade
                da TC do produto. Grava ``reference.json`` e as projeções de linhagem (fora do
                git). Imprime só contagens.
``predict``     para cada caso elegível: ``totalseg-total-3mm`` e ``ct-biomarkers`` pelo registro
                do produto, com a fase portal declarada pelo artigo de dados. Retomável.
``lineage``     cada TC elegível contra as 1939 TC do TotalSegmentator v3 (critério do
                PleThora/KiTS23/AMOS; projeções do TS v3 reaproveitadas do cache do KiTS23).
``evidence``    ``evidence.parquet`` com ``y_true`` e ``y_pred``. Nenhuma métrica é calculada aqui.

Regras PRÉ-ESPECIFICADAS (02/01/2027, antes de qualquer predição do ``ct-biomarkers`` no CRLM)
--------------------------------------------------------------------------------------------
* Medida: ``liver_attenuation_portal_venous_hu`` (HU médio do fígado do mapa ``total`` erodido
  5 mm). Fase: ``ImageMeta.contrast_phase = "portal_venous"`` em todos os casos, pela
  declaração do artigo de dados (fato documentado por humanos, como a fase "sem contraste" do
  LNDb em ``predict_ct_lndb.py``); o cabeçalho não é lido para decidir a fase.
* ``y_true`` = HU médio da TC no parênquima de referência erodido 5 mm (``erode_mm`` do produto,
  mesmo espaçamento), parênquima = segmento rotulado ``Liver`` (SNOMED 10200004; o segmento
  ``Liver Remnant``, mesmo código, fica fora) menos a união dos segmentos de tumor
  (SNOMED 4147007). A erosão também afasta 5 mm das margens dos tumores: é o construto clínico
  (atenuação do parênquima), não a máscara do produto.
* População: os 197 pacientes cuja TC o carregador do produto lê, com segmento ``Liver`` não
  vazio e núcleo de referência >= 10 mL (a mesma regra de engenharia que o produto aplica ao
  seu núcleo). Fígado encostando no limite craniocaudal não exclui (o produto não se abstém
  por isso); a contagem fica descritiva. Unidade = paciente. Contagem pela referência, sem
  modelo: 197 elegíveis (nenhum parênquima vazio, nenhum núcleo < 10 mL, nenhuma TC recusada);
  10 abaixo de 80 HU, 7 entre 80 e 90 HU e 180 >= 90 HU; 28 com fígado encostando no limite
  craniocaudal; o segmento ``Liver`` contém a maior parte dos voxels de tumor nos 197.
* Abstenção, erro ou recusa do carregador ou da aplicabilidade = NaN no ``y_pred`` (conta no
  denominador; o protocolo 2026-11-v1 não tolera abstenção).
* Secundária descritiva, sem julgamento: concordância da decisão nos limiares do manifesto
  (80 e 90 HU, Pickhardt 2024) entre referência e produto.
* Linhagem: qualquer TC elegível com min(NCC coronal, NCC sagital) >= 0,6 contra alguma das
  1939 TC do TotalSegmentator v3 torna o vazamento do item conhecido (teto C).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import predict_ct_crlm as crlm  # noqa: E402 - seleção, download e conversão do SEG

OUT = Path("/root/medai-cache/eval-preds/ct-biomarkers/crlm")
WEIGHTS = Path("/root/medai-cache/weights/registry")
MODEL_ID = "ct-biomarkers"
UPSTREAM_ID = "totalseg-total-3mm"
MEASUREMENT = "liver_attenuation_portal_venous_hu"
PHASE = "portal_venous"  # declarado no artigo de dados para as 197 TC
LIVER_LABEL = "Liver"
LIVER_CODE = "10200004"  # SNOMED CT "Liver" (também usado por "Liver Remnant")
EROSION_MM = 5.0  # igual ao produto (_core_mean(ctx, "liver", 5.0))
CORE_MIN_ML = 10.0  # igual ao produto (_LIVER_CORE_MIN_ML)
THRESHOLDS_HU = (80.0, 90.0)  # pontos de operação do manifesto (descritivos aqui)
# contagem só da referência, 02/01/2027, antes de qualquer predição do ct-biomarkers
PLAN_COUNTS = {"eligible": 197, "empty": 0, "small_core": 0, "load_error": 0}


# --------------------------------------------------------------------------- referência
def liver_segments(ds: Any) -> set[int]:
    """Números dos segmentos rotulados exatamente ``Liver`` com código SNOMED do fígado."""
    return {
        int(s.SegmentNumber)
        for s in ds.SegmentSequence
        if str(getattr(s, "SegmentLabel", "")).strip() == LIVER_LABEL
        and s.SegmentedPropertyTypeCodeSequence[0].CodeValue == LIVER_CODE
    }


def tumor_segments(ds: Any) -> set[int]:
    return {
        int(s.SegmentNumber)
        for s in ds.SegmentSequence
        if s.SegmentedPropertyTypeCodeSequence[0].CodeValue == crlm.TUMOR_CODE
    }


def _bbox_crop(mask: Any) -> tuple[slice, ...]:
    """Caixa da máscara com 1 voxel de folga, cortada nos limites do volume.

    A erosão por distância euclidiana no recorte é idêntica à do volume inteiro: fora da caixa
    só há fundo, e onde a caixa encosta no limite do volume não se acrescenta fundo (como no
    ``distance_transform_edt`` do volume inteiro).
    """
    import numpy as np

    out = []
    for axis in range(mask.ndim):
        other = tuple(a for a in range(mask.ndim) if a != axis)
        idx = np.flatnonzero(mask.any(axis=other))
        out.append(slice(max(int(idx[0]) - 1, 0), min(int(idx[-1]) + 2, mask.shape[axis])))
    return tuple(out)


def reference_case(
    hu: Any, liver: Any, tumor: Any, spacing_zyx: tuple[float, float, float]
) -> dict[str, Any]:
    """Linha de referência: status, HU médio do núcleo do parênquima e fatos descritivos."""
    import numpy as np

    from radiologyai.analysis.biomarkers.geometry import erode_mm, touches_border

    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0
    liver = np.asarray(liver, dtype=bool)
    tumor = np.asarray(tumor, dtype=bool)
    facts: dict[str, Any] = {
        "liver_ml": float(liver.sum()) * voxel_ml,
        "tumor_ml": float(tumor.sum()) * voxel_ml,
        "tumor_inside_liver_fraction": (
            float((tumor & liver).sum()) / float(tumor.sum()) if tumor.any() else None
        ),
        "liver_touches_craniocaudal_border": bool(liver.any() and touches_border(liver, (0,))),
    }
    parenchyma = liver & ~tumor
    if not parenchyma.any():
        return {"status": "empty", "y_true": None, "core_ml": 0.0, **facts}
    box = _bbox_crop(parenchyma)
    core = erode_mm(parenchyma[box], spacing_zyx, EROSION_MM)
    core_ml = float(core.sum()) * voxel_ml
    if core_ml < CORE_MIN_ML:
        return {"status": "small_core", "y_true": None, "core_ml": core_ml, **facts}
    y_true = float(np.asarray(hu)[box][core].astype(np.float64).mean())
    return {"status": "eligible", "y_true": y_true, "core_ml": core_ml, **facts}


def proj_path(pid: str) -> Path:
    return OUT / "proj" / f"{pid}.npz"


def cache_projection(pid: str, image: Any) -> Path:
    """Projeções da linhagem (mesmo caminho do CRLM/KiTS23) a partir da TC já carregada."""
    import numpy as np
    import predict_ct_kits23 as kits
    import predict_ct_plethora as shared

    target = proj_path(pid)
    target.parent.mkdir(parents=True, exist_ok=True)
    proj = kits.projection_with_control(shared._resample_iso(image))
    tmp = target.with_name(f".partial.{target.name}")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **proj)
    tmp.replace(target)
    return target


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Só contagens da referência (nenhuma predição)."""
    counts = {k: sum(r["status"] == k for r in rows) for k in PLAN_COUNTS}
    eligible = [r for r in rows if r["status"] == "eligible"]
    lo, hi = THRESHOLDS_HU
    return {
        "counts": counts,
        "matches_plan": counts == PLAN_COUNTS,
        "eligible_below_80": sum(r["y_true"] < lo for r in eligible),
        "eligible_80_to_90": sum(lo <= r["y_true"] < hi for r in eligible),
        "eligible_at_or_above_90": sum(r["y_true"] >= hi for r in eligible),
        "eligible_liver_touching_border": sum(
            bool(r["liver_touches_craniocaudal_border"]) for r in eligible
        ),
        "eligible_with_tumor_mostly_inside_liver_segment": sum(
            (r["tumor_inside_liver_fraction"] or 0.0) >= 0.5 for r in eligible
        ),
    }


def reference() -> Path:
    import pydicom

    rows: list[dict[str, Any]] = []
    for sel in crlm._selection():
        pid = sel["patient_id"]
        try:
            image = crlm._ct_hu(pid)
        except Exception as exc:  # noqa: BLE001 - recusa do carregador: fora da população
            rows.append({"patient_id": pid, "status": "load_error", "error": f"{exc}"[:200]})
            continue
        seg = sorted(crlm.seg_dir(pid).glob("*.dcm"))[0]
        ds = pydicom.dcmread(seg, stop_before_pixels=True)
        tumor_numbers = tumor_segments(ds)
        liver, _, _ = crlm.seg_segments_mask(seg, image, liver_segments, "fígado")
        if tumor_numbers:
            tumor, _, _ = crlm.seg_segments_mask(seg, image, tumor_segments, "tumor")
        else:
            import numpy as np

            tumor = np.zeros_like(liver)
        sz, sy, sx = (float(v) for v in image.spacing_mm)
        row = {"patient_id": pid, **reference_case(image.pixels, liver, tumor, (sz, sy, sx))}
        rows.append(row)
        if not proj_path(pid).is_file():
            try:  # aproveita a TC carregada para a linhagem; nunca afeta a referência
                cache_projection(pid, image)
            except Exception as exc:  # noqa: BLE001
                row["projection_error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps({"patient_id": pid, "status": row["status"]}), flush=True)
    summary = summarize(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "reference.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return path


def _reference() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((OUT / "reference.json").read_text(encoding="utf-8"))
    return data


# --------------------------------------------------------------------------- predição
def with_declared_phase(image: Any) -> Any:
    """A mesma imagem com a fase portal declarada pelo artigo de dados."""
    meta = image.meta.model_copy(update={"contrast_phase": PHASE})
    return dataclasses.replace(image, meta=meta)


def predict_one(pid: str, weights_dir: Path) -> dict[str, Any]:
    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.registry import Registry
    from radiologyai.catalog.schema import ExamType
    from radiologyai.config.settings import Settings

    t0 = time.monotonic()
    try:
        image = with_declared_phase(crlm._ct_hu(pid))
    except Exception as exc:  # noqa: BLE001 - recusa do carregador: abstenção
        return {"patient_id": pid, "stage": "loader", "error": f"{type(exc).__name__}: {exc}"}
    registry = Registry(weights_dir=weights_dir, settings=Settings(weights_dir=weights_dir))
    try:
        total = registry.load(UPSTREAM_ID)
        base = ModelInputs(images=(image,), exam_type=ExamType.CT_ABDOMEN)
        qa_total = total.applicability(base)
        row: dict[str, Any] = {
            "patient_id": pid,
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
        m = {x.key: x for x in out.measurements}[MEASUREMENT]
        row[MEASUREMENT] = m.value
        row["abstention"] = None if m.abstention is None else str(m.abstention)
        row["note"] = m.note
        row["warnings"] = " | ".join(out.warnings)
    finally:
        registry.unload_all()
    return row


def eligible_cases(ref_rows: list[dict[str, Any]]) -> list[str]:
    return [r["patient_id"] for r in ref_rows if r["status"] == "eligible"]


def predict(only: list[str], weights_dir: Path) -> None:
    ref = _reference()
    if not ref["summary"]["matches_plan"]:
        raise SystemExit(f"contagem {ref['summary']['counts']} difere do plano; emende antes")
    cases = eligible_cases(ref["rows"])
    if only:
        cases = [c for c in cases if c in set(only)]
    rows_dir = OUT / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    for pid in cases:
        target = rows_dir / f"{pid}.json"
        if target.is_file():
            continue
        try:
            row = predict_one(pid, weights_dir)
        except Exception as exc:  # noqa: BLE001 - registrado como erro do caso
            row = {"patient_id": pid, "stage": "run", "error": f"{type(exc).__name__}: {exc}"}
        target.write_text(json.dumps(row, indent=1, default=str), encoding="utf-8")
        print(json.dumps({k: row.get(k) for k in ("patient_id", "stage", "error")}), flush=True)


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
    rows = []
    for pid in eligible_cases(_reference()["rows"]):
        row: dict[str, Any] = {"patient_id": pid}
        if not proj_path(pid).is_file():
            row["error"] = "projeção ausente"
        else:
            z = np.load(proj_path(pid))
            row.update(kits.lineage_case({k: z[k] for k in z.files}, set()))
        rows.append(row)
    checked = [r for r in rows if "best_ncc" in r]
    result = {
        "train_source": kits.TS_ZIP_URL,
        "n_train_images": len(pool),
        "rule": f"min(NCC coronal, NCC sagital) em passa-alta >= {shared.LINEAGE_NCC_MATCH}",
        "n_cases": len(rows),
        "n_checked": len(checked),
        "n_errors": len(rows) - len(checked),
        "n_matches": sum(r["match"] for r in checked),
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

    lo, hi = THRESHOLDS_HU
    out = []
    for r in ref_rows:
        if r["status"] != "eligible":
            continue
        p = pred_rows.get(r["patient_id"], {})
        value = p.get(MEASUREMENT)
        ok = value is not None and not p.get("error") and not p.get("abstention")
        y_pred = float(value) if ok else math.nan
        out.append(
            {
                "patient_id": r["patient_id"],
                "y_true": r["y_true"],
                "y_pred": y_pred,
                "abstention": (
                    p.get("abstention") or p.get("error") or (None if ok else "sem linha")
                ),
                "ref_below_80": r["y_true"] < lo,
                "ref_below_90": r["y_true"] < hi,
                "pred_below_80": None if not ok else y_pred < lo,
                "pred_below_90": None if not ok else y_pred < hi,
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
    print(f"{len(frame)} casos; sem medida: {int(frame['y_pred'].isna().sum())}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("reference", "lineage", "evidence"):
        sub.add_parser(name)
    p = sub.add_parser("predict")
    p.add_argument("--weights-dir", type=Path, default=WEIGHTS)
    p.add_argument("--one", action="append", default=[])
    args = parser.parse_args()
    if args.cmd == "reference":
        print(reference())
    elif args.cmd == "predict":
        predict(args.one, args.weights_dir)
    elif args.cmd == "lineage":
        print(lineage())
    elif args.cmd == "evidence":
        print(evidence())
    return 0


if __name__ == "__main__":
    sys.exit(main())
