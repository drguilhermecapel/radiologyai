#!/usr/bin/env python3
"""CBIS-DDSM: seleção pré-especificada, download e predição do ``monai-breast-density``.

Subcomandos
-----------
``select``
    Grava ``selection.csv`` (ordem determinística, sem gerador aleatório) a
    partir dos quatro CSVs de casos do CBIS-DDSM e do catálogo de séries do
    NBIA (``cbis_series.json``). Imprime só as contagens do PADRÃO DE
    REFERÊNCIA (nenhuma predição é lida).
``download``
    Baixa a série "full mammogram images" de cada imagem selecionada pelo
    endpoint público ``getImage`` do NBIA/TCIA (CBIS-DDSM, CC BY 3.0, DOI
    10.7937/K9/TCIA.2016.7O02S9CY) para ``<dest>/<sujeito>/``. Retomável.
``predict``
    Roda o adaptador REAL ``monai-breast-density`` (pesos conferidos pelo
    registro) em cada imagem e grava as quatro sigmoides A-D. Não lê o rótulo.
    Retomável por JSONL de progresso; o parquet é reescrito a partir dele.
``evidence``
    Junta predições e rótulos de referência em ``evidence.parquet`` (formato da
    fábrica: ``image_id, patient_id, sex, view, y_true__dense, y_score__dense``).
    Não calcula nenhuma métrica.

Regras PRÉ-ESPECIFICADAS (``evidence/measured/plan.yaml``, item
``monai-breast-density@cbis-ddsm``, escritas antes de qualquer predição):

* Imagem = (``patient_id``, mama, incidência) na união dos quatro CSVs; só
  incidência **CC**; ``breast density`` em 1-4 e igual em todas as linhas da
  imagem (imagem com valores conflitantes é excluída).
* Uma imagem por paciente: a mama elegível de menor
  sha256(``SALT|pid|lado``). Pacientes em ordem sha256(``SALT|pid``); os
  primeiros ``N`` (300). Sem estratificação.
* Série: "full mammogram images" do sujeito TCIA
  ``{Calc|Mass}-{Training|Test}_{pid}_{LADO}_CC`` (o menor id se houver mais de um).
* Rótulo: ``y_true = 1`` se densidade 3-4 (ACR C/D, mama densa), ``0`` se 1-2.
* Escore: ``(sC + sD) / (sA + sB + sC + sD)`` com as sigmoides por classe.
* Portão: o manifesto exige adulto (``adult_only``) e o CBIS não tem idade; só a
  recusa por idade AUSENTE é dispensada (``adult_gate_waived``), ver
  :func:`age_gate_only`. Qualquer outra recusa fica registrada e impede o
  ``evidence``.

O DICOM do CBIS não traz ``ViewPosition``: a incidência vem do CSV (e é
conferida contra ``PatientOrientation``); a lateralidade do DICOM é conferida
contra o CSV (sem tag de lateralidade no DICOM, vale o CSV:
``laterality_source``). Rode a predição sob a trava::

    nice -n 10 /root/medai-cache/bin/heavy .venv/bin/python \\
        scripts/predict_mg_cbis_density.py predict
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
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

NBIA_GET_IMAGE = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage"
SALT = "medai-cbis-density-v1"
N_PATIENTS = 300
VIEW = "CC"
MODEL_ID = "monai-breast-density"
CLASSES = ("A", "B", "C", "D")
CASE_CSVS = (
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv",
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
)
FULL_SERIES = "full mammogram images"
DEFAULT_META = Path("/root/medai-cache/datasets/cbis-ddsm-meta")
DEFAULT_SERIES = Path("/root/medai-cache/spikes/mammo/meta/cbis_series.json")
DEFAULT_DEST = Path("/root/medai-cache/datasets/cbis-ddsm-density")
DEFAULT_OUT = Path("/root/medai-cache/eval-preds/monai-breast-density/cbis-ddsm")
DEFAULT_WEIGHTS = Path("/root/medai-cache/weights/registry")
SELECTION_FIELDS = (
    "rank",
    "patient_id",
    "side",
    "view",
    "density",
    "y_true",
    "subject",
    "series_uid",
    "file_size",
)


def _h(*parts: str) -> str:
    return hashlib.sha256("|".join((SALT, *parts)).encode("utf-8")).hexdigest()


def _density(raw: str) -> int | None:
    try:
        value = int(str(raw).strip())
    except ValueError:
        return None
    return value if value in (1, 2, 3, 4) else None


def read_cases(meta_dir: Path) -> list[dict[str, str]]:
    """Linhas dos quatro CSVs, com as colunas usadas normalizadas.

    ``breast density`` (calcificações) e ``breast_density`` (massas) viram
    ``density``; ``subject`` é o primeiro componente de ``image file path``.
    """
    rows: list[dict[str, str]] = []
    for name in CASE_CSVS:
        with (meta_dir / name).open(newline="", encoding="utf-8") as fh:
            for rec in csv.DictReader(fh):
                density = rec.get("breast_density", rec.get("breast density"))
                if density is None:
                    raise ValueError(f"{name}: coluna de densidade ausente")
                rows.append(
                    {
                        "patient_id": rec["patient_id"].strip(),
                        "side": rec["left or right breast"].strip().upper(),
                        "view": rec["image view"].strip().upper(),
                        "density": density,
                        "subject": rec["image file path"].strip().split("/")[0],
                    }
                )
    return rows


def select(
    cases: list[dict[str, str]], series: list[dict[str, Any]], n: int = N_PATIENTS
) -> list[dict[str, Any]]:
    """Seleção pré-especificada (ver módulo). Determinística; prefixos estáveis."""
    full = {s["PatientID"]: s for s in series if s.get("SeriesDescription") == FULL_SERIES}
    images: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in cases:
        key = (rec["patient_id"], rec["side"], rec["view"])
        img = images.setdefault(key, {"densities": set(), "subjects": set()})
        img["densities"].add(_density(rec["density"]))
        img["subjects"].add(rec["subject"])
    eligible: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for (pid, side, view), img in images.items():
        if view != VIEW or side not in ("LEFT", "RIGHT"):
            continue
        dens = img["densities"]
        if len(dens) != 1 or None in dens:
            continue
        subjects = sorted(s for s in img["subjects"] if s in full)
        if not subjects:
            continue
        density = next(iter(dens))
        eligible.setdefault(pid, []).append((side, {"density": density, "subject": subjects[0]}))
    chosen: list[dict[str, Any]] = []
    for pid in sorted(eligible, key=lambda p: _h(p)):
        side, info = min(eligible[pid], key=lambda item: _h(pid, item[0]))
        s = full[info["subject"]]
        chosen.append(
            {
                "patient_id": pid,
                "side": side,
                "view": VIEW,
                "density": info["density"],
                "y_true": int(info["density"] >= 3),
                "subject": info["subject"],
                "series_uid": s["SeriesInstanceUID"],
                "file_size": int(s.get("FileSize", 0)),
            }
        )
        if len(chosen) >= n:
            break
    for rank, row in enumerate(chosen):
        row["rank"] = rank
    return chosen


def read_selection(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows: list[dict[str, Any]] = list(csv.DictReader(fh))
    for row in rows:
        for key in ("rank", "density", "y_true", "file_size"):
            row[key] = int(row[key])
    return rows


def cmd_select(args: argparse.Namespace) -> int:
    series = json.loads(args.series.read_text(encoding="utf-8"))
    chosen = select(read_cases(args.meta), series, args.n)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "selection.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SELECTION_FIELDS)
        writer.writeheader()
        for row in chosen:
            writer.writerow({k: row[k] for k in SELECTION_FIELDS})
    meta = {
        "salt": SALT,
        "n_requested": args.n,
        "n_selected": len(chosen),
        "view": VIEW,
        "case_csvs_sha256": {
            name: hashlib.sha256((args.meta / name).read_bytes()).hexdigest() for name in CASE_CSVS
        },
        "series_json_sha256": hashlib.sha256(args.series.read_bytes()).hexdigest(),
    }
    (out / "selection.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    counts = Counter(row["density"] for row in chosen)
    dense = sum(row["y_true"] for row in chosen)
    total_mb = sum(row["file_size"] for row in chosen) / 1e6
    print(
        f"{len(chosen)} imagens / {len({r['patient_id'] for r in chosen})} pacientes -> {dst}\n"
        f"referência: densidade {dict(sorted(counts.items()))}; "
        f"densa(3-4)={dense} não densa(1-2)={len(chosen) - dense}; ~{total_mb:.0f} MB",
        flush=True,
    )
    return 0


# --------------------------------------------------------------------------- download
def _complete(dest: Path, row: dict[str, Any]) -> bool:
    return len(list((dest / row["subject"]).glob("*.dcm"))) == 1


def _fetch(row: dict[str, Any], dest: Path, retries: int = 4) -> str:
    import httpx

    if _complete(dest, row):
        return "já presente"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with httpx.Client(timeout=httpx.Timeout(600.0), follow_redirects=True) as client:
                resp = client.get(NBIA_GET_IMAGE, params={"SeriesInstanceUID": row["series_uid"]})
                resp.raise_for_status()
                payload = resp.content
            break
        except httpx.HTTPError as exc:
            last = exc
            time.sleep(5.0 * (attempt + 1))
    else:
        raise RuntimeError(f"{row['subject']}: download falhou: {last}")
    tmp = dest / f".tmp-{row['subject']}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for info in zf.infolist():
            name = info.filename
            if "/" in name or "\\" in name or name.startswith(".") or info.is_dir():
                raise RuntimeError(f"{row['subject']}: membro suspeito no zip: {name!r}")
            if not (name.endswith(".dcm") or name == "LICENSE"):
                raise RuntimeError(f"{row['subject']}: membro inesperado no zip: {name!r}")
            (tmp / name).write_bytes(zf.read(info))
    got = len(list(tmp.glob("*.dcm")))
    if got != 1:
        shutil.rmtree(tmp)
        raise RuntimeError(f"{row['subject']}: {got} DICOM, esperado 1")
    final = dest / row["subject"]
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return "1 imagem"


def cmd_download(args: argparse.Namespace) -> int:
    rows = read_selection(args.out / "selection.csv")
    if args.limit:
        rows = rows[: args.limit]
    dest: Path = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_fetch, row, dest): row for row in rows}
        for i, (future, row) in enumerate(futures.items(), start=1):
            try:
                status = future.result()
            except Exception as exc:  # noqa: BLE001 - relatado; o download é retomável
                failures += 1
                status = f"FALHA: {exc}"
            print(f"[{i}/{len(rows)}] {row['subject']}: {status}", flush=True)
    print(f"concluído; falhas: {failures}", flush=True)
    return 1 if failures else 0


# --------------------------------------------------------------------------- predict
def dense_score(scores: dict[str, float]) -> float:
    """Escore pré-especificado: fração normalizada das sigmoides nas classes C e D."""
    total = sum(float(scores[c]) for c in CLASSES)
    if not total > 0.0:
        raise ValueError(f"soma das sigmoides não positiva: {scores}")
    return (float(scores["C"]) + float(scores["D"])) / total


def age_gate_only(checks: Any) -> bool:
    """True se a ÚNICA verificação reprovada do portão é ``adult[*]`` por idade AUSENTE.

    O CBIS-DDSM não traz idade (nem no CSV nem no DICOM); o portão ``adult_only`` do
    manifesto recusa por "população não verificável". Pré-especificado: só essa
    recusa é dispensada (registrada em ``adult_gate_waived``); qualquer outra
    verificação reprovada mantém a imagem como não aplicável. Nenhuma idade é inventada.
    """
    failed = [c for c in checks if not c.passed]
    return bool(failed) and all(c.name.startswith("adult[") and c.value is None for c in failed)


def _load_progress(progress: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # última linha truncada por reinício do contêiner
                done[rec["image_id"]] = rec
    return done


def cmd_predict(args: argparse.Namespace) -> int:
    import pandas as pd
    import pydicom

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.registry import Registry
    from radiologyai.catalog.schema import ExamType
    from radiologyai.modalities.mg.loader import load_mammogram

    rows = read_selection(args.out / "selection.csv")
    if args.limit:
        rows = rows[: args.limit]
    registry = Registry(weights_dir=args.weights_dir)
    adapter = registry.load(MODEL_ID)
    out: Path = args.out
    progress = out / "predictions.progress.jsonl"
    done = _load_progress(progress)
    t_start = time.monotonic()
    n_new = n_missing = 0
    with progress.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(rows, start=1):
            image_id = row["subject"]
            if image_id in done:
                continue
            files = sorted((args.dest / image_id).glob("*.dcm"))
            if len(files) != 1:
                n_missing += 1
                continue
            side = "L" if row["side"] == "LEFT" else "R"
            ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
            orient = str(getattr(ds, "PatientOrientation", "") or "").replace(" ", "").upper()
            if orient and orient != VIEW:
                raise RuntimeError(f"{image_id}: PatientOrientation {orient!r} != {VIEW}")
            image = load_mammogram(files[0], view_position=VIEW)
            laterality_source = "dicom"
            if image.meta.laterality is None:
                # 20 das 300 séries não têm Laterality nem ImageLaterality: vale o CSV.
                image = load_mammogram(files[0], view_position=VIEW, laterality=side)
                laterality_source = "csv"
            if image.meta.laterality != side:
                raise RuntimeError(f"{image_id}: lateralidade {image.meta.laterality} != {side}")
            role = f"{side}-{VIEW}"
            inputs = ModelInputs(images=(image,), exam_type=ExamType.MG, roles={role: 0})
            qa = adapter.applicability(inputs)
            waived = age_gate_only(qa.checks) if not qa.applicable else False
            t0 = time.monotonic()
            rec: dict[str, Any] = {
                "image_id": image_id,
                "patient_id": row["patient_id"],
                "laterality": side,
                "view": VIEW,
                "applicable": bool(qa.applicable or waived),
                "adult_gate_waived": waived,
                "laterality_source": laterality_source,
            }
            if qa.applicable or waived:
                pred = adapter.predict(inputs)
                scores = pred.class_scores["density"]
                rec.update({f"s_{c}": float(scores[c]) for c in CLASSES})
            else:
                rec["qa_reasons"] = [str(r) for r in qa.reasons]
            rec["seconds"] = round(time.monotonic() - t0, 3)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[image_id] = rec
            n_new += 1
            if n_new % 10 == 0:
                print(f"[{i}/{len(rows)}] {n_new} novas, {len(done)} no total", flush=True)
    frame = pd.DataFrame(sorted(done.values(), key=lambda r: r["image_id"]))
    frame.to_parquet(out / "predictions.parquet", index=False)
    meta = {
        "model_id": MODEL_ID,
        "weights_sha256": dict(registry.manifest(MODEL_ID).weights[0].model_dump())["sha256"],
        "dataset": "CBIS-DDSM (TCIA, CC BY 3.0, doi:10.7937/K9/TCIA.2016.7O02S9CY)",
        "selection": str(out / "selection.csv"),
        "unit": "uma imagem CC por paciente",
        "n_images": len(frame),
        "view_source": "CSV do CBIS (DICOM sem ViewPosition); conferido com PatientOrientation",
    }
    (out / "predictions.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    elapsed = time.monotonic() - t_start
    print(
        f"{n_new} imagens novas em {elapsed:.0f}s; total {len(frame)}; sem dados {n_missing}",
        flush=True,
    )
    return 0


# --------------------------------------------------------------------------- evidence
def build_evidence(
    selection: list[dict[str, Any]], preds: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Linhas da fábrica. Imagem sem predição aplicável -> erro (nenhuma some em silêncio)."""
    by_id = {p["image_id"]: p for p in preds}
    missing = [r["subject"] for r in selection if r["subject"] not in by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} imagens selecionadas sem predição: {missing[:5]}")
    refused = [r["subject"] for r in selection if not by_id[r["subject"]].get("applicable")]
    if refused:
        raise RuntimeError(f"{len(refused)} imagens recusadas pelo portão: {refused[:5]}")
    out = []
    for row in selection:
        p = by_id[row["subject"]]
        out.append(
            {
                "image_id": row["subject"],
                "patient_id": row["patient_id"],
                "sex": "F",
                "view": row["view"],
                "y_true__dense": int(row["y_true"]),
                "y_score__dense": dense_score({c: p[f"s_{c}"] for c in CLASSES}),
            }
        )
    return out


def cmd_evidence(args: argparse.Namespace) -> int:
    import pandas as pd

    selection = read_selection(args.out / "selection.csv")
    preds = pd.read_parquet(args.out / "predictions.parquet").to_dict(orient="records")
    frame = pd.DataFrame(build_evidence(selection, preds))
    dst = args.out / "evidence.parquet"
    frame.to_parquet(dst, index=False)
    print(f"{len(frame)} imagens de {frame['patient_id'].nunique()} pacientes -> {dst}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    se = sub.add_parser("select", help="grava selection.csv (determinística)")
    se.add_argument("--meta", type=Path, default=DEFAULT_META)
    se.add_argument("--series", type=Path, default=DEFAULT_SERIES)
    se.add_argument("--n", type=int, default=N_PATIENTS)
    dl = sub.add_parser("download", help="baixa as séries selecionadas do NBIA (retomável)")
    dl.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    dl.add_argument("--workers", type=int, default=3)
    dl.add_argument("--limit", type=int, default=0)
    pr = sub.add_parser("predict", help="roda monai-breast-density por imagem (retomável)")
    pr.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    pr.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    pr.add_argument("--limit", type=int, default=0)
    ev = sub.add_parser("evidence", help="grava evidence.parquet para a fábrica")
    for p in (se, dl, pr, ev):
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    handlers = {
        "select": cmd_select,
        "download": cmd_download,
        "predict": cmd_predict,
        "evidence": cmd_evidence,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
