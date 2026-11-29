#!/usr/bin/env python3
"""CDD-CESM (baixa energia): seleção pré-especificada e predição do mammoscreen e do MONAI.

Subcomandos
-----------
``select``
    Lê ``Radiology-manual-annotations.xlsx`` (leitor XLSX só com a biblioteca padrão:
    ``openpyxl`` não é dependência do projeto) e grava ``selection.csv`` (uma linha por
    mama elegível) e ``selection.meta.json``. Imprime só contagens do PADRÃO DE
    REFERÊNCIA e das exclusões (nenhuma predição é lida).
``predict``
    Roda ``mammo-crop`` + ``mammoscreen`` (adaptadores reais, pesos conferidos pelo
    registro) em cada mama selecionada, com as duas incidências de baixa energia, e o
    ``monai-breast-density`` na incidência CC da mesma mama. Não lê rótulo. Retomável
    por JSONL de progresso; os parquets são reescritos a partir dele.
``evidence``
    Junta predições e rótulos em ``evidence.parquet`` (formato da fábrica), um por
    modelo. Não calcula nenhuma métrica.

Regras PRÉ-ESPECIFICADAS (itens ``*@cdd-cesm#*`` de ``evidence/measured/plan.yaml``,
escritas em 2026-11-29 antes de qualquer imagem baixada ou predição):

* Só imagens de baixa energia (``Type == DM``; arquivo ``P{n}_{L|R}_DM_{CC|MLO}``). O
  nome tem de bater exatamente com ``Patient_ID``/``Side``/``View`` da planilha; nomes
  fora do padrão (ex. ``P99_L_DM_MLO_2``, segunda MLO) não entram.
* Mama = (``Patient_ID``, ``Side``). Elegível se tem exatamente uma CC e uma MLO de baixa
  energia com nome canônico (entrada padrão do cartão do mammoscreen; incidência única
  tem desempenho reduzido segundo o cartão) e não aparece nas abas ``postoperative`` nem
  ``postneoajuvant chemotherapy`` (mama operada/reconstruída ou tumor tratado: anatomia
  fora do uso pretendido). Idade numérica >= 18 (portão ``adult_only``, idade da
  planilha). Arquivo de imagem ausente no pacote baixado: excluída e contada.
* Classe da mama = a mais grave entre TODAS as linhas da mama (DM e CESM) na coluna
  ``Pathology Classification/ Follow up``: Malignant > Benign > Normal.
  ``cancer``: 1 = Malignant, 0 = Benign ou Normal (desfecho primário).
  ``malignant_vs_benign``: 1 = Malignant, 0 = Benign, Normal fora (secundário, como CMMD).
* Densidade da mama = ACR das linhas DM da mama (A-D; ``_`` ou valores diferentes entre
  as incidências = ausente). ``dense``: 1 = C/D, 0 = A/B.
* Escores: câncer = ``malignancy_{lado}`` do mammoscreen (sigmoide média sobre CC+MLO e
  as 3 redes); densa (mammoscreen) = pC + pD da softmax ``density_{lado}``; densa (MONAI,
  só CC) = (sC + sD) / (sA + sB + sC + sD), como no item do CBIS-DDSM.
* Lateralidade e incidência: JPEG não tem cabeçalho DICOM (REQ-141/REQ-194 não se
  aplicam ao pixel nem a metadado de imagem inexistente): vêm do nome do arquivo
  (convenção do artigo, Sci Data 2022) conferido contra ``Side``/``View`` da planilha;
  divergência é erro. Nunca do pixel.
* Recusa do portão de aplicabilidade é registrada; ``evidence`` falha se alguma mama
  selecionada com imagem presente não tiver predição aplicável.

Rode a predição sob a trava::

    nice -n 10 /root/medai-cache/bin/heavy .venv/bin/python \\
        scripts/predict_mg_cddcesm.py predict
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

DEFAULT_XLSX = Path("/root/medai-cache/datasets/cdd-cesm/meta/Radiology-manual-annotations.xlsx")
DEFAULT_IMAGES = Path("/root/medai-cache/datasets/cdd-cesm/raw")
DEFAULT_OUT = Path("/root/medai-cache/eval-preds/_cdd-cesm")
DEFAULT_WEIGHTS = Path("/root/medai-cache/weights/registry")
PREDS_ROOT = Path("/root/medai-cache/eval-preds")
SCREEN_ID = "mammoscreen"
CROP_ID = "mammo-crop"
DENSITY_ID = "monai-breast-density"
CLASSES = ("A", "B", "C", "D")
VIEWS = ("CC", "MLO")
EXCLUDED_SHEETS = ("postoperative", "postneoajuvant chemotherapy")
RANK = {"normal": 0, "benign": 1, "malignant": 2}
NAME_RE = re.compile(r"P(\d+)_([LR])_DM_(CC|MLO)")
COL_PATHOLOGY = "Pathology Classification/ Follow up"
COL_DENSITY = "Breast density (ACR)"
SELECTION_FIELDS = (
    "breast_id",
    "patient_id",
    "side",
    "age",
    "cls",
    "cancer",
    "malignant_vs_benign",
    "density",
    "dense",
    "image_cc",
    "image_mlo",
)
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


# --------------------------------------------------------------------------- xlsx
def _col_index(ref: str) -> int:
    n = 0
    for ch in ref:
        if not ch.isalpha():
            break
        n = n * 26 + ord(ch.upper()) - 64
    return n - 1


def read_xlsx(path: Path) -> dict[str, list[dict[str, str]]]:
    """``{aba: [linha como dict cabeçalho -> texto]}`` (valores como texto, sem fórmulas)."""
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(f"{_NS}t")) for si in root]
        rels = ElementTree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): str(r.get("Target")) for r in rels}
        book = ElementTree.fromstring(zf.read("xl/workbook.xml"))
        out: dict[str, list[dict[str, str]]] = {}
        for sheet in book.iter(f"{_NS}sheet"):
            tgt = target[sheet.get(_REL)].lstrip("/")
            member = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
            rows: list[list[str]] = []
            for row in ElementTree.fromstring(zf.read(member)).iter(f"{_NS}row"):
                cells: dict[int, str] = {}
                for c in row.iter(f"{_NS}c"):
                    kind, v = c.get("t"), c.find(f"{_NS}v")
                    if kind == "inlineStr":
                        val = "".join(t.text or "" for t in c.iter(f"{_NS}t"))
                    elif v is None or v.text is None:
                        val = ""
                    elif kind == "s":
                        val = shared[int(v.text)]
                    else:
                        val = v.text
                    cells[_col_index(str(c.get("r")))] = val
                if cells:
                    rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
            if not rows:
                out[str(sheet.get("name"))] = []
                continue
            header = [h.strip() for h in rows[0]]
            out[str(sheet.get("name"))] = [
                {h: (r[i].strip() if i < len(r) else "") for i, h in enumerate(header) if h}
                for r in rows[1:]
            ]
    return out


# --------------------------------------------------------------------------- select
def _age(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value == value else None


def select(sheets: dict[str, list[dict[str, str]]]) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Seleção pré-especificada (ver módulo). Determinística, ordenada por ``breast_id``."""
    rows = sheets["all"]
    excluded_breasts = {
        (r["Patient_ID"], r["Side"]) for name in EXCLUDED_SHEETS for r in sheets.get(name, [])
    }
    classes: dict[tuple[str, str], int] = {}
    for r in rows:
        key = (r["Patient_ID"], r["Side"])
        cls = RANK.get(r[COL_PATHOLOGY].strip().lower())
        if cls is None:
            raise ValueError(f"classe desconhecida {r[COL_PATHOLOGY]!r} em {r['Image_name']}")
        classes[key] = max(classes.get(key, 0), cls)
    breasts: dict[tuple[str, str], dict[str, Any]] = {}
    reasons: Counter[str] = Counter()
    for r in rows:
        if r["Type"] != "DM":
            continue
        key = (r["Patient_ID"], r["Side"])
        b = breasts.setdefault(key, {"views": {}, "extra": 0, "densities": set(), "ages": set()})
        m = NAME_RE.fullmatch(r["Image_name"])
        if m is None:
            b["extra"] += 1
            continue
        if m.groups() != (r["Patient_ID"], r["Side"], r["View"]):
            raise ValueError(f"{r['Image_name']}: nome diverge de Patient_ID/Side/View")
        if r["View"] in b["views"]:
            raise ValueError(f"{r['Image_name']}: incidência canônica repetida")
        b["views"][r["View"]] = r["Image_name"]
        b["densities"].add(r[COL_DENSITY])
        b["ages"].add(r["Age"])
    chosen: list[dict[str, Any]] = []
    for (pid, side), b in sorted(breasts.items(), key=lambda kv: (int(kv[0][0]), kv[0][1])):
        if set(b["views"]) != set(VIEWS):
            reasons["sem CC e MLO canônicas"] += 1
            continue
        if (pid, side) in excluded_breasts:
            reasons["pós-operatória ou pós-neoadjuvante"] += 1
            continue
        age = _age(next(iter(b["ages"]))) if len(b["ages"]) == 1 else None
        if age is None or age < 18:
            reasons["idade ausente ou < 18"] += 1
            continue
        cls = classes[(pid, side)]
        dens = b["densities"]
        density = next(iter(dens)) if len(dens) == 1 and next(iter(dens)) in CLASSES else ""
        chosen.append(
            {
                "breast_id": f"P{pid}-{side}",
                "patient_id": f"P{pid}",
                "side": side,
                "age": age,
                "cls": ("normal", "benign", "malignant")[cls],
                "cancer": int(cls == 2),
                "malignant_vs_benign": {0: -1, 1: 0, 2: 1}[cls],
                "density": density,
                "dense": int(density in ("C", "D")) if density else -1,
                "image_cc": b["views"]["CC"],
                "image_mlo": b["views"]["MLO"],
            }
        )
    return chosen, reasons


def read_selection(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows: list[dict[str, Any]] = list(csv.DictReader(fh))
    for row in rows:
        row["age"] = float(row["age"])
        for key in ("cancer", "malignant_vs_benign", "dense"):
            row[key] = int(row[key])
    return rows


def cmd_select(args: argparse.Namespace) -> int:
    chosen, reasons = select(read_xlsx(args.xlsx))
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "selection.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SELECTION_FIELDS)
        writer.writeheader()
        for row in chosen:
            writer.writerow({k: row[k] for k in SELECTION_FIELDS})
    meta = {
        "xlsx": str(args.xlsx),
        "xlsx_sha256": hashlib.sha256(args.xlsx.read_bytes()).hexdigest(),
        "n_breasts": len(chosen),
        "n_patients": len({r["patient_id"] for r in chosen}),
        "excluded": dict(reasons),
    }
    (out / "selection.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    cls = Counter(r["cls"] for r in chosen)
    dens = Counter(r["density"] or "ausente" for r in chosen)
    pos = {r["patient_id"] for r in chosen if r["cancer"] == 1}
    neg = {r["patient_id"] for r in chosen if r["cancer"] == 0}
    print(
        f"{len(chosen)} mamas / {meta['n_patients']} pacientes -> {dst}\n"
        f"excluídas: {dict(reasons)}\n"
        f"referência: classe {dict(sorted(cls.items()))}; pacientes com mama maligna "
        f"{len(pos)}, com mama não maligna {len(neg)}\n"
        f"densidade {dict(sorted(dens.items()))}; densa {sum(r['dense'] == 1 for r in chosen)}"
        f" / não densa {sum(r['dense'] == 0 for r in chosen)} mamas",
        flush=True,
    )
    return 0


# --------------------------------------------------------------------------- images
def _norm(stem: str) -> str:
    return re.sub(r"\s+", "", stem).upper()


def index_images(root: Path) -> dict[str, Path]:
    """``{nome normalizado: arquivo}`` das JPEG de baixa energia sob ``root``.

    O auxiliar dos autores remove espaços dos nomes (``clean_images_names.py``): o nome é
    comparado sem espaços e em maiúsculas. Só nomes ``*_DM_*``. Nome repetido é erro.
    """
    found: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        key = _norm(p.stem)
        if "_DM_" not in key:
            continue
        if key in found:
            raise RuntimeError(f"imagem repetida: {found[key]} e {p}")
        found[key] = p
    return found


# --------------------------------------------------------------------------- predict
def dense_fraction(scores: dict[str, float]) -> float:
    """(sC + sD) / (sA + sB + sC + sD); para softmax, é pC + pD."""
    total = sum(float(scores[c]) for c in CLASSES)
    if not total > 0.0:
        raise ValueError(f"soma dos escores não positiva: {scores}")
    return (float(scores["C"]) + float(scores["D"])) / total


def _load_progress(progress: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # última linha truncada por reinício do contêiner
                done[rec["breast_id"]] = rec
    return done


def _load(path: Path, side: str, view: str, age: float) -> Any:
    from radiologyai.analysis.imaging import load_raster
    from radiologyai.analysis.types import Modality

    image = load_raster(
        path,
        modality=Modality.MG,
        laterality=side,
        view_position=view,
        patient_age_years=age,
        patient_sex="F",
    )
    if image.color:
        raise RuntimeError(f"{path}: imagem colorida")
    return image


def cmd_predict(args: argparse.Namespace) -> int:
    import pandas as pd

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.registry import Registry
    from radiologyai.catalog.schema import ExamType

    rows = read_selection(args.out / "selection.csv")
    if args.limit:
        rows = rows[: args.limit]
    images = index_images(args.images)
    registry = Registry(weights_dir=args.weights_dir)
    crop = registry.load(CROP_ID)
    screen = registry.load(SCREEN_ID)
    density = registry.load(DENSITY_ID)
    progress = args.out / "predictions.progress.jsonl"
    done = _load_progress(progress)
    t_start = time.monotonic()
    n_new = n_missing = 0
    with progress.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(rows, start=1):
            bid = row["breast_id"]
            if bid in done:
                continue
            paths = {v: images.get(_norm(row[f"image_{v.lower()}"])) for v in VIEWS}
            if any(p is None for p in paths.values()):
                n_missing += 1
                continue
            side = row["side"]
            sel = tuple(_load(paths[v], side, v, row["age"]) for v in VIEWS)  # type: ignore[arg-type]
            roles = {f"{side}-{v}": k for k, v in enumerate(VIEWS)}
            rec: dict[str, Any] = {
                "breast_id": bid,
                "patient_id": row["patient_id"],
                "laterality": side,
                "laterality_source": "nome do arquivo + planilha",
                "files": {v: paths[v].name for v in VIEWS},  # type: ignore[union-attr]
                "sha256": {v: im.sha256 for v, im in zip(VIEWS, sel, strict=True)},
            }
            t0 = time.monotonic()
            inputs = ModelInputs(images=sel, exam_type=ExamType.MG, roles=roles)
            qa = crop.applicability(inputs)
            rec["applicable"] = bool(qa.applicable)
            if qa.applicable:
                crop_out = crop.predict(inputs)
                inputs = ModelInputs(
                    images=sel, exam_type=ExamType.MG, roles=roles, upstream={CROP_ID: crop_out}
                )
                qa = screen.applicability(inputs)
                rec["applicable"] = bool(qa.applicable)
            if rec["applicable"]:
                pred = screen.predict(inputs)
                name = "left" if side == "L" else "right"
                score = [s.value for s in pred.scores if s.label == f"malignancy_{name}"]
                if len(score) != 1:
                    raise RuntimeError(f"{bid}: escore malignancy_{name} ausente")
                rec["malignancy"] = float(score[0])
                probs = pred.class_scores[f"density_{name}"]
                rec.update({f"p_{c}": float(probs[c]) for c in CLASSES})
                rec["crop_boxes"] = crop_out.extras.get("crop_boxes_by_role")
                rec["screen_warnings"] = list(pred.warnings)
            else:
                rec["qa_reasons"] = [str(r) for r in qa.reasons]
            cc = ModelInputs(images=(sel[0],), exam_type=ExamType.MG, roles={f"{side}-CC": 0})
            qd = density.applicability(cc)
            rec["density_applicable"] = bool(qd.applicable)
            if qd.applicable:
                dpred = density.predict(cc)
                rec.update({f"s_{c}": float(dpred.class_scores["density"][c]) for c in CLASSES})
            else:
                rec["density_qa_reasons"] = [str(r) for r in qd.reasons]
            rec["seconds"] = round(time.monotonic() - t0, 3)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[bid] = rec
            n_new += 1
            if n_new % 10 == 0:
                print(f"[{i}/{len(rows)}] {n_new} novas, {len(done)} no total", flush=True)
    frame = pd.DataFrame(sorted(done.values(), key=lambda r: r["breast_id"]))
    for col in ("files", "sha256", "crop_boxes"):
        if col in frame:
            frame[col] = frame[col].map(lambda v: json.dumps(v, sort_keys=True))
    frame.to_parquet(args.out / "predictions.parquet", index=False)
    meta = {
        "model_ids": [CROP_ID, SCREEN_ID, DENSITY_ID],
        "weights_sha256": {
            m: dict(registry.manifest(m).weights[0].model_dump())["sha256"]
            for m in (CROP_ID, SCREEN_ID, DENSITY_ID)
        },
        "dataset": "CDD-CESM (TCIA, CC BY 4.0, doi:10.7937/29kw-ae92), baixa energia (DM)",
        "selection": str(args.out / "selection.csv"),
        "images_root": str(args.images),
        "n_breasts": len(frame),
        "n_missing_images": n_missing,
    }
    (args.out / "predictions.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    elapsed = time.monotonic() - t_start
    print(
        f"{n_new} mamas novas em {elapsed:.0f}s; total {len(frame)}; sem imagem {n_missing}",
        flush=True,
    )
    return 0


# --------------------------------------------------------------------------- evidence
def build_evidence(
    selection: list[dict[str, Any]], preds: list[dict[str, Any]], missing_ok: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Linhas da fábrica (mammoscreen, MONAI). Mama sem predição aplicável -> erro.

    ``missing_ok``: mamas cuja imagem não está no pacote (excluídas pela regra fixa).
    """
    by_id = {p["breast_id"]: p for p in preds}
    absent = [r["breast_id"] for r in selection if r["breast_id"] not in by_id]
    unexplained = [b for b in absent if b not in missing_ok]
    if unexplained:
        raise RuntimeError(f"{len(unexplained)} mamas sem predição: {unexplained[:5]}")
    screen: list[dict[str, Any]] = []
    monai: list[dict[str, Any]] = []
    for row in selection:
        p = by_id.get(row["breast_id"])
        if p is None:
            continue
        if not p.get("applicable") or not p.get("density_applicable"):
            raise RuntimeError(f"{row['breast_id']}: recusada pelo portão")
        base = {
            "image_id": row["breast_id"],  # unidade de análise = mama
            "patient_id": row["patient_id"],  # bootstrap agrupado por paciente
            "sex": "F",
            "age": float(row["age"]),
        }
        screen.append(
            {
                **base,
                "view": "CC+MLO",
                "y_true__cancer": int(row["cancer"]),
                "y_score__cancer": float(p["malignancy"]),
                "y_true__malignant_vs_benign": int(row["malignant_vs_benign"]),
                "y_score__malignant_vs_benign": float(p["malignancy"]),
                "y_true__dense": int(row["dense"]),
                "y_score__dense": dense_fraction({c: p[f"p_{c}"] for c in CLASSES}),
            }
        )
        monai.append(
            {
                **base,
                "view": "CC",
                "y_true__dense": int(row["dense"]),
                "y_score__dense": dense_fraction({c: p[f"s_{c}"] for c in CLASSES}),
            }
        )
    return screen, monai


def cmd_evidence(args: argparse.Namespace) -> int:
    import pandas as pd

    selection = read_selection(args.out / "selection.csv")
    preds = pd.read_parquet(args.out / "predictions.parquet").to_dict(orient="records")
    images = index_images(args.images)
    missing_ok = {
        r["breast_id"]
        for r in selection
        if any(_norm(r[f"image_{v.lower()}"]) not in images for v in VIEWS)
    }
    screen, monai = build_evidence(selection, preds, missing_ok)
    for model, rows in ((SCREEN_ID, screen), (DENSITY_ID, monai)):
        dst = args.preds_root / model / "cdd-cesm" / "evidence.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows)
        frame.to_parquet(dst, index=False)
        print(f"{model}: {len(frame)} mamas de {frame['patient_id'].nunique()} pacientes -> {dst}")
    print(f"sem imagem no pacote (excluídas): {len(missing_ok)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    se = sub.add_parser("select", help="grava selection.csv (determinística)")
    se.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    pr = sub.add_parser("predict", help="mammo-crop + mammoscreen + MONAI por mama (retomável)")
    pr.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    pr.add_argument("--limit", type=int, default=0)
    ev = sub.add_parser("evidence", help="grava evidence.parquet por modelo")
    ev.add_argument("--preds-root", type=Path, default=PREDS_ROOT)
    for p in (pr, ev):
        p.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    for p in (se, pr, ev):
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    handlers = {"select": cmd_select, "predict": cmd_predict, "evidence": cmd_evidence}
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
