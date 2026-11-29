#!/usr/bin/env python3
"""TBX11K: extração, checagem de sobreposição, seleção, predição ``xr-probe-tb`` e evidência.

Subcomandos
-----------
``extract``
    Do ``TBX11K.zip`` (Google Drive ``1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR``; CC BY 4.0)
    extrai README, artigo, listas, anotações e as imagens de ``TBX11K_trainval.txt``
    (``imgs/{health,sick,tb}``) para ``<dest>/raw/``. ``imgs/extra/`` (DA, DB, Montgomery,
    Shenzhen redimensionados pelos autores) vai SÓ para ``<dest>/control-extra/``, como
    controle positivo da checagem de sobreposição; nunca entra na avaliação. ``imgs/test``
    (rótulo oculto) não é extraído. Com ``--delete-zip`` apaga o zip ao final.
``overlap``
    Compara cada imagem do trainval com as imagens locais de ``tb-shenzhen`` e
    ``tb-montgomery`` (ver regra abaixo) e grava ``overlap.json``. Não lê rótulo do TBX11K.
``select``
    ``selection.csv``: imagens do trainval menos duplicatas exatas e menos sobreposições
    confirmadas; imprime só contagens do PADRÃO DE REFERÊNCIA.
``predict``
    Adaptador REAL ``xr-probe-tb`` (registro, pesos conferidos) por imagem, mais os portões
    ``xrv-view-xinario`` e ``xrv-ae-ood`` e a aplicabilidade estática, só registrados.
    Retomável (JSONL de progresso). Não lê rótulo.
``evidence`` / ``plan`` / ``ids``
    ``evidence.parquet`` para a fábrica; item do plano; id pendente em Markdown.

Regras PRÉ-ESPECIFICADAS (2026-11-29, antes de qualquer predição neste conjunto)
-------------------------------------------------------------------------------
* Conjunto: ``lists/TBX11K_trainval.txt`` (train 6600 + val 1800); o teste tem rótulo
  oculto; ``imgs/extra`` fora.
* Desfecho: TB (pasta ``tb/``: TB ativa, latente, ativa+latente; ``y=1``) x não TB
  (``health/`` + ``sick/``, saudável e doente sem TB; ``y=0``). O "doente sem TB" torna a
  discriminação mais difícil que normal x TB (Shenzhen/Montgomery).
* Unidade: imagem = paciente ("each X-ray belongs to a unique person", artigo §3.1.2).
* Duplicatas exatas (md5 dos pixels decodificados): fica a de menor id se os rótulos
  coincidem; se divergem, o grupo sai.
* Sobreposição com Shenzhen/Montgomery (treino da sonda / seleção do codificador): imagem
  em tons de cinza redimensionada inteira (sem manter proporção) para 64x64 bilinear,
  padronizada (z); correlação de Pearson com cada imagem local; ``r >= 0.99`` = sobreposição
  confirmada -> imagem removida da avaliação e registrada. Controle positivo: as 400 imagens
  de ``extra/mc+shenzhen`` (as mesmas imagens, redimensionadas pelos autores) devem casar.
  Revisão do limiar (2026-11-29, antes de qualquer predição): a primeira passada usou
  ``r >= 0.95`` e marcou 88 imagens, todas falsos positivos — o controle positivo casa com
  ``r >= 0.9999`` (400/400), o maior ``r`` do trainval é 0,966, uma mesma imagem do Shenzhen
  "casava" com até 9 imagens do TBX11K e o par de maior ``r`` é visivelmente de outra pessoa
  (bolha gástrica e marcador diferentes). Limiar fixado em 0,99, no vão entre as duas
  distribuições; o relatório da primeira passada fica em ``overlap.r095.json``.
* Portões: o TBX11K não distribui idade, sexo nem incidência. A aplicabilidade estática do
  manifesto recusaria toda imagem por ``view[0]`` e ``adult[0]`` AUSENTES; nenhuma idade ou
  incidência é inventada. Como nas medições Shenzhen/Montgomery do mesmo modelo, a análise
  primária usa TODAS as imagens selecionadas (portões não aplicados); a decisão estática e
  a dos portões de conteúdo (incidência, OOD) ficam no parquet de predições, e o número de
  recusas é relatado. Qualquer recusa estática por outro motivo (ex.: tamanho) impede o
  ``evidence``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evidence_plan_append import PLAN, append_jobs, ids_markdown, render_jobs  # noqa: E402

CACHE = Path(os.environ.get("MEDAI_CACHE", "/root/medai-cache"))
DEST = CACHE / "datasets" / "tbx11k"
DATASETS = CACHE / "datasets"
OUT = CACHE / "eval-preds" / "xr-probe-tb" / "tbx11k"
WEIGHTS = CACHE / "weights" / "registry"
MODEL_ID = "xr-probe-tb"
GATES = ("xrv-view-xinario", "xrv-ae-ood")
DATASET_ID = "tbx11k"
CLASSES = {"health": 0, "sick": 0, "tb": 1}
LOCAL_SETS = ("tb-shenzhen", "tb-montgomery")
SIDE = 64
R_MIN = 0.99
WAIVABLE = re.compile(r"^(view|adult)\[\d+\]$")
SELECTION_FIELDS = ("image_id", "file", "split", "class", "tb_type", "pixel_md5", "y_true")


# --------------------------------------------------------------------------- extract
def _member_ok(name: str) -> bool:
    parts = name.split("/")
    return not (name.startswith("/") or ".." in parts or "\\" in name)


def trainval_split(lists: dict[str, list[str]]) -> dict[str, str]:
    """arquivo (``tb/tb0003.png``) -> ``train``/``val``; recusa interseção ou fuga de pasta."""
    out: dict[str, str] = {}
    for split in ("train", "val"):
        for f in lists[split]:
            if f in out:
                raise ValueError(f"{f} em train e val")
            if f.split("/")[0] not in CLASSES or not _member_ok(f):
                raise ValueError(f"entrada inesperada na lista: {f!r}")
            out[f] = split
    return out


def cmd_extract(args: argparse.Namespace) -> int:
    dest: Path = args.dest
    zpath = dest / "zips" / "TBX11K.zip"
    with zipfile.ZipFile(zpath) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        bad = [n for n in names if not _member_ok(n) or not n.startswith("TBX11K/")]
        if bad:
            raise SystemExit(f"membros suspeitos no zip: {bad[:5]}")
        for n in names:
            rel = n.split("/", 1)[1]
            if rel.startswith(("lists/", "annotations/")) or rel in (
                "README.md",
                "TBX11K_CVPR2020.pdf",
            ):
                p = dest / "raw" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(zf.read(n))
        lists = {
            s: (dest / "raw" / "lists" / f"TBX11K_{s}.txt").read_text().split()
            for s in ("train", "val")
        }
        split = trainval_split(lists)
        n_img = n_ctrl = 0
        for f in sorted(split):
            p = dest / "raw" / "imgs" / f
            if not p.is_file():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(zf.read(f"TBX11K/imgs/{f}"))
            n_img += 1
        for n in names:
            if n.startswith("TBX11K/imgs/extra/mc+shenzhen/") and n.endswith(".png"):
                p = dest / "control-extra" / n.rsplit("/", 1)[-1]
                p.parent.mkdir(parents=True, exist_ok=True)
                if not p.is_file():
                    p.write_bytes(zf.read(n))
                n_ctrl += 1
    sums = "".join(
        f"{hashlib.sha256((dest / 'raw' / 'imgs' / f).read_bytes()).hexdigest()}  {f}\n"
        for f in sorted(split)
    )
    (dest / "SHA256SUMS.trainval").write_text(sums, encoding="utf-8")
    print(f"{n_img} imagens trainval -> {dest / 'raw' / 'imgs'}; {n_ctrl} de controle (extra)")
    if args.delete_zip:
        (dest / "zips" / "TBX11K.zip.sha256").write_text(
            hashlib.sha256(zpath.read_bytes()).hexdigest() + "\n", encoding="utf-8"
        )
        zpath.unlink()
        print("zip apagado")
    return 0


# --------------------------------------------------------------------------- overlap
def thumb(path: Path) -> Any:
    """Vetor z (64x64, imagem inteira, bilinear) para a correlação de Pearson."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as img:
        arr = np.asarray(
            img.convert("L").resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.float64
        ).ravel()
    sd = arr.std()
    return (arr - arr.mean()) / (sd if sd > 0 else 1.0)


def best_matches(query: Any, ref: Any) -> tuple[Any, Any]:
    """(índice, r) do melhor par de referência para cada linha de ``query`` (vetores z)."""
    import numpy as np

    r = (query @ ref.T) / query.shape[1]
    idx = np.argmax(r, axis=1)
    return idx, r[np.arange(len(idx)), idx]


def local_images() -> list[tuple[str, Path]]:
    out = []
    for ds in LOCAL_SETS:
        for p in sorted((DATASETS / ds / "raw" / "CXR_png").glob("*.png")):
            out.append((f"{ds}/{p.stem}", p))
    return out


def cmd_overlap(args: argparse.Namespace) -> int:
    import numpy as np

    dest: Path = args.dest
    files = sorted(
        ln.split()[1]
        for ln in (dest / "SHA256SUMS.trainval").read_text().splitlines()
        if ln.strip()
    )
    ref_items = local_images()
    t0 = time.monotonic()
    ref = np.stack([thumb(p) for _, p in ref_items])
    query = np.stack([thumb(dest / "raw" / "imgs" / f) for f in files])
    controls = sorted((dest / "control-extra").glob("*.png"))
    ctrl = np.stack([thumb(p) for p in controls])
    qi, qr = best_matches(query, ref)
    ci, cr = best_matches(ctrl, ref)
    ref_ids = [i for i, _ in ref_items]
    ctrl_ok = [
        bool(cr[k] >= R_MIN and ref_ids[ci[k]].split("/")[1] == controls[k].stem)
        for k in range(len(controls))
    ]
    hits = [
        {"file": files[k], "match": ref_ids[qi[k]], "r": round(float(qr[k]), 4)}
        for k in np.argsort(-qr)
        if qr[k] >= R_MIN
    ]
    top = [
        {"file": files[k], "match": ref_ids[qi[k]], "r": round(float(qr[k]), 4)}
        for k in np.argsort(-qr)[:20]
    ]
    report = {
        "rule": f"Pearson r >= {R_MIN} entre vetores z {SIDE}x{SIDE} (imagem inteira, bilinear)",
        "n_trainval": len(files),
        "n_reference": {ds: sum(i.startswith(ds) for i in ref_ids) for ds in LOCAL_SETS},
        "control_extra_mc_shenzhen": {
            "n": len(controls),
            "matched_same_id": int(sum(ctrl_ok)),
            "r_min": round(float(cr.min()), 4),
            "r_median": round(float(np.median(cr)), 4),
            "unmatched": [controls[k].name for k in range(len(controls)) if not ctrl_ok[k]],
        },
        "trainval_r_quantiles": {
            q: round(float(np.quantile(qr, float(q))), 4) for q in ("0.5", "0.99", "0.999", "1.0")
        },
        "n_overlap": len(hits),
        "overlap": hits,
        "top20": top,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (dest / "overlap.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("top20",)}, indent=1)[:3000])
    return 0


# --------------------------------------------------------------------------- select
def pixel_md5(path: Path) -> str:
    import numpy as np
    from PIL import Image

    with Image.open(path) as img:
        arr = np.asarray(img)
        mode = img.mode
    h = hashlib.md5(usedforsecurity=False)
    h.update(f"{mode}|{arr.shape}|{arr.dtype}|".encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def tb_type(xml_text: str) -> str:
    names = set(re.findall(r"<name>\s*([A-Za-z]+)\s*</name>", xml_text))
    active = "ActiveTuberculosis" in names
    latent = "ObsoletePulmonaryTuberculosis" in names
    if not names:
        return "no_box"
    return {(True, False): "active", (False, True): "latent", (True, True): "active+latent"}.get(
        (active, latent), "other:" + "+".join(sorted(names))
    )


def select_rows(
    rows: list[dict[str, Any]], overlap_files: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove sobreposições confirmadas e duplicatas exatas (regras do módulo)."""
    removed = [{"image_id": r["image_id"], "reason": "sobreposição com Shenzhen/Montgomery"}
               for r in rows if r["file"] in overlap_files]  # fmt: skip
    rest = [r for r in rows if r["file"] not in overlap_files]
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rest:
        groups.setdefault(r["pixel_md5"], []).append(r)
    kept = []
    for members in groups.values():
        members = sorted(members, key=lambda r: r["image_id"])
        ids = [m["image_id"] for m in members]
        if len({m["y_true"] for m in members}) == 1:
            kept.append(members[0])
            removed += [{"image_id": i, "reason": f"duplicata de {ids[0]}"} for i in ids[1:]]
        else:
            removed += [
                {"image_id": i, "reason": f"grupo {ids} com rótulos divergentes"} for i in ids
            ]
    return sorted(kept, key=lambda r: r["image_id"]), removed


def cmd_select(args: argparse.Namespace) -> int:
    dest: Path = args.dest
    report = json.loads((dest / "overlap.json").read_text(encoding="utf-8"))
    lists = {
        s: (dest / "raw" / "lists" / f"TBX11K_{s}.txt").read_text().split()
        for s in ("train", "val")
    }
    rows = []
    for f, split in sorted(trainval_split(lists).items()):
        cls = f.split("/")[0]
        stem = Path(f).stem
        xml = dest / "raw" / "annotations" / "xml" / f"{stem}.xml"
        rows.append(
            {
                "image_id": stem,
                "file": f,
                "split": split,
                "class": cls,
                "tb_type": tb_type(xml.read_text(encoding="utf-8")) if cls == "tb" else "",
                "pixel_md5": pixel_md5(dest / "raw" / "imgs" / f),
                "y_true": CLASSES[cls],
            }
        )
    kept, removed = select_rows(rows, {h["file"] for h in report["overlap"]})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "selection.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SELECTION_FIELDS)
        w.writeheader()
        for r in kept:
            w.writerow({k: r[k] for k in SELECTION_FIELDS})
    meta = {
        "n_trainval": len(rows),
        "n_selected": len(kept),
        "removed": removed,
        "overlap_json_sha256": hashlib.sha256((dest / "overlap.json").read_bytes()).hexdigest(),
        "lists_sha256": {
            s: hashlib.sha256((dest / "raw" / "lists" / f"TBX11K_{s}.txt").read_bytes()).hexdigest()
            for s in ("train", "val")
        },
    }
    (args.out / "selection.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(kept)} imagens selecionadas de {len(rows)}; removidas {len(removed)}")
    print("referência:", dict(Counter((r["class"], r["tb_type"]) for r in kept)))
    print("y_true:", dict(Counter(r["y_true"] for r in kept)))
    return 0


def read_selection(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows: list[dict[str, Any]] = list(csv.DictReader(fh))
    for r in rows:
        r["y_true"] = int(r["y_true"])
    return rows


# --------------------------------------------------------------------------- predict
def static_waiver(checks: Any) -> tuple[bool, list[str]]:
    """(só recusas dispensáveis?, nomes das verificações reprovadas).

    Dispensável = ``view[i]`` ou ``adult[i]`` com valor AUSENTE (o TBX11K não distribui
    incidência nem idade). Qualquer outra reprovação estática não é dispensável.
    """
    failed = [c for c in checks if not c.passed]
    names = [str(c.name) for c in failed]
    ok = all(WAIVABLE.match(c.name) and c.value is None for c in failed)
    return ok, names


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
    import torch
    from predict_xr_common import git_sha, raster_image

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.registry import Registry
    from radiologyai.catalog.schema import ExamType

    torch.set_num_threads(args.threads)
    rows = read_selection(args.out / "selection.csv")
    if args.limit:
        rows = rows[: args.limit]
    registry = Registry(weights_dir=args.weights_dir)
    adapter = registry.load(MODEL_ID)
    gates = {g: registry.load(g) for g in GATES}
    progress = args.out / "predictions.progress.jsonl"
    done = _load_progress(progress)
    t0 = time.monotonic()
    n_new = 0
    with progress.open("a", encoding="utf-8") as fh:
        for r in rows:
            if r["image_id"] in done:
                continue
            data = (args.dest / "raw" / "imgs" / r["file"]).read_bytes()
            image = raster_image(data)
            base = ModelInputs(images=(image,), exam_type=ExamType.CXR)
            upstream = {g: a.predict(base) for g, a in gates.items()}
            inputs = ModelInputs(images=(image,), exam_type=ExamType.CXR, upstream=upstream)
            qa = adapter.applicability(inputs)
            waivable, failed = static_waiver(c for c in qa.checks if not c.name.startswith("gate:"))
            gate_fail = [c.name for c in qa.checks if c.name.startswith("gate:") and not c.passed]
            out = adapter.predict(inputs)
            rec = {
                "image_id": r["image_id"],
                "image_sha256": hashlib.sha256(data).hexdigest(),
                "logit_tuberculosis": float(out.scores[0].value),
                "applicable_product": bool(qa.applicable),
                "static_failed": failed,
                "static_only_waivable": waivable,
                "content_gates_failed": gate_fail,
                "p_frontal": float(upstream["xrv-view-xinario"].extras["p_frontal"]),
                "ae_mae": float(upstream["xrv-ae-ood"].extras["ae_mae"]),
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[r["image_id"]] = rec
            n_new += 1
            if n_new % 100 == 0:
                rate = n_new / (time.monotonic() - t0)
                print(f"{len(done)}/{len(rows)} ({rate:.2f} img/s)", flush=True)
    frame = pd.DataFrame(sorted(done.values(), key=lambda x: x["image_id"]))
    frame.to_parquet(args.out / "predictions.parquet", index=False)
    meta = {
        "model_id": MODEL_ID,
        "gates_recorded": list(GATES),
        "weights_sha256": {w.key: w.sha256 for w in registry.manifest(MODEL_ID).weights},
        "dataset": "TBX11K trainval (CC BY 4.0)",
        "selection_sha256": hashlib.sha256((args.out / "selection.csv").read_bytes()).hexdigest(),
        "git_sha": git_sha(),
        "n_images": len(frame),
    }
    (args.out / "predictions.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{n_new} novas; total {len(frame)}", flush=True)
    return 0


# --------------------------------------------------------------------------- evidence
def build_evidence(
    selection: list[dict[str, Any]], preds: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Linhas da fábrica; imagem sem predição ou com recusa estática não dispensável -> erro."""
    by_id = {p["image_id"]: p for p in preds}
    missing = [r["image_id"] for r in selection if r["image_id"] not in by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} imagens sem predição: {missing[:5]}")
    hard = [r["image_id"] for r in selection if not by_id[r["image_id"]]["static_only_waivable"]]
    if hard:
        raise RuntimeError(f"{len(hard)} imagens com recusa estática não dispensável: {hard[:5]}")
    out = []
    for r in selection:
        p = by_id[r["image_id"]]
        out.append(
            {
                "image_id": r["image_id"],
                "patient_id": r["image_id"],
                "split": r["split"],
                "tbx11k_class": r["class"],
                "content_gates_passed": not list(p["content_gates_failed"]),
                "y_true__tuberculosis": int(r["y_true"]),
                "y_score__tuberculosis": float(p["logit_tuberculosis"]),
            }
        )
    return out


def cmd_evidence(args: argparse.Namespace) -> int:
    import pandas as pd

    selection = read_selection(args.out / "selection.csv")
    preds = pd.read_parquet(args.out / "predictions.parquet").to_dict(orient="records")
    frame = pd.DataFrame(build_evidence(selection, preds))
    frame.to_parquet(args.out / "evidence.parquet", index=False)
    refused = int((~frame["content_gates_passed"]).sum())
    print(f"{len(frame)} imagens -> {args.out / 'evidence.parquet'}; portões de conteúdo "
          f"recusariam {refused} (não aplicados)")  # fmt: skip
    return 0


# --------------------------------------------------------------------------- plan
REASON = (
    "pré-especificado em 2026-11-29 antes de qualquer predição; passa a 'measure' só de "
    "checkout limpo com as predições completas (scripts/evidence_run.py), sem mudar o resto"
)


def plan_job(status: str, reason: str | None, overlap_note: str) -> dict[str, Any]:
    from radiologyai.evidence.leakage import assess_leakage

    training = ["tb-shenzhen", "mimic-cxr", "chexpert", "nih-cxr14", "padchest", "brax"]
    selection = ["tb-shenzhen", "tb-montgomery", "fracatlas", "grazpedwri-dx-sample"]
    leak, note = assess_leakage(DATASET_ID, training, selection)
    head: dict[str, Any] = {"id": f"{MODEL_ID}@{DATASET_ID}", "status": status}
    if status != "measure":
        head["reason"] = reason or REASON
    reg = WEIGHTS / MODEL_ID
    return {
        **head,
        "model_id": MODEL_ID,
        "dataset_id": DATASET_ID,
        "label": "tuberculosis",
        "condition_id": "cxr.tuberculosis",
        "predictions": f"{MODEL_ID}/{DATASET_ID}/evidence.parquet",
        "label_column": "tuberculosis",
        "score_scale": "logit",
        "training_data": training,
        "selection_data": selection,
        "reference_standard": "other",
        "population": (
            "TBX11K (Liu et al., CVPR 2020; CC BY 4.0): RX de tórax de hospitais chineses não "
            "nomeados, redimensionados pelos autores para 512x512; lists/TBX11K_trainval.txt "
            "(train 6600 + val 1800; teste com rótulo oculto fora; imgs/extra fora), menos "
            "duplicatas exatas e sobreposições confirmadas com Shenzhen/Montgomery "
            "(selection.meta.json). TB (ativa, latente, ativa+latente) x não TB (saudável + "
            "doente sem TB)"
        ),
        "weights": {
            "encoder": str(reg / "model.safetensors"),
            "encoder_config": str(reg / "config.json"),
            "probe": str(reg / "probe.safetensors"),
        },
        "manifest": MODEL_ID,
        "caveats": [
            "Pré-especificado em 2026-11-29 (scripts/predict_xr_tbx11k.py), antes de qualquer "
            "predição neste conjunto.",
            "Referência: segundo o artigo (§3.1.3), toda imagem foi 'definitivamente testada "
            "pelo padrão-ouro (microbiologia)' e anotada por radiologistas; como isso se "
            "aplica às classes saudável e doente sem TB não está detalhado: declarado 'other'.",
            "Negativos incluem 'doente sem TB' (metade dos não TB): mais difícil que normal x TB. "
            "TB latente (pasta tb/, caixas 'ObsoletePulmonaryTuberculosis') conta como positiva.",
            "Imagem = paciente ('each X-ray belongs to a unique person', artigo §3.1.2); mas "
            "126 imagens 'doente sem TB' do trainval são cópias exatas de pixels de outras "
            "(removidas; selection.meta.json), o que contradiz parcialmente a afirmação: "
            "repetição de paciente entre imagens distintas não pode ser excluída.",
            "Imagens redimensionadas pelos autores para 512x512 sem manter a proporção (originais "
            "~3000 px, ex. 1761x2022 no XML): geometria distorcida em relação ao treino da sonda.",
            "Sem idade, sexo nem incidência no arquivo (o artigo cita idade e sexo, não "
            "distribuídos): o portão adult_only/views do manifesto recusaria toda imagem por "
            "dado ausente; análise primária sem portões, como nas medições Shenzhen/Montgomery; "
            "decisões dos portões registradas no parquet. Possível presença de crianças não "
            "conferida.",
            f"Sobreposição com Shenzhen/Montgomery: {overlap_note}",
            f"Vazamento esperado pela tabela de linhagem: {leak}: {note}",
            "Sonda escolhida antes de qualquer medição no TBX11K; o TBX11K não entrou na "
            "seleção do codificador nem no ajuste da sonda.",
        ],
    }


BANNER = (
    "  # ------------------------------------------------------------------ TBX11K (TB)\n"
    "  # Gerado por scripts/predict_xr_tbx11k.py plan (pré-especificação, 2026-11-29).\n"
)


def overlap_note(dest: Path) -> str:
    path = dest / "overlap.json"
    if not path.is_file():
        return "checagem ainda não rodada (overlap.json ausente)"
    rep = json.loads(path.read_text(encoding="utf-8"))
    c = rep["control_extra_mc_shenzhen"]
    return (
        f"{rep['n_overlap']} de {rep['n_trainval']} imagens do trainval com r >= {R_MIN} "
        f"(removidas); controle positivo extra/mc+shenzhen: {c['matched_same_id']}/{c['n']} "
        f"casadas com a imagem local de mesmo id (r mínimo {c['r_min']}); maior r do "
        f"trainval {rep['trainval_r_quantiles']['1.0']} (overlap.json do cache). Limiar "
        "revisado de 0,95 para 0,99 antes de qualquer predição: a 0,95 marcava 88 imagens, todas "
        "falsos positivos (uma imagem do Shenzhen 'casava' com até 9; par de maior r "
        "visivelmente de outra pessoa; overlap.r095.json). Hospitais do TBX11K não nomeados: "
        "o mesmo paciente em outra radiografia não pode ser excluído."
    )


def cmd_plan(args: argparse.Namespace) -> int:
    jobs = [plan_job(args.status, args.reason, overlap_note(args.dest))]
    if args.command == "ids":
        print(ids_markdown(jobs))
        return 0
    if args.append:
        return append_jobs(jobs, args.plan, BANNER)
    sys.stdout.write(render_jobs(jobs))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("extract", "overlap", "select", "predict", "evidence", "plan", "ids"):
        p = sub.add_parser(name)
        p.add_argument("--dest", type=Path, default=DEST)
        p.add_argument("--out", type=Path, default=OUT)
        if name == "extract":
            p.add_argument("--delete-zip", action="store_true")
        if name == "predict":
            p.add_argument("--weights-dir", type=Path, default=WEIGHTS)
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--threads", type=int, default=4)
        if name in ("plan", "ids"):
            p.add_argument("--status", choices=("pending", "measure"), default="pending")
            p.add_argument("--reason")
            p.add_argument("--append", action="store_true")
            p.add_argument("--plan", type=Path, default=PLAN)
    args = parser.parse_args(argv)
    handlers = {
        "extract": cmd_extract,
        "overlap": cmd_overlap,
        "select": cmd_select,
        "predict": cmd_predict,
        "evidence": cmd_evidence,
        "plan": cmd_plan,
        "ids": cmd_plan,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
