#!/usr/bin/env python3
"""ChestX-Det (Deepwise): seleção pré-especificada, download, predição xrv e evidência.

Subcomandos
-----------
``download``
    Baixa ``{train,test}_data.zip`` por HTTPS; confere os hashes dos ZIPs e das anotações.
    Extrai só PNGs anotados para ``<dest>/images/`` e apaga o zip.
    Retomável (curl ``-C -``; split já extraído é pulado).
``select``
    Lê ``ChestX_Det_{train,test}.json`` e as imagens; aplica as regras abaixo e grava
    ``selection.csv`` + ``selection.meta.json``. Imprime só contagens do PADRÃO DE
    REFERÊNCIA (nenhuma predição é lida).
``predict``
    Logits brutos das cabeças de cada modelo xrv (adaptador do produto, pesos conferidos
    pelo registro, ``xrv_input(224)``), em blocos retomáveis em ``parts/``; ``--merge``
    junta em ``predictions.parquet``. Não lê rótulo.
``evidence``
    ``evidence.parquet`` por modelo (``y_true__<chave>``, ``y_score__<chave>``). Nenhuma
    métrica é calculada aqui.
``plan`` / ``ids``
    Itens do plano (``--status pending --append``) e lista Markdown dos ids pendentes.

Regras PRÉ-ESPECIFICADAS (2026-11-29, antes de qualquer predição neste conjunto)
-------------------------------------------------------------------------------
* Conjunto: as 3578 imagens dos dois JSON (train 3025 + test 553); nenhum modelo
  avaliado foi treinado no ChestX-Det (só ``xrv-pspnet-chestxdet``, que não entra).
* Unidade = imagem = paciente: as imagens foram renomeadas e o ChestX-Det não publica o
  id de paciente do NIH (a cópia local do NIH tem só o split de teste: recuperação seria
  parcial). Imagens do mesmo paciente podem cair como "pacientes" distintos (IC otimista).
* Duplicatas: imagens com pixels decodificados idênticos (md5 de forma+modo+bytes) formam
  um grupo; fica a de menor nome se os rótulos do grupo coincidem; se divergem, o grupo
  sai inteiro. Registrado em ``selection.meta.json``.
* Rótulo (``syms`` da imagem; sem anotação = negativo para todos): ``y=1`` se a classe
  está em ``syms``, senão ``0``. Mapeamento só semanticamente direto (``CXDET_TO_SLUG``);
  ``lung_lesion`` = Nodule ou Mass. "Diffuse Nodule" sem "Nodule" (para ``nodule``) ou sem
  Nodule/Mass (para ``lung_lesion``) -> rótulo ausente (excluído desse rótulo).
  Calcification não tem par e não entra.
* Modelos: xrv pc, chex, mimic_ch, mimic_nb (vazamento esperado ``none``) e all, nih
  (``known``: treinados no NIH), como em ``xrv_nih_evidence.py``. Portões (incidência,
  OOD) não aplicados, como nas medições NIH/Open-i; idade, sexo e incidência ausentes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evidence_plan_append import PLAN, append_jobs, ids_markdown, render_jobs  # noqa: E402

from radiologyai.evidence.provenance import sha256_file  # noqa: E402

CACHE = Path(os.environ.get("MEDAI_CACHE", "/root/medai-cache"))
DEST = CACHE / "datasets" / "chestx-det"
PREDS_ROOT = CACHE / "eval-preds"
WEIGHTS_XRV = CACHE / "weights" / "xrv"
MANIFESTS = HERE.parent / "src" / "radiologyai" / "analysis" / "manifests"
DATASET = "chestx-det"
DATASET_ID = "chestx-det"
BASE_URL = "https://resource.deepwise.com/ChestX-Det"
SPLITS = ("train", "test")
SOURCE_SHA256 = {
    "ChestX_Det_train.json": "1de7dc214e1436e37868b0f035c1c000da3510ea86dac6621fe412d542eabd3c",
    "ChestX_Det_test.json": "c511a004504a137ba9e31968d5226f7f436ac08a2b6940d5f1b77f78855ba532",
    "train_data.zip": "413f74a03383280e2d63f6215c8eb581aa386cfec323fb4148f0916d2f5f2900",
    "test_data.zip": "c52677d1e4043bf425bc997d62db2a780f6260ea1d67ad37c65fe3b2ffdef14f",
}
ZIP_SIZE = {"train_data.zip": 1219964333, "test_data.zip": 222502111}
CHUNK = 400
BATCH = 32
MODELS = (
    "xrv-densenet121-res224-pc",
    "xrv-densenet121-res224-chex",
    "xrv-densenet121-res224-mimic_nb",
    "xrv-densenet121-res224-mimic_ch",
    "xrv-densenet121-res224-all",
    "xrv-densenet121-res224-nih",
)
CXDET_TO_SLUG = {
    "Atelectasis": "atelectasis",
    "Cardiomegaly": "cardiomegaly",
    "Consolidation": "consolidation",
    "Effusion": "pleural_effusion",
    "Emphysema": "emphysema",
    "Fibrosis": "fibrosis",
    "Fracture": "fracture",
    "Mass": "mass",
    "Nodule": "nodule",
    "Pleural Thickening": "pleural_thickening",
    "Pneumothorax": "pneumothorax",
}
KNOWN_SYMS = {*CXDET_TO_SLUG, "Calcification", "Diffuse Nodule"}
LABELS = (*CXDET_TO_SLUG.values(), "lung_lesion")
SELECTION_FIELDS = ("image_id", "split", "pixel_md5", "syms", *(f"y_{k}" for k in LABELS))


# --------------------------------------------------------------------------- rótulos
def labels_from_syms(syms: list[str]) -> dict[str, int | None]:
    """``y_<chave>`` (1, 0 ou None) a partir das classes anotadas da imagem."""
    unknown = sorted(set(syms) - KNOWN_SYMS)
    if unknown:
        raise ValueError(f"classe desconhecida no ChestX-Det: {unknown}")
    present = set(syms)
    out: dict[str, int | None] = {
        f"y_{slug}": int(name in present) for name, slug in CXDET_TO_SLUG.items()
    }
    diffuse = "Diffuse Nodule" in present
    nodule_or_mass = bool(present & {"Nodule", "Mass"})
    out["y_lung_lesion"] = 1 if nodule_or_mass else (None if diffuse else 0)
    if diffuse and "Nodule" not in present:
        out["y_nodule"] = None
    return out


def read_annotations(meta: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for split in SPLITS:
        for rec in json.loads((meta / f"ChestX_Det_{split}.json").read_text(encoding="utf-8")):
            name = str(rec["file_name"])
            if name in seen or "/" in name or not name.endswith(".png"):
                raise ValueError(f"nome de arquivo repetido ou suspeito: {name!r}")
            seen.add(name)
            rows.append({"file_name": name, "split": split, "syms": list(rec["syms"])})
    return rows


def pixel_md5(data: bytes) -> str:
    """md5 dos pixels decodificados (forma, modo e bytes), independente da compressão."""
    import io

    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        arr = np.asarray(img)
        mode = img.mode
    h = hashlib.md5(usedforsecurity=False)
    h.update(f"{mode}|{arr.shape}|{arr.dtype}|".encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def dedupe(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Regra de duplicatas (ver módulo). Devolve (mantidas, removidas com motivo)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["pixel_md5"], []).append(r)
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for members in groups.values():
        members = sorted(members, key=lambda r: r["image_id"])
        if len(members) == 1:
            kept.append(members[0])
            continue
        label_sets = {tuple(m[f"y_{k}"] for k in LABELS) for m in members}
        ids = [m["image_id"] for m in members]
        if len(label_sets) == 1:
            kept.append(members[0])
            removed += [{"image_id": i, "reason": f"duplicata de {ids[0]}"} for i in ids[1:]]
        else:
            removed += [
                {"image_id": i, "reason": f"grupo {ids} com rótulos divergentes"} for i in ids
            ]
    return sorted(kept, key=lambda r: r["image_id"]), removed


def build_selection(
    annotations: list[dict[str, Any]], images: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for a in annotations:
        path = images / a["split"] / a["file_name"]
        rows.append(
            {
                "image_id": Path(a["file_name"]).stem,
                "split": a["split"],
                "pixel_md5": pixel_md5(path.read_bytes()),
                "syms": "|".join(sorted(set(a["syms"]))),
                **labels_from_syms(a["syms"]),
            }
        )
    return dedupe(rows)


def read_selection(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows: list[dict[str, Any]] = list(csv.DictReader(fh))
    for r in rows:
        for k in LABELS:
            v = r[f"y_{k}"]
            r[f"y_{k}"] = None if v == "" else int(v)
    return rows


def cmd_select(args: argparse.Namespace) -> int:
    out: Path = args.dest
    meta_dir = out / "meta"
    source_hashes = {s: source_sha256(meta_dir / f"ChestX_Det_{s}.json") for s in SPLITS}
    kept, removed = build_selection(read_annotations(meta_dir), out / "images")
    with (out / "selection.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SELECTION_FIELDS)
        w.writeheader()
        for r in kept:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in SELECTION_FIELDS})
    meta = {
        "n_annotated": len(kept) + len(removed),
        "n_selected": len(kept),
        "removed": removed,
        "json_sha256": source_hashes,
    }
    (out / "selection.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(kept)} imagens selecionadas, {len(removed)} removidas (duplicatas)")
    print("referência (positivos / negativos / ausentes):")
    for k in LABELS:
        c = Counter(r[f"y_{k}"] for r in kept)
        print(f"  {k}: {c.get(1, 0)} / {c.get(0, 0)} / {c.get(None, 0)}")
    return 0


# --------------------------------------------------------------------------- download
def safe_extract(zip_path: Path, wanted: set[str], target: Path) -> int:
    """Extrai só ``*.png`` cujo nome-base está em ``wanted``; nada fora de ``target``."""
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            base = name.rsplit("/", 1)[-1]
            if ".." in name.split("/") or name.startswith("/") or base not in wanted:
                continue
            (target / base).write_bytes(zf.read(info))
            n += 1
    return n


def source_sha256(path: Path) -> str:
    digest = sha256_file(path)
    if digest != SOURCE_SHA256[path.name]:
        raise SystemExit(f"{path.name}: SHA-256 difere da fonte pré-especificada")
    return digest


def cmd_download(args: argparse.Namespace) -> int:
    meta = args.dest / "meta"
    for split in SPLITS:
        source_sha256(meta / f"ChestX_Det_{split}.json")
    annotations = read_annotations(meta)
    zips = args.dest / "zips"
    zips.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        wanted = {a["file_name"] for a in annotations if a["split"] == split}
        target = args.dest / "images" / split
        if {path.name for path in target.glob("*.png")} == wanted:
            print(f"{split}: já extraído ({len(wanted)} PNG)")
            continue
        zpath = zips / f"{split}_data.zip"
        for attempt in range(20):
            if zpath.is_file() and zpath.stat().st_size >= ZIP_SIZE[zpath.name]:
                break
            subprocess.call(
                [
                    "curl",
                    "-sSfL",
                    "-C",
                    "-",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "180",
                    "-o",
                    str(zpath),
                    f"{BASE_URL}/{zpath.name}",
                ]
            )
            if zpath.is_file() and zpath.stat().st_size >= ZIP_SIZE[zpath.name]:
                break
            time.sleep(15 * (attempt + 1))
        else:
            print(f"{split}: download falhou", file=sys.stderr)
            return 1
        digest = source_sha256(zpath)
        n = safe_extract(zpath, wanted, target)
        if n != len(wanted):
            print(f"{split}: {n} PNG extraídos, esperados {len(wanted)}", file=sys.stderr)
            return 1
        sums = "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in sorted(target.glob("*.png"))
        )
        (args.dest / f"SHA256SUMS.{split}").write_text(sums, encoding="utf-8")
        (args.dest / f"{split}_data.zip.sha256").write_text(digest + "\n", encoding="utf-8")
        zpath.unlink()
        print(f"{split}: {n} PNG -> {target}; zip apagado")
    return 0


# --------------------------------------------------------------------------- predict
def part_path(root: Path, mid: str, k: int) -> Path:
    return root / mid / DATASET / "parts" / f"chunk-{k:02d}.parquet"


def run_chunk(args: argparse.Namespace, rows: list[dict[str, Any]], k: int) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from predict_xr_common import command_line, git_sha, raster_image, write_json
    from predict_xr_xrv import load_adapters

    from radiologyai.analysis.adapters.xr_common import xrv_input

    pending = [m for m in args.models if not part_path(args.preds_root, m, k).is_file()]
    if not pending:
        return
    torch.set_num_threads(4)
    adapters = load_adapters(pending)
    started = time.monotonic()
    meta_rows: list[dict[str, Any]] = []
    planes: list[Any] = []
    for r in rows:
        data = (args.dest / "images" / r["split"] / f"{r['image_id']}.png").read_bytes()
        planes.append(xrv_input(raster_image(data), 224))
        meta_rows.append(
            {
                "image_id": r["image_id"],
                "patient_id": r["image_id"],
                "split": r["split"],
                "image_sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    for mid in pending:
        adapter, prov = adapters[mid]
        out_logits = []
        for i in range(0, len(planes), BATCH):
            tensor = torch.from_numpy(np.stack(planes[i : i + BATCH]))[:, None]
            out_logits.append(adapter.logits(tensor).numpy().astype(np.float32))
        arr = np.concatenate(out_logits, axis=0)
        frame = pd.DataFrame(meta_rows)
        for key, idx in adapter._heads.items():
            frame[f"logit_{key}"] = arr[:, idx]
        out = part_path(args.preds_root, mid, k)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(out)
        write_json(
            out.with_suffix(".json"),
            {
                "model_id": mid,
                "provenance": prov.model_dump(),
                "dataset": DATASET,
                "chunk": k,
                "n": len(frame),
                "git_sha": git_sha(),
                "command": command_line(),
                "seconds": round(time.monotonic() - started, 1),
                "preprocessing": "radiologyai.analysis.adapters.xr_common.xrv_input(size=224)",
            },
        )
    print(f"[chunk {k}] {len(rows)} imagens, {len(pending)} modelos", flush=True)


def merge(args: argparse.Namespace, n_chunks: int) -> int:
    import pandas as pd
    from predict_xr_common import write_json

    for mid in args.models:
        parts = [part_path(args.preds_root, mid, k) for k in range(n_chunks)]
        missing = [p.name for p in parts if not p.is_file()]
        if missing:
            print(f"{mid}: faltam {missing}", file=sys.stderr)
            return 1
        frame = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        if frame["image_id"].duplicated().any():
            raise SystemExit(f"{mid}: image_id duplicado")
        out = args.preds_root / mid / DATASET / "predictions.parquet"
        frame.to_parquet(out, index=False)
        shard_meta = [json.loads(p.with_suffix(".json").read_text()) for p in parts]
        write_json(
            out.with_suffix(".json"),
            {
                "model_id": mid,
                "dataset": DATASET,
                "n": len(frame),
                "provenance": shard_meta[0]["provenance"],
                "git_sha": sorted({m["git_sha"] for m in shard_meta}),
                "selection_sha256": hashlib.sha256(
                    (args.dest / "selection.csv").read_bytes()
                ).hexdigest(),
                "columns": list(frame.columns),
                "score_kind": "logit",
            },
        )
        print(f"{mid}: {len(frame)} imagens -> {out}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    rows = read_selection(args.dest / "selection.csv")
    chunks = [rows[i : i + CHUNK] for i in range(0, len(rows), CHUNK)]
    if args.merge:
        return merge(args, len(chunks))
    for k, chunk in enumerate(chunks):
        run_chunk(args, chunk, k)
    return 0


# --------------------------------------------------------------------------- evidence
def manifest(mid: str) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load((MANIFESTS / f"{mid}.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def pairs(mid: str) -> list[tuple[str, str]]:
    """(chave do manifesto, condition_id) com rótulo de referência direto no ChestX-Det."""
    return [
        (str(lab["key"]), str(lab["condition_id"]))
        for lab in sorted(manifest(mid).get("labels", []), key=lambda x: str(x["key"]))
        if lab.get("condition_id") and lab.get("kind") == "binary" and lab["key"] in LABELS
    ]


def build_evidence(selection: list[dict[str, Any]], pred: Any, mid: str) -> Any:
    import pandas as pd

    by_id = pred.set_index("image_id")
    ids = [r["image_id"] for r in selection]
    missing = sorted(set(ids) - set(by_id.index))
    if missing or len(by_id) != len(ids):
        raise RuntimeError(f"{mid}: predições não casam com a seleção ({missing[:5]})")
    out = pd.DataFrame(
        {"image_id": ids, "patient_id": ids, "split": [r["split"] for r in selection]}
    )
    for key, _cond in pairs(mid):
        out[f"y_true__{key}"] = pd.array([r[f"y_{key}"] for r in selection], dtype="Float64")
        out[f"y_score__{key}"] = by_id.loc[ids, f"logit_{key}"].to_numpy(dtype=float)
    return out


def cmd_evidence(args: argparse.Namespace) -> int:
    import pandas as pd

    selection = read_selection(args.dest / "selection.csv")
    for mid in args.models:
        src = args.preds_root / mid / DATASET / "predictions.parquet"
        frame = build_evidence(selection, pd.read_parquet(src), mid)
        dst = src.with_name("evidence.parquet")
        frame.to_parquet(dst, index=False)
        print(f"{mid}: {len(frame)} linhas, {len(pairs(mid))} rótulos -> {dst}")
    return 0


# --------------------------------------------------------------------------- plan
REASON = (
    "pré-especificado em 2026-11-29 antes de qualquer predição; passa a 'measure' só de "
    "checkout limpo com as predições completas (scripts/evidence_run.py), sem mudar o resto"
)
POPULATION = (
    "ChestX-Det (Deepwise-AILab/ChestX-Det-Dataset; anotações Apache-2.0 do repositório): "
    "3578 radiografias do NIH ChestX-ray14 (NIH Clinical Center, EUA) selecionadas pelos "
    "autores 'para cobrir a faixa de aparências' e anotadas em 13 achados; train (3025) + "
    "test (553) juntos; menos duplicatas exatas de pixel (selection.meta.json)"
)
CAVEATS = [
    "Pré-especificado em 2026-11-29 (scripts/predict_xr_chestxdet.py), antes de qualquer "
    "predição neste conjunto.",
    "Referência: dois radiologistas anotam às cegas um do outro e o mais experiente (juiz) "
    "escolhe/acrescenta anotações (ChestX-Det10, arXiv 2006.10550v3, §2); para as 35 "
    "imagens e 3 classes acrescentadas no ChestX-Det o procedimento não foi conferido.",
    "Negativo = classe não anotada na imagem (611 imagens sem nenhuma anotação contam como "
    "negativas em tudo); achados fora das 13 classes não são marcados. 'Diffuse Nodule' sem "
    "'Nodule' fica ausente em nodule; sem Nodule/Mass, ausente em lung_lesion "
    "(lung_lesion = Nodule ou Mass). Calcification sem par: não entra.",
    "Seleção enriquecida pelos autores (83% com algum achado): prevalências não "
    "representam a prática; VPP/VPN não generalizam.",
    "Sem id de paciente (imagens renomeadas; NIH local só com o split de teste): cada imagem "
    "é tratada como um paciente, o que pode estreitar o IC. Sem idade, sexo nem incidência "
    "(o NIH tem PA e AP).",
    "Portões de incidência e OOD não aplicados (como nas medições NIH/Open-i).",
    "Pesos pc/chex/mimic escolhidos antes de qualquer medição no ChestX-Det; não houve "
    "comparação entre modelos neste conjunto.",
]


def expected_leakage(training: list[str]) -> str:
    from radiologyai.evidence.leakage import assess_leakage

    leak, note = assess_leakage(DATASET_ID, training)
    return f"{leak}: {note}"


def all_jobs(status: str, reason: str | None) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for mid in MODELS:
        man = manifest(mid)
        training = list(man.get("training_data", []))
        fname = man["weights"][0]["filename"]
        for key, cond in pairs(mid):
            head: dict[str, Any] = {"id": f"{mid}@{DATASET}#{key}", "status": status}
            if status != "measure":
                head["reason"] = reason or REASON
            jobs.append(
                {
                    **head,
                    "model_id": mid,
                    "dataset_id": DATASET_ID,
                    "label": key,
                    "condition_id": cond,
                    "predictions": f"{mid}/{DATASET}/evidence.parquet",
                    "label_column": key,
                    "score_scale": "logit",
                    "training_data": training,
                    "reference_standard": "radiologist_adjudicated",
                    "population": POPULATION,
                    "weights": {"model": str(WEIGHTS_XRV / fname)},
                    "manifest": mid,
                    "caveats": [
                        *CAVEATS,
                        f"Vazamento esperado pela tabela de linhagem: {expected_leakage(training)}",
                    ],
                }
            )
    return jobs


BANNER = (
    "  # ------------------------------------------------------------------ ChestX-Det (xrv)\n"
    "  # Gerado por scripts/predict_xr_chestxdet.py plan (pré-especificação, 2026-11-29).\n"
)


def cmd_plan(args: argparse.Namespace) -> int:
    jobs = all_jobs(args.status, args.reason)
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
    for name in ("download", "select", "predict", "evidence", "plan", "ids"):
        p = sub.add_parser(name)
        p.add_argument("--dest", type=Path, default=DEST)
        p.add_argument("--preds-root", type=Path, default=PREDS_ROOT)
        p.add_argument("--models", type=lambda s: [m for m in s.split(",") if m], default=MODELS)
        if name == "predict":
            p.add_argument("--merge", action="store_true")
        if name in ("plan", "ids"):
            p.add_argument("--status", choices=("pending", "measure"), default="pending")
            p.add_argument("--reason")
            p.add_argument("--append", action="store_true")
            p.add_argument("--plan", type=Path, default=PLAN)
    args = parser.parse_args(argv)
    handlers = {
        "download": cmd_download,
        "select": cmd_select,
        "predict": cmd_predict,
        "evidence": cmd_evidence,
        "plan": cmd_plan,
        "ids": cmd_plan,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
