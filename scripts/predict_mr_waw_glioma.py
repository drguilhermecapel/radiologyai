#!/usr/bin/env python3
"""Sub-regiões de glioma do ``monai-brats`` no WAW-Glioma: seleção, referência, predição, evidência.

Conjunto: WAW-Glioma, "Multiparametric MRI, manual segmentations, radiomics and molecular
profiles of diffuse gliomas" (Bartnik et al., Medical University of Warsaw), Zenodo 22205631
(v3, 01/09/2026; conceito 15621811), CC BY 4.0, acesso aberto por HTTPS, sem cadastro. São 192
adultos com glioma difuso (OMS CNS5, graus 2 a 4), 156 exames pré-operatórios e 161
pós-operatórios; o arquivo co-registrado pré-operatório e as máscaras pré-operatórias cobrem 152
exames, um por paciente. As imagens co-registradas (T1n, T1c, T2w, T2f) já estão na grade do
BraTS (240 x 240 x 155, 1 mm, afim diag(-1, -1, 1) com origem (0, 239, 0)), sem crânio
(SynthStrip) e co-registradas pelo fluxo FL-PoST/FeTS; as máscaras ficam na mesma grade.

Arquivos usados (md5 e tamanho da API do Zenodo)::

    3_1_preop_masks.zip             1.982.029 bytes  md5 cca9e9da6d7cc4a06e0c31bebb86b592
    2_1_preop_scans_coreg_meta.csv    200.644 bytes  md5 39b5d0e2ff1a3f522f80ab4842fa511f
    1_0_clinical_molecular_data.csv    23.110 bytes  md5 7dd4f66797b768853898e77de76cda44
    2_1_preop_scans_coreg.zip   3.164.137.716 bytes  md5 0d24a3a2c76bc6fa9b5b6468679676b1

O último (imagens) só é baixado para a predição (``download --images``).

Subcomandos
-----------
``download``   baixa máscaras, metadados e tabela clínica (``--images``: também as imagens) e
               confere tamanho e md5.
``select``     um exame por paciente -> ``selection.csv`` (exame pré-operatório de menor
               índice com máscara e as quatro sequências no metadado do arquivo co-registrado).
``reference``  só o PADRÃO DE REFERÊNCIA: grade, afim, rótulos e volume de cada sub-região.
               Grava ``reference.json`` (fora do git). Imprime só contagens e agregados.
``predict``    ``monai-brats`` pelo registro do produto (recusa enquanto o manifesto não
               estiver ``available``); grava as três máscaras previstas por caso. Retomável.
``evidence``   ``evidence_{wt,tc,et}.parquet`` com o Dice por paciente (coluna ``dice``) e
               ``descriptive.parquet`` (casos fora das populações). Nenhuma métrica agregada.

Regras PRÉ-ESPECIFICADAS (02/01/2027, antes de qualquer predição no WAW-Glioma)
------------------------------------------------------------------------------
* Sub-regiões pela convenção do BraTS sobre os rótulos do WAW (FL-PoST/FeTS 2.0): 1 núcleo
  necrótico, 2 anormalidade FLAIR, 3 realce, 4 leito de ressecção. TC = 1 U 3, WT = 1 U 2 U 3,
  ET = 3; o rótulo 4 fica fora das três (não ocorre em nenhuma máscara pré-operatória).
* Predição: os três canais do bundle (0 TC, 1 WT, 2 ET) após sigmoide e limiar 0,5 do próprio
  bundle, sem a conversão para mapa de rótulos único do ``inference.json``; o adaptador deve
  expor cada região com o nome ``TC``, ``WT`` ou ``ET``.
* População de cada item: pacientes com volume da sub-região >= 0,1 mL na referência.
  Sub-região ausente (0 voxel) ou indeterminada (0 < volume < 0,1 mL) fica fora do Dice e
  entra só na análise descritiva (volume previsto).
* Dice por paciente na grade do arquivo co-registrado; abstenção, erro, recusa do carregador
  ou predição vazia valem 0 e ficam no denominador. Barra: Dice médio >= 0,85 por sub-região.
* Unidade = paciente (id do WAW); um exame por paciente.

Contagem só da referência, sem modelo (02/01/2027)
-------------------------------------------------
152 pacientes, 152 exames pré-operatórios (índice 0), todos com máscara e as quatro sequências
na mesma grade e afim; rótulos {1, 2, 3} em 81, {2, 3} em 42, {2} em 26 e {1, 2} em 3; nenhum
rótulo 4. WT >= 0,1 mL em 152; TC >= 0,1 mL em 116 (26 ausentes, 10 indeterminados); ET
>= 0,1 mL em 112 (29 ausentes, 11 indeterminados). Limites de tercil (mL): WT 42,128 e
103,362; TC 6,244 e 27,597; ET 4,755 e 20,324.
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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DATA = Path("/root/medai-cache/datasets/waw-glioma/zenodo-22205631")
EXTRACTED = DATA / "extracted"
OUT = Path("/root/medai-cache/eval-preds/monai-brats/waw-glioma")
WEIGHTS = Path("/root/medai-cache/weights/registry")
RECORD = 22205631
ZENODO_FILE = "https://zenodo.org/api/records/{record}/files/{name}/content"
MASKS_ZIP = "3_1_preop_masks.zip"
COREG_META = "2_1_preop_scans_coreg_meta.csv"
CLINICAL = "1_0_clinical_molecular_data.csv"
IMAGES_ZIP = "2_1_preop_scans_coreg.zip"
FILES: dict[str, tuple[int, str]] = {
    MASKS_ZIP: (1982029, "cca9e9da6d7cc4a06e0c31bebb86b592"),
    COREG_META: (200644, "39b5d0e2ff1a3f522f80ab4842fa511f"),
    CLINICAL: (23110, "7dd4f66797b768853898e77de76cda44"),
    IMAGES_ZIP: (3164137716, "0d24a3a2c76bc6fa9b5b6468679676b1"),
}
MODEL_ID = "monai-brats"
SEQUENCES = ("t1c", "t1n", "t2w", "t2f")
# papel do manifesto (inputs.roles) para cada sequência do WAW; T1c = pós-contraste tardio
ROLES = {"t1c": "t1c", "t1n": "t1", "t2w": "t2", "t2f": "flair"}
REGIONS: dict[str, tuple[int, ...]] = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
KNOWN_LABELS = frozenset({0, 1, 2, 3, 4})
GRID = (240, 240, 155)
AFFINE_ATOL = 1e-3
MIN_ML = 0.1
CLASSES = ("present", "absent", "indeterminate")
STATUSES = ("eligible", "incomplete", "geometry", "nonstandard")
# contagem do item (caveat da referência), feita antes de qualquer predição
PLAN_STATUS = {"eligible": 152, "incomplete": 0, "geometry": 0, "nonstandard": 0}
PLAN_REGIONS = {
    "WT": {"present": 152, "absent": 0, "indeterminate": 0},
    "TC": {"present": 116, "absent": 26, "indeterminate": 10},
    "ET": {"present": 112, "absent": 29, "indeterminate": 11},
}

_MASK = re.compile(r"^preop_masks/(\d+)/(\d+)_(\d+)_tumor_mask_pre\.nii\.gz$")
_IMAGE = re.compile(r"^(?:.*/)?(\d+)_(\d+)_brain_(t1c|t1n|t2w|t2f)\.nii\.gz$")


def parse_mask_member(name: str) -> tuple[str, int] | None:
    """``(paciente, exame)`` de uma máscara pré-operatória do zip; None para o resto."""
    m = _MASK.match(name)
    if not m or m.group(1) != m.group(2):
        return None
    return m.group(1), int(m.group(3))


def parse_image_name(name: str) -> tuple[str, int, str] | None:
    """``(paciente, exame, sequência)`` de um NIfTI co-registrado (nome ou membro do zip)."""
    m = _IMAGE.match(name)
    if not m:
        return None
    if "/" in name:
        parent = name.rsplit("/", 2)[-2]
        if parent.isdigit() and parent != m.group(1):
            return None
    return m.group(1), int(m.group(2)), m.group(3)


# --------------------------------------------------------------------------- download
def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(name: str, attempts: int = 8) -> Path:
    size, md5 = FILES[name]
    target = DATA / name
    if target.is_file() and target.stat().st_size == size and md5_file(target) == md5:
        return target
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".partial.{name}")
    url = ZENODO_FILE.format(record=RECORD, name=name)
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 22)
        except urllib.error.HTTPError as exc:  # 429 do Zenodo: espera e tenta de novo
            if exc.code != 429 or attempt == attempts - 1:
                raise
            time.sleep(60 * (attempt + 1))
            continue
        if tmp.stat().st_size == size and md5_file(tmp) == md5:
            tmp.replace(target)
            return target
        time.sleep(60 * (attempt + 1))
    raise SystemExit(f"{name}: tamanho/md5 não conferem com o Zenodo {RECORD}")


def download(images: bool) -> list[Path]:
    names = [MASKS_ZIP, COREG_META, CLINICAL] + ([IMAGES_ZIP] if images else [])
    return [_fetch(name) for name in names]


def safe_extract(zip_path: Path, dest: Path, members: list[str] | None = None) -> None:
    """Extrai recusando caminho absoluto ou com ``..`` (zip de terceiros não é confiável)."""
    import zipfile

    with zipfile.ZipFile(zip_path) as z:
        names = members if members is not None else z.namelist()
        for name in names:
            if name.startswith("/") or ".." in Path(name).parts:
                raise SystemExit(f"{zip_path.name}: membro inseguro {name!r}")
        z.extractall(dest, members=names)  # CRC-32 conferido pelo zipfile


# --------------------------------------------------------------------------- seleção
def select_rows(mask_members: list[str], image_names: list[str]) -> list[dict[str, Any]]:
    """Um exame por paciente: o pré-operatório de menor índice com máscara (sem troca)."""
    masks: dict[str, dict[int, str]] = {}
    for name in mask_members:
        parsed = parse_mask_member(name)
        if parsed:
            masks.setdefault(parsed[0], {})[parsed[1]] = name
    seqs: dict[tuple[str, int], set[str]] = {}
    for name in image_names:
        parsed_image = parse_image_name(name)
        if parsed_image:
            pid, exam, seq = parsed_image
            seqs.setdefault((pid, exam), set()).add(seq)
    rows = []
    for pid in sorted(masks, key=int):
        exam = min(masks[pid])
        present = seqs.get((pid, exam), set())
        rows.append(
            {
                "patient_id": pid,
                "exam": exam,
                "n_preop_masks": len(masks[pid]),
                "mask_member": masks[pid][exam],
                "sequences": ";".join(s for s in SEQUENCES if s in present),
                "complete": all(s in present for s in SEQUENCES),
            }
        )
    return rows


def _coreg_meta() -> dict[str, dict[str, str]]:
    with (DATA / COREG_META).open(encoding="utf-8-sig") as fh:
        return {row["file_name"]: row for row in csv.DictReader(fh)}


def write_selection() -> Path:
    import zipfile

    with zipfile.ZipFile(DATA / MASKS_ZIP) as z:
        rows = select_rows(z.namelist(), list(_coreg_meta()))
    safe_extract(DATA / MASKS_ZIP, EXTRACTED, [r["mask_member"] for r in rows])
    path = DATA / "selection.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _selection() -> list[dict[str, str]]:
    with (DATA / "selection.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- referência
def region_masks(labels: Any) -> dict[str, Any]:
    """Máscaras booleanas WT, TC e ET de um mapa de rótulos do WAW (rótulo 4 fora de todas)."""
    import numpy as np

    arr = np.asarray(labels)
    return {region: np.isin(arr, codes) for region, codes in REGIONS.items()}


def classify(volume_ml: float, voxels: int) -> str:
    if voxels == 0:
        return "absent"
    return "present" if volume_ml >= MIN_ML else "indeterminate"


def reference_facts(labels: Any, affine: Any, inputs: dict[str, tuple[Any, Any]]) -> dict[str, Any]:
    """Fatos de um caso: estado, rótulos e volume/classe por sub-região.

    ``inputs`` traz ``(forma, afim)`` de cada sequência (do metadado do arquivo), conferidos
    contra a máscara.
    """
    import numpy as np

    arr = np.asarray(labels)
    aff = np.asarray(affine, dtype=np.float64)
    values = {int(v) for v in np.unique(arr)}
    same_grid = arr.shape == GRID and all(
        tuple(int(s) for s in shape) == arr.shape
        and np.allclose(np.asarray(a, dtype=np.float64), aff, atol=AFFINE_ATOL)
        for shape, a in inputs.values()
    )
    if set(inputs) != set(SEQUENCES):
        status = "incomplete"
    elif not same_grid:
        status = "geometry"
    elif not values <= KNOWN_LABELS or not np.array_equal(arr, np.round(arr)):
        status = "nonstandard"
    else:
        status = "eligible"
    voxel_ml = float(abs(np.linalg.det(aff[:3, :3]))) / 1000.0
    facts: dict[str, Any] = {
        "status": status,
        "labels": sorted(v for v in values if v),
        "voxel_ml": voxel_ml,
    }
    for region, mask in region_masks(arr).items():
        voxels = int(np.count_nonzero(mask))
        volume = voxels * voxel_ml
        facts[f"{region.lower()}_ml"] = volume
        facts[f"{region.lower()}_class"] = classify(volume, voxels)
    return facts


def region_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    eligible = [r for r in rows if r["status"] == "eligible"]
    return {
        region: {c: sum(r[f"{region.lower()}_class"] == c for r in eligible) for c in CLASSES}
        for region in REGIONS
    }


def tertile_edges(volumes: list[float]) -> list[float]:
    import numpy as np

    return [round(float(x), 3) for x in np.percentile(volumes, [100 / 3, 200 / 3])]


def tertile(volume: float, edges: list[float]) -> int:
    return 1 + sum(volume > e for e in edges)


def _meta_geometry(row: dict[str, str]) -> tuple[Any, Any]:
    return json.loads(row["shape"]), json.loads(row["affine"])


def reference() -> Path:
    import nibabel as nib

    meta = _coreg_meta()
    rows = []
    for sel in _selection():
        pid, exam = sel["patient_id"], int(sel["exam"])
        row: dict[str, Any] = {"patient_id": pid, "exam": exam}
        inputs = {}
        for seq in SEQUENCES:
            name = f"{pid}_{exam}_brain_{seq}.nii.gz"
            if name in meta:
                inputs[seq] = _meta_geometry(meta[name])
                row[f"field_{seq}"] = meta[name].get("FieldStrengthLabel") or ""
        img = nib.load(str(EXTRACTED / sel["mask_member"]))
        row.update(reference_facts(img.dataobj, img.affine, inputs))
        row["field_strength"] = row.get("field_t1c", "")
        rows.append(row)
    status = {k: sum(r["status"] == k for r in rows) for k in STATUSES}
    counts = region_counts(rows)
    edges = {
        region: tertile_edges(
            [r[f"{region.lower()}_ml"] for r in rows if r[f"{region.lower()}_class"] == "present"]
        )
        for region in REGIONS
    }
    label_sets: dict[str, int] = {}
    for r in rows:
        key = ",".join(str(v) for v in r["labels"])
        label_sets[key] = label_sets.get(key, 0) + 1
    summary = {
        "n_patients": len(rows),
        "status": status,
        "regions": counts,
        "matches_plan": status == PLAN_STATUS and counts == PLAN_REGIONS,
        "tertile_edges_ml": edges,
        "label_sets": label_sets,
        "field_strength": {
            f: sum(r["field_strength"] == f for r in rows)
            for f in sorted({r["field_strength"] for r in rows})
        },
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
def regions_from_labelmaps(labelmaps: Any) -> dict[str, Any]:
    """Máscaras previstas por região a partir dos mapas do adaptador (nomes TC, WT, ET).

    Cada região é a união dos códigos com esse nome em qualquer mapa; região ausente é erro
    (o contrato do adaptador ainda não existe e não é adivinhado).
    """
    import numpy as np

    out: dict[str, Any] = {}
    for region in REGIONS:
        parts = [
            np.isin(np.asarray(lm.array), [k for k, v in lm.labels.items() if v == region])
            for lm in labelmaps
            if region in lm.labels.values()
        ]
        if not parts:
            raise RuntimeError(f"região {region} ausente da saída do adaptador")
        out[region] = np.logical_or.reduce(parts)
    return out


def to_product_grid(arr_xyz: Any) -> Any:
    """Arranjo NIfTI -> grade do ``ImageData.pixels`` de ``load_nifti`` (transposição 2,1,0)."""
    import numpy as np

    return np.ascontiguousarray(np.transpose(arr_xyz, (2, 1, 0)))


def image_path(pid: str, exam: int, seq: str) -> Path:
    hits = sorted(EXTRACTED.glob(f"**/{pid}_{exam}_brain_{seq}.nii.gz"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{pid}_{exam}_brain_{seq}.nii.gz: {len(hits)} arquivos")
    return hits[0]


def clinical_ages(path: Path) -> dict[str, float]:
    """Idade por paciente da tabela clínica (separador ``;``; ``-`` ou vazio = sem idade).

    Emenda de 02/01/2027, antes de qualquer predição: o manifesto exige idade adulta
    (``adult_only``) e NIfTI não traz idade, então sem isto todo caso se absteria por
    ``unvalidated_population``. A idade vem da tabela clínica publicada; paciente sem
    idade na tabela segue sem idade e se abstém (Dice 0 pela regra).
    """
    import csv

    ages: dict[str, float] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for rec in csv.DictReader(fh, delimiter=";"):
            raw = (rec.get("age") or "").strip()
            try:
                ages[str(rec["id"]).strip()] = float(raw)
            except ValueError:
                continue
    return ages


def predict_one(pid: str, exam: int, model: Any, age_years: float | None = None) -> dict[str, Any]:
    import numpy as np

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.types import Modality
    from radiologyai.catalog.schema import ExamType

    t0 = time.monotonic()
    try:
        images = tuple(
            load_nifti(
                image_path(pid, exam, seq), modality=Modality.MR, patient_age_years=age_years
            )
            for seq in SEQUENCES
        )
    except Exception as exc:  # noqa: BLE001 - recusa do carregador: Dice 0 pela regra
        return {"case_id": pid, "stage": "loader", "error": f"{type(exc).__name__}: {exc}"}
    inputs = ModelInputs(
        images=images,
        exam_type=ExamType.MR_BRAIN,
        roles={ROLES[seq]: i for i, seq in enumerate(SEQUENCES)},
    )
    row: dict[str, Any] = {
        "case_id": pid,
        **{f"input_sha256_{seq}": img.sha256 for seq, img in zip(SEQUENCES, images, strict=True)},
    }
    qa = model.applicability(inputs)
    if not qa.applicable:
        row["abstention"] = ",".join(r.value for r in qa.reasons)
        return row
    out = model.predict(inputs)
    regions = regions_from_labelmaps(out.labelmaps)
    masks = OUT / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    shape = next(iter(regions.values())).shape
    np.savez_compressed(
        masks / f"{pid}.npz",
        shape=np.asarray(shape),
        **{region.lower(): np.packbits(mask) for region, mask in regions.items()},
    )
    row.update({f"pred_voxels_{r.lower()}": int(m.sum()) for r, m in regions.items()})
    row["warnings"] = " | ".join(out.warnings)
    row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def predict(only: list[str], weights_dir: Path) -> None:
    from radiologyai.analysis.registry import Registry
    from radiologyai.config.settings import Settings

    ref = _reference()
    if not ref["summary"]["matches_plan"]:
        raise SystemExit("contagem da referência difere do plano; emende antes de predizer")
    registry = Registry(weights_dir=weights_dir, settings=Settings(weights_dir=weights_dir))
    if registry.manifest(MODEL_ID).status != "available":
        raise SystemExit(
            f"{MODEL_ID} ainda não está available no manifesto; a predição só roda pelo "
            "registro do produto, com pesos fixados e execução real fora do WAW-Glioma"
        )
    eligible = [(r["patient_id"], int(r["exam"])) for r in ref["rows"] if r["status"] == "eligible"]
    if only:
        eligible = [c for c in eligible if c[0] in set(only)]
    rows_dir = OUT / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    ages = clinical_ages(DATA / CLINICAL)
    try:
        model = registry.load(MODEL_ID)
        for pid, exam in eligible:
            if (rows_dir / f"{pid}.json").is_file():
                continue
            try:
                row = predict_one(pid, exam, model, ages.get(pid))
            except BaseException as exc:  # noqa: BLE001 - registrado como erro do caso
                if isinstance(exc, KeyboardInterrupt):
                    raise
                row = {"case_id": pid, "stage": "run", "error": f"{type(exc).__name__}: {exc}"}
            (rows_dir / f"{pid}.json").write_text(
                json.dumps(row, indent=1, default=str), encoding="utf-8"
            )
            print(json.dumps({k: row.get(k) for k in ("case_id", "stage", "error")}), flush=True)
    finally:
        registry.unload_all()


# --------------------------------------------------------------------------- evidência
def dice(pred: Any, ref: Any) -> float:
    """Dice de duas máscaras booleanas; NaN se as duas estão vazias."""
    import numpy as np

    denom = int(np.count_nonzero(pred)) + int(np.count_nonzero(ref))
    if denom == 0:
        return float("nan")
    return 2.0 * int(np.count_nonzero(np.logical_and(pred, ref))) / denom


def case_status(pred_row: dict[str, Any], pred: Any | None) -> str:
    if pred_row.get("error"):
        return "loader_refused" if pred_row.get("stage") == "loader" else "error"
    if pred is None:
        return "abstained" if pred_row.get("abstention") else "no_row"
    return "ok" if pred.any() else "empty_prediction"


def region_record(
    region: str, facts: dict[str, Any], pred_row: dict[str, Any], pred: Any | None, ref: Any
) -> dict[str, Any]:
    """Linha de um paciente para uma sub-região; só a população (>= 0,1 mL) recebe Dice.

    Abstenção, erro, recusa ou predição vazia valem Dice 0 (regra pré-especificada).
    """
    import numpy as np

    key = region.lower()
    status = case_status(pred_row, pred)
    record: dict[str, Any] = {
        "case_id": facts["patient_id"],
        "patient_id": facts["patient_id"],
        # Exigido pelo executor do plano; um exame pré-operatório por paciente.
        "image_id": f"{facts['patient_id']}_{facts['exam']}",
        "region": region,
        "status": status,
        "ref_class": facts[f"{key}_class"],
        "ref_ml": facts[f"{key}_ml"],
        "pred_ml": (
            float(np.count_nonzero(pred)) * facts["voxel_ml"] if pred is not None else None
        ),
        "field_strength": facts.get("field_strength", ""),
    }
    if facts[f"{key}_class"] == "present":
        if not np.any(ref):
            raise SystemExit(f"{facts['patient_id']}: referência {region} vazia na população")
        d = dice(pred, ref) if status == "ok" else 0.0
        record["dice"] = 0.0 if np.isnan(d) else float(d)
    return record


def _load_pred(pid: str) -> dict[str, Any] | None:
    import numpy as np

    path = OUT / "masks" / f"{pid}.npz"
    if not path.is_file():
        return None
    z = np.load(path)
    shape = tuple(int(s) for s in z["shape"])
    n = int(np.prod(shape))
    return {r: np.unpackbits(z[r.lower()])[:n].reshape(shape).astype(bool) for r in REGIONS}


def evidence() -> list[Path]:
    import nibabel as nib
    import pandas as pd

    ref = _reference()
    facts = {r["patient_id"]: r for r in ref["rows"] if r["status"] == "eligible"}
    sel = {s["patient_id"]: s for s in _selection()}
    edges = ref["summary"]["tertile_edges_ml"]
    rows_dir = OUT / "rows"
    records: dict[str, list[dict[str, Any]]] = {r: [] for r in REGIONS}
    for pid, f in facts.items():
        row_path = rows_dir / f"{pid}.json"
        pred_row = json.loads(row_path.read_text(encoding="utf-8")) if row_path.is_file() else {}
        preds = _load_pred(pid) if not pred_row.get("error") else None
        labels = to_product_grid(
            nib.load(str(EXTRACTED / sel[pid]["mask_member"])).get_fdata(dtype="float32")
        )
        refs = region_masks(labels)
        for region in REGIONS:
            pred = preds[region] if preds is not None else None
            if pred is not None and pred.shape != refs[region].shape:
                raise SystemExit(f"{pid}: predição {pred.shape} vs referência {labels.shape}")
            rec = region_record(region, f, pred_row, pred, refs[region])
            if "dice" in rec:
                rec["volume_tertile"] = tertile(rec["ref_ml"], edges[region])
            records[region].append(rec)
    paths = []
    for region, recs in records.items():
        population = [r for r in recs if "dice" in r]
        expected = PLAN_REGIONS[region]["present"]
        if len(population) != expected:
            raise SystemExit(f"{region}: {len(population)} de {expected} pacientes na população")
        path = OUT / f"evidence_{region.lower()}.parquet"
        pd.DataFrame(population).to_parquet(path, index=False)
        paths.append(path)
    rest = [r for recs in records.values() for r in recs if "dice" not in r]
    descriptive = OUT / "descriptive.parquet"
    pd.DataFrame(rest).to_parquet(descriptive, index=False)
    print(f"gravados: {[p.name for p in paths]} e {descriptive.name} ({len(rest)} linhas)")
    return [*paths, descriptive]


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--images", action="store_true", help="também as imagens (3,2 GB)")
    for name in ("select", "reference", "evidence"):
        sub.add_parser(name)
    p = sub.add_parser("predict")
    p.add_argument("--weights-dir", type=Path, default=WEIGHTS)
    p.add_argument("--one", action="append", default=[])
    args = parser.parse_args()
    if args.cmd == "download":
        print(download(args.images))
    elif args.cmd == "select":
        print(write_selection())
    elif args.cmd == "reference":
        print(reference())
    elif args.cmd == "predict":
        if not any(EXTRACTED.glob("**/*_brain_t1c.nii.gz")):
            safe_extract(_fetch(IMAGES_ZIP), EXTRACTED)
        predict(args.one, args.weights_dir)
    elif args.cmd == "evidence":
        print(evidence())
    return 0


if __name__ == "__main__":
    sys.exit(main())
