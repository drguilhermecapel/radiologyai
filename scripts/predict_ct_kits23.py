#!/usr/bin/env python
"""KiTS23 (treino público): cistos renais do TotalSegmentator contra a referência do desafio.

Subcomandos::

    predict_ct_kits23.py select          # selection.csv: os 489 casos na revisão fixada do HF
    predict_ct_kits23.py download-ref    # baixa só as 489 segmentações (sha256 conferido)
    predict_ct_kits23.py reference       # máscara de cisto (rótulo 3) na grade da TC; fatos
    predict_ct_kits23.py ts-projections  # projeções das 1939 TC do TotalSegmentator v3 (fluxo)
    predict_ct_kits23.py lineage         # cada TC do KiTS23 contra as 1939 do TS v3 (NCC)
    predict_ct_kits23.py predict         # adaptador REAL por caso; a TC é apagada depois
    predict_ct_kits23.py evidence        # Dice por caso -> evidence.parquet (segmentation)

Regras pré-especificadas: item ``totalseg-kidney-cysts@kits23`` de
``evidence/measured/plan.yaml`` e datasheet ``docs/datasheets/kits23.md``.

As TC (42 GB) não ficam em disco: ``predict`` e ``lineage`` baixam cada uma para um diretório
temporário, conferem o sha256 contra o LFS da revisão fixada, usam e apagam. Ficam só o
sha256, a máscara prevista (``masks/``), a linha por caso (``rows/``) e as projeções de
linhagem (``DATA/kits_proj/``).

Grade: a segmentação do KiTS23 tem a mesma forma e a mesma afim do cabeçalho da TC
(conferido caso a caso em ``reference`` contra o cabeçalho lido por Range em ``select``). O
carregador do produto (``load_nifti``) transpõe o arranjo NIfTI (2, 1, 0); referência e
predição ficam nessa grade (a do ``ImageData.pixels``), com a mesma forma.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import sys
import time
import urllib.request
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import predict_ct_crlm as crlm  # noqa: E402 - fluxo de zip, máscaras compactadas, lesões
import predict_ct_plethora as shared  # noqa: E402 - projeções, NCC e Dice da linhagem

DATA = Path("/root/medai-cache/datasets/kits23")
OUT = Path("/root/medai-cache/eval-preds/totalseg-kidney_cysts/kits23")

HF_REPO = "neheller/KiTS-Challenge-Imaging"
HF_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"  # lastModified 2026-05-13T22:30:40Z
HF_API = f"https://huggingface.co/api/datasets/{HF_REPO}/revision/{HF_REVISION}?blobs=true"
HF_RESOLVE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/"
# definição dos rótulos (kits23/configuration/labels.py) e lista de casos de treino
GITHUB_REPO = "https://github.com/neheller/kits23"
GITHUB_COMMIT = "c1088353084c17b8882a11db71429e7c022b7785"  # 2026-05-13, imagens -> HF
CASE_NUMBERS = (*range(0, 300), *range(400, 589))
N_EXPECTED = 489
LABEL_KIDNEY, LABEL_TUMOR, LABEL_CYST = 1, 2, 3
MIN_CYST_ML = 0.1  # mesmo limiar do ponto de operação do manifesto
# contagem do item (caveat 1), feita antes de qualquer inferência; reference() confere
PLAN_COUNTS = {"cyst": 241, "no_cyst": 241, "indeterminate": 7}
FIRST_NEW_BLOCK = 300  # casos 0-299: KiTS19/21; 400-588: acréscimos do KiTS23

MODEL_ID = "totalseg-kidney-cysts"
UPSTREAM_ID = "totalseg-total-3mm"
LABEL_KEY = "kidney_cyst"

TS_ZIP_URL = (
    "https://zenodo.org/api/records/22688904/files/Totalsegmentator_dataset_v300.zip/content"
)
TS_ZIP_BYTES = 37415622057
TS_ZIP_MD5 = "0728beea76475e92cdb3160e228265d1"
N_TS_CT = 1939
STRUCT26 = (3, 3, 3)


# --------------------------------------------------------------------------- rede
def _urlopen(url: str, *, headers: dict[str, str] | None = None, timeout: int = 120) -> Any:
    req = urllib.request.Request(url, headers=headers or {})  # noqa: S310 - URL fixa
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310


def _get_bytes(url: str, *, headers: dict[str, str] | None = None, attempts: int = 6) -> bytes:
    for attempt in range(attempts):
        try:
            with _urlopen(url, headers=headers) as resp:
                return bytes(resp.read())
        except OSError as exc:
            if attempt == attempts - 1:
                raise SystemExit(f"{url}: {exc}") from exc
            time.sleep(10 * (attempt + 1))
    raise AssertionError("inalcançável")


def download(url: str, dest: Path, sha256: str, size: int, attempts: int = 5) -> str:
    """Baixa ``url`` em ``dest`` (via ``.partial``) e confere tamanho e sha256 do LFS."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".partial.{dest.name}")
    for attempt in range(attempts):
        digest = hashlib.sha256()
        n = 0
        try:
            with _urlopen(url, timeout=600) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(1 << 22):
                    digest.update(chunk)
                    fh.write(chunk)
                    n += len(chunk)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            if attempt == attempts - 1:
                raise SystemExit(f"{url}: download falhou: {exc}") from exc
            time.sleep(15 * (attempt + 1))
            continue
        if n != size or digest.hexdigest() != sha256:
            tmp.unlink(missing_ok=True)
            raise SystemExit(
                f"{url}: {n} bytes sha256 {digest.hexdigest()}; fixado {size} {sha256}"
            )
        tmp.replace(dest)
        return sha256
    raise AssertionError("inalcançável")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- seleção
def case_id(number: int) -> str:
    return f"case_{number:05d}"


def block(case: str) -> str:
    """Bloco pré-especificado: 0-299 (KiTS19/21, corticomedular) contra os demais."""
    return "0-299" if int(case.split("_")[1]) < FIRST_NEW_BLOCK else "400-588"


def header_from_gz_prefix(raw: bytes) -> dict[str, Any]:
    """Cabeçalho NIfTI-1 a partir dos primeiros bytes de um ``.nii.gz`` (leitura por Range)."""
    import nibabel as nib

    hdr_bytes = zlib.decompressobj(31).decompress(raw)[:352]
    if len(hdr_bytes) < 348:
        raise SystemExit("prefixo curto demais para o cabeçalho NIfTI")
    nib_any: Any = nib
    hdr: Any = nib_any.Nifti1Header.from_fileobj(io.BytesIO(hdr_bytes))
    return {
        "shape": [int(v) for v in hdr.get_data_shape()],
        "zooms": [float(v) for v in hdr.get_zooms()],
        "affine": [[float(v) for v in r] for r in hdr.get_best_affine()],
        "dtype": str(hdr.get_data_dtype()),
        "sform_code": int(hdr["sform_code"]),
        "qform_code": int(hdr["qform_code"]),
    }


def select() -> list[dict[str, Any]]:
    """Os 489 casos de treino na revisão fixada; ``interpolated/`` nunca entra."""
    meta = json.loads(_get_bytes(HF_API))
    if meta.get("sha") != HF_REVISION:
        raise SystemExit(f"API devolveu a revisão {meta.get('sha')}; fixada {HF_REVISION}")
    files = {s["rfilename"]: s for s in meta["siblings"]}
    wanted = {case_id(n) for n in CASE_NUMBERS}
    for folder in ("images", "segmentations"):
        found = {f.split("/")[1][: -len(".nii.gz")] for f in files if f.startswith(f"{folder}/")}
        if found != wanted:
            raise SystemExit(f"{folder}/: {len(found)} casos; diferença {sorted(found ^ wanted)}")
    rows = []
    for n in CASE_NUMBERS:
        case = case_id(n)
        img, seg = files[f"images/{case}.nii.gz"], files[f"segmentations/{case}.nii.gz"]
        url = HF_RESOLVE + img["rfilename"]
        head = header_from_gz_prefix(_get_bytes(url, headers={"Range": "bytes=0-16383"}))
        rows.append(
            {
                "case_id": case,
                "block": block(case),
                "image_url": url,
                "image_bytes": int(img["lfs"]["size"]),
                "image_sha256": img["lfs"]["sha256"],
                "seg_url": HF_RESOLVE + seg["rfilename"],
                "seg_bytes": int(seg["lfs"]["size"]),
                "seg_sha256": seg["lfs"]["sha256"],
                "hf_revision": HF_REVISION,
                "image_shape": json.dumps(head["shape"]),
                "image_zooms": json.dumps(head["zooms"]),
                "image_affine": json.dumps(head["affine"]),
                "image_dtype": head["dtype"],
                "image_sform_code": head["sform_code"],
                "image_qform_code": head["qform_code"],
            }
        )
        if len(rows) % 50 == 0:
            print(f"cabeçalhos {len(rows)}/{N_EXPECTED}", flush=True)
    if len(rows) != N_EXPECTED:
        raise SystemExit(f"{len(rows)} casos; esperados {N_EXPECTED}")
    return rows


def write_selection() -> Path:
    rows = select()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "selection.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    source = {
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "hf_api": HF_API,
        "github_repo": GITHUB_REPO,
        "github_commit": GITHUB_COMMIT,
        "n_cases": len(rows),
        "images_bytes_total": sum(int(r["image_bytes"]) for r in rows),
        "segmentations_bytes_total": sum(int(r["seg_bytes"]) for r in rows),
        "labels": {"1": "kidney", "2": "tumor", "3": "cyst"},
    }
    (OUT / "source.json").write_text(json.dumps(source, indent=1), encoding="utf-8")
    return path


def _selection() -> list[dict[str, str]]:
    with (OUT / "selection.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def seg_path(case: str) -> Path:
    return DATA / "segmentations" / f"{case}.nii.gz"


def download_ref() -> Path:
    """Só as segmentações (referência), com o sha256 do LFS conferido e registrado."""
    record: dict[str, Any] = {}
    for row in _selection():
        case, target = row["case_id"], seg_path(row["case_id"])
        if not (target.is_file() and _sha256_file(target) == row["seg_sha256"]):
            download(row["seg_url"], target, row["seg_sha256"], int(row["seg_bytes"]))
        record[case] = {"sha256": row["seg_sha256"], "bytes": int(row["seg_bytes"])}
    path = DATA / "segmentations" / "sha256.json"
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- referência
def classify(cyst_voxels: int, cyst_ml: float) -> str:
    """População do item: cisto >= 0,1 mL; sem nenhum voxel; ou indeterminado (fora)."""
    if cyst_voxels == 0:
        return "no_cyst"
    return "cyst" if cyst_ml >= MIN_CYST_ML else "indeterminate"


def population_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = dict.fromkeys(PLAN_COUNTS, 0)
    for r in rows:
        counts[r["ref_class"]] += 1
    return counts


def to_product_grid(arr_xyz: Any) -> Any:
    """Arranjo NIfTI -> grade do ``ImageData.pixels`` de ``load_nifti`` (transposição 2,1,0)."""
    import numpy as np

    return np.ascontiguousarray(np.transpose(arr_xyz, (2, 1, 0)))


def reference_case(path: Path, sel: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Máscaras (cisto, tumor, rim) na grade do produto e fatos da referência de um caso.

    A segmentação precisa ter a forma e a afim do cabeçalho da TC (lidos em ``select``);
    qualquer divergência interrompe, porque a máscara não estaria na grade da imagem.
    """
    import nibabel as nib
    import numpy as np
    from scipy.ndimage import label

    img: Any = nib.load(str(path))
    shape = [int(v) for v in img.shape]
    if shape != json.loads(sel["image_shape"]):
        raise SystemExit(f"{path}: forma {shape} difere da TC {sel['image_shape']}")
    if not np.allclose(img.affine, np.asarray(json.loads(sel["image_affine"])), atol=1e-4):
        raise SystemExit(f"{path}: afim difere da TC")
    lab = np.asarray(img.dataobj)
    values = set(np.unique(lab).tolist())
    if not values <= {0, LABEL_KIDNEY, LABEL_TUMOR, LABEL_CYST}:
        raise SystemExit(f"{path}: rótulos inesperados {sorted(values)}")
    cyst = to_product_grid(lab == LABEL_CYST)
    tumor = to_product_grid(lab == LABEL_TUMOR)
    kidney = to_product_grid(lab == LABEL_KIDNEY)
    voxel_ml = float(abs(np.linalg.det(np.asarray(img.affine)[:3, :3]))) / 1000.0
    comp, n_comp = label(cyst, structure=np.ones(STRUCT26, dtype=bool))
    sizes = np.bincount(comp.ravel())[1:] * voxel_ml if n_comp else np.zeros(0)
    cyst_voxels = int(cyst.sum())
    cyst_ml = cyst_voxels * voxel_ml
    facts = {
        "case_id": sel["case_id"],
        "block": block(sel["case_id"]),
        "grid_matches_image_header": True,
        "shape_product_grid": list(cyst.shape),
        "voxel_ml": voxel_ml,
        "cyst_voxels": cyst_voxels,
        "cyst_ml": cyst_ml,
        "n_cyst_components": int(n_comp),
        "cyst_component_ml": sorted((round(float(s), 4) for s in sizes), reverse=True),
        "tumor_voxels": int(tumor.sum()),
        "tumor_ml": int(tumor.sum()) * voxel_ml,
        "kidney_voxels": int(kidney.sum()),
        "ref_class": classify(cyst_voxels, cyst_ml),
    }
    return {"ref": cyst, "tumor": tumor, "kidney": kidney}, facts


def tertile_edges(volumes: list[float]) -> list[float]:
    import numpy as np

    return [float(v) for v in np.quantile(np.asarray(volumes, dtype=float), [1 / 3, 2 / 3])]


def tertile(volume: float, edges: list[float]) -> int:
    return 1 + int(volume > edges[0]) + int(volume > edges[1])


def reference() -> Path:
    """``reference/<caso>.npz`` e ``reference.json`` (sem olhar o modelo)."""
    import numpy as np

    out_dir = OUT / "reference"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sel in _selection():
        case = sel["case_id"]
        path = seg_path(case)
        if _sha256_file(path) != sel["seg_sha256"]:
            raise SystemExit(f"{path}: sha256 diverge da revisão fixada; rode download-ref")
        masks, facts = reference_case(path, sel)
        packed: dict[str, Any] = {k: np.packbits(v) for k, v in masks.items()}
        np.savez_compressed(out_dir / f"{case}.npz", shape=masks["ref"].shape, **packed)
        rows.append(facts)
        if len(rows) % 50 == 0:
            print(f"referência {len(rows)}/{N_EXPECTED}", flush=True)
    counts = population_counts(rows)
    pop = [r for r in rows if r["ref_class"] == "cyst"]
    indet = [r["cyst_ml"] for r in rows if r["ref_class"] == "indeterminate"]
    summary = {
        "hf_revision": HF_REVISION,
        "n_cases": len(rows),
        "counts": counts,
        "plan_counts": PLAN_COUNTS,
        "matches_plan": counts == PLAN_COUNTS,
        "n_grid_confirmed": sum(r["grid_matches_image_header"] for r in rows),
        "min_cyst_ml_in_population": min(r["cyst_ml"] for r in pop),
        "max_cyst_ml_indeterminate": max(indet) if indet else None,
        "volume_tertile_edges_ml": tertile_edges([r["cyst_ml"] for r in pop]),
        "population_by_block": {b: sum(r["block"] == b for r in pop) for b in ("0-299", "400-588")},
        "n_cyst_components_population": sum(r["n_cyst_components"] for r in pop),
    }
    path = OUT / "reference.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if not summary["matches_plan"]:
        print("ATENÇÃO: contagem difere do item do plano; predict recusa até a emenda", flush=True)
    return path


def _reference() -> dict[str, Any]:
    return dict(json.loads((OUT / "reference.json").read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- imagem sob demanda
@contextlib.contextmanager
def case_image(sel: dict[str, str]) -> Iterator[tuple[Path, str]]:
    """Baixa a TC do caso para um temporário, confere o sha256 fixado e apaga ao sair."""
    tmp_dir = DATA / "tmp"
    target = tmp_dir / f"{sel['case_id']}.nii.gz"
    try:
        sha = download(sel["image_url"], target, sel["image_sha256"], int(sel["image_bytes"]))
        yield target, sha
    finally:
        target.unlink(missing_ok=True)
        target.with_name(f".partial.{target.name}").unlink(missing_ok=True)


# --------------------------------------------------------------------------- linhagem
def canonical_iso(img: Any, mm: float = 1.5) -> Any:
    """NIfTI qualquer -> XYZ em RAS a ``mm`` isotrópico.

    As afins do KiTS23 são permutações (IPL, eixo 0 = cortes); ``_nifti_iso`` do CRLM só
    inverte eixos de afim diagonal, então a imagem vai antes para a orientação canônica.
    """
    import nibabel as nib

    nib_any: Any = nib
    return crlm._nifti_iso(nib_any.as_closest_canonical(img), mm)


def projection_with_control(vol: Any) -> dict[str, Any]:
    """Projeções em passa-alta e as do controle positivo (mesmo caminho do CRLM/PleThora)."""
    from scipy.ndimage import zoom

    cor, sag = shared._projections(vol)
    alt = zoom(vol[1:, 1:, 1:], 1.0, order=3)
    a = alt.shape
    alt = alt[a[0] // 8 : -a[0] // 8, a[1] // 10 : -a[1] // 10, a[2] // 6 :]
    pcor, psag = shared._projections(alt)
    return {"cor": cor, "sag": sag, "pcor": pcor, "psag": psag}


def kits_proj_path(case: str) -> Path:
    return DATA / "kits_proj" / f"{case}.npz"


def cache_kits_projection(case: str, image_path: Path) -> Path:
    import nibabel as nib
    import numpy as np

    target = kits_proj_path(case)
    target.parent.mkdir(parents=True, exist_ok=True)
    proj = projection_with_control(canonical_iso(nib.load(str(image_path))))
    tmp = target.with_name(f".partial.{target.name}")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **proj)
    tmp.replace(target)
    return target


TS_PROJ = DATA / "tsv3_projections_highpass.npz"
TS_PROJ_DIR = DATA / "tsv3_proj"  # uma projeção por sujeito: retomada sem refazer
TS_STATE = DATA / "tsv3_projections_partial.json"
TS_INTEGRITY = DATA / "tsv3_integrity.json"


def _ts_state() -> dict[str, Any]:
    if TS_STATE.is_file():
        return dict(json.loads(TS_STATE.read_text(encoding="utf-8")))
    return {"offset": 0, "resumed": False, "n_members": 0, "ct_crc32": {}, "ct_shape": {}}


def _save_state(state: dict[str, Any]) -> None:
    tmp = TS_STATE.with_name(TS_STATE.name + ".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    tmp.replace(TS_STATE)


def consume_ts_stream(stream: Any, digest: Any, state: dict[str, Any]) -> None:
    """Percorre o zip do TS v3 a partir de ``state['offset']``; uma projeção por ``ct.nii.gz``.

    A projeção do sujeito é gravada antes de o estado avançar: uma queda no meio refaz no
    máximo um sujeito. O CRC32 de cada membro é conferido por ``_stream_members``; o dos
    ``ct.nii.gz`` fica registrado.
    """
    import nibabel as nib
    import numpy as np

    TS_PROJ_DIR.mkdir(parents=True, exist_ok=True)
    for name, data, next_pos in crlm._stream_members(stream, digest, int(state["offset"])):
        state["n_members"] += 1
        if name.endswith("/ct.nii.gz"):
            sid = name.split("/")[-2]
            img: Any = nib.Nifti1Image.from_bytes(zlib.decompress(data, 31))
            cor, sag = shared._projections(canonical_iso(img))
            tmp = TS_PROJ_DIR / f".partial.{sid}.npz"
            with tmp.open("wb") as fh:
                np.savez(fh, cor=cor, sag=sag)
            tmp.replace(TS_PROJ_DIR / f"{sid}.npz")
            state["ct_crc32"][sid] = f"{zlib.crc32(data):08x}"
            state["ct_shape"][sid] = [int(v) for v in img.shape]
            state["offset"] = next_pos
            _save_state(state)
            if len(state["ct_crc32"]) % 25 == 0:
                print(f"TS v3 {len(state['ct_crc32'])}/{N_TS_CT} (byte {next_pos})", flush=True)
        else:
            state["offset"] = next_pos
            if state["n_members"] % 2000 == 0:
                _save_state(state)


def _load_ts_dir() -> dict[str, Any]:
    import numpy as np

    out = {}
    for path in sorted(TS_PROJ_DIR.glob("s*.npz")):
        z = np.load(path)
        out[path.stem] = (z["cor"], z["sag"])
    return out


def ts_projections(max_attempts: int = 300) -> dict[str, Any]:
    """Projeções em passa-alta das 1939 TC do TotalSegmentator v3, lidas em fluxo do Zenodo.

    O zip (37,4 GB) não vai para o disco. Se a conexão cair ou o Zenodo responder 429, o
    estado fica em ``tsv3_projections_partial.json`` com a posição do próximo membro e a
    retomada pede só o resto (Range). O md5 do arquivo só fecha num fluxo sem interrupção.
    """
    import subprocess

    import numpy as np

    if TS_PROJ.is_file():
        return dict(np.load(TS_PROJ, allow_pickle=True)["proj"].item())
    DATA.mkdir(parents=True, exist_ok=True)
    state = _ts_state()
    if state["offset"]:
        state["resumed"] = True
    digest = hashlib.md5(usedforsecurity=False)
    for attempt in range(max_attempts):
        # -f: corpo de erro (429) não entra no fluxo; --speed-*: conexão parada vira retomada
        cmd = ["curl", "-fsS", "-L", "--retry", "8", "--retry-delay", "120"]
        cmd += ["--speed-limit", "1024", "--speed-time", "300"]
        if state["offset"]:
            cmd += ["-r", f"{state['offset']}-"]
        cmd.append(TS_ZIP_URL)
        try:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:  # noqa: S603
                assert proc.stdout is not None
                consume_ts_stream(proc.stdout, digest, state)
                if proc.wait() != 0:
                    raise ConnectionError(f"curl terminou com {proc.returncode}")
            break
        except ConnectionError as exc:
            state["resumed"] = True
            _save_state(state)
            digest = hashlib.md5(usedforsecurity=False)
            print(
                f"tentativa {attempt + 1}: {exc}; retomando do byte {state['offset']}", flush=True
            )
            time.sleep(120)
    else:
        raise SystemExit("fluxo do TS v3 não terminou")
    _save_state(state)
    md5_ok = None if state["resumed"] else digest.hexdigest() == TS_ZIP_MD5
    if md5_ok is False:
        raise SystemExit(f"md5 do fluxo {digest.hexdigest()} diverge do Zenodo {TS_ZIP_MD5}")
    proj = _load_ts_dir()
    if len(proj) != N_TS_CT or set(proj) != set(state["ct_crc32"]):
        raise SystemExit(f"{len(proj)} TC do TS v3; esperadas {N_TS_CT}")
    np.savez_compressed(TS_PROJ, proj=np.array(proj, dtype=object))
    TS_INTEGRITY.write_text(
        json.dumps(
            {
                "url": TS_ZIP_URL,
                "bytes": TS_ZIP_BYTES,
                "members_crc32_verified": True,
                "n_members": state["n_members"],
                "md5_verified": md5_ok,
                "md5_expected": TS_ZIP_MD5,
                "resumed": state["resumed"],
                "n_images": len(proj),
                "ct_crc32": state["ct_crc32"],
                "ct_shape": state["ct_shape"],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return proj


def _ds789_hits() -> set[str]:
    """TC do TS v3 cuja forma casa com o fingerprint do Dataset789 (informativo)."""
    path = DATA / "ts_hits.json"
    if not path.is_file():
        return set()
    return set(json.loads(path.read_text(encoding="utf-8"))["ts_hits"])


_POOL: dict[str, Any] = {}  # projeções do TS v3; herdadas pelos processos filhos (fork)


def _score_chunk(args: tuple[list[str], Any, Any]) -> list[tuple[float, str]]:
    names, cor, sag = args
    return [
        (min(shared._ncc_max(_POOL[n][0], cor), shared._ncc_max(_POOL[n][1], sag)), n)
        for n in names
    ]


def lineage_case(
    proj: dict[str, Any], hits: set[str], executor: Any | None = None
) -> dict[str, Any]:
    """Linha de linhagem de um caso contra ``_POOL``: melhor par no TS v3 e controle positivo."""
    import numpy as np

    cor, sag = proj["cor"], proj["sag"]
    names = sorted(_POOL)
    if executor is not None:
        k = max(1, len(names) // (8 * executor._max_workers))
        chunks = [(names[i : i + k], cor, sag) for i in range(0, len(names), k)]
        scores = sorted(
            (s for part in executor.map(_score_chunk, chunks) for s in part), reverse=True
        )
    else:
        scores = sorted(_score_chunk((names, cor, sag)), reverse=True)
    positive = min(shared._ncc_max(proj["pcor"], cor), shared._ncc_max(proj["psag"], sag))
    row = {
        "best_case": scores[0][1],
        "best_ncc": scores[0][0],
        "second_ncc": scores[1][0],
        "median_ncc": float(np.median([sc for sc, _ in scores])),
        "positive_control_ncc": positive,
        "match": bool(scores[0][0] >= shared.LINEAGE_NCC_MATCH),
    }
    if hits:
        in_hits = [s for s in scores if s[1] in hits]
        row["best_in_ds789_shape_hits"] = scores[0][1] in hits
        row["best_ncc_ds789_shape_hits"] = in_hits[0][0] if in_hits else None
    return row


def lineage(limit: int | None = None, workers: int = 1) -> Path:
    """Cada TC do KiTS23 contra as 1939 TC do TotalSegmentator v3 (critério do PleThora).

    Projeções coronal e sagital em passa-alta a 1,5 mm com busca de translação; min das NCC
    >= 0,6 conta como correspondência. Controle positivo por caso: a mesma TC reamostrada por
    outro caminho e recortada. A TC vem do cache de projeções (``kits_proj/``) ou é baixada,
    projetada e apagada. Uma linha por caso em ``lineage_rows/`` (retomável).
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    pool = ts_projections()
    if len(pool) != N_TS_CT:
        raise SystemExit(f"{len(pool)} projeções do TS v3; esperadas {N_TS_CT}")
    _POOL.clear()
    _POOL.update(pool)
    hits = _ds789_hits()
    executor = (
        ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"))
        if workers > 1
        else None
    )
    rows_dir = OUT / "lineage_rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    selection = _selection()
    for sel in pending(selection[: limit or None], rows_dir):
        case = sel["case_id"]
        row: dict[str, Any] = {"case_id": case}
        try:
            if not kits_proj_path(case).is_file():
                with case_image(sel) as (path, sha):
                    cache_kits_projection(case, path)
                    row["image_sha256"] = sha
            z = np.load(kits_proj_path(case))
            row.update(lineage_case({k: z[k] for k in z.files}, hits, executor))
        except Exception as exc:  # noqa: BLE001 - registrado; o caso fica sem checagem
            row["error"] = f"{type(exc).__name__}: {exc}"
        (rows_dir / f"{case}.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
        print(json.dumps(row), flush=True)
    if executor is not None:
        executor.shutdown()
    rows = [
        json.loads(p.read_text(encoding="utf-8"))
        for s in selection
        if (p := rows_dir / f"{s['case_id']}.json").is_file()
    ]
    checked = [r for r in rows if "best_ncc" in r]
    result = {
        "train_source": TS_ZIP_URL,
        "n_train_images": len(pool),
        "rule": f"min(NCC coronal, NCC sagital) em passa-alta >= {shared.LINEAGE_NCC_MATCH}",
        "n_cases": len(selection),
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


# --------------------------------------------------------------------------- predição
def pending(selection: list[dict[str, str]], rows_dir: Path) -> list[dict[str, str]]:
    """Casos ainda sem linha gravada (retomada: uma linha existente nunca é refeita)."""
    return [s for s in selection if not (rows_dir / f"{s['case_id']}.json").is_file()]


def predict_order(
    selection: list[dict[str, str]], ref: dict[str, Any], scope: str
) -> list[dict[str, str]]:
    """População do item primeiro; com ``scope='all'``, depois os demais (detecção descritiva)."""
    cls = {r["case_id"]: r["ref_class"] for r in ref["rows"]}
    primary = [s for s in selection if cls[s["case_id"]] == "cyst"]
    if scope == "primary":
        return primary
    return primary + [s for s in selection if cls[s["case_id"]] != "cyst"]


def predict_one(case: str, image_path: Path, weights_dir: Path) -> dict[str, Any]:
    import numpy as np

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.registry import Registry
    from radiologyai.analysis.types import Modality
    from radiologyai.catalog.schema import ExamType
    from radiologyai.config.settings import Settings

    t0 = time.monotonic()
    try:
        image = load_nifti(image_path, modality=Modality.CT)
    except Exception as exc:  # noqa: BLE001 - recusa do carregador: Dice 0 pela regra
        return {"case_id": case, "stage": "loader", "error": f"{type(exc).__name__}: {exc}"}
    registry = Registry(weights_dir=weights_dir, settings=Settings(weights_dir=weights_dir))
    try:
        total = registry.load(UPSTREAM_ID)
        base = ModelInputs(images=(image,), exam_type=ExamType.CT_ABDOMEN)
        qa_total = total.applicability(base)
        if not qa_total.applicable:
            raise RuntimeError(f"{UPSTREAM_ID} não aplicável: {qa_total.reasons}")
        total_out = total.predict(base)
        t_total = time.monotonic() - t0
        model = registry.load(MODEL_ID)
        spec = next(lab for lab in model.manifest.labels if lab.key == LABEL_KEY)
        inputs = ModelInputs(
            images=(image,), exam_type=ExamType.CT_ABDOMEN, upstream={UPSTREAM_ID: total_out}
        )
        qa = model.applicability(inputs)
        row: dict[str, Any] = {
            "case_id": case,
            "input_sha256": image.sha256,
            "shape_product_grid": list(image.pixels.shape),
            "spacing_mm_product_grid": json.dumps(image.spacing_mm),
            "applicable": qa.applicable,
            "abstention": ",".join(r.value for r in qa.reasons),
            "seconds_total3mm": round(t_total, 1),
        }
        if qa.applicable:
            t1 = time.monotonic()
            out = model.predict(inputs)
            row["seconds_model"] = round(time.monotonic() - t1, 1)
            lm = out.labelmaps[0]
            parts = spec.source_label.split("+")
            codes = [k for k, v in lm.labels.items() if v in parts]
            if len(codes) != len(parts):
                raise RuntimeError(f"rótulos {parts} ausentes do mapa {sorted(lm.labels.values())}")
            pred = np.isin(np.asarray(lm.array), codes)
            masks = OUT / "masks"
            masks.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(masks / f"{case}.npz", pred=np.packbits(pred), shape=pred.shape)
            row["pred_voxels"] = int(pred.sum())
            meas = {m.key: m for m in out.measurements}
            row[spec.measurement] = meas[spec.measurement].value
            row["warnings"] = " | ".join(out.warnings)
    finally:
        registry.unload_all()
    return row


def predict(cases: list[str], weights_dir: Path, scope: str) -> None:
    ref = _reference()
    if not ref["summary"]["matches_plan"]:
        raise SystemExit(f"contagem {ref['summary']['counts']} difere do plano; emende antes")
    rows_dir = OUT / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    selection = _selection()
    order = predict_order(selection, ref, scope)
    if cases:
        order = [s for s in selection if s["case_id"] in set(cases)]
    for sel in pending(order, rows_dir):
        case = sel["case_id"]
        try:
            with case_image(sel) as (path, sha):
                row = predict_one(case, path, weights_dir)
                row["download_sha256"] = sha
                if not kits_proj_path(case).is_file():
                    try:  # aproveita a TC baixada para a linhagem; nunca afeta a linha
                        cache_kits_projection(case, path)
                    except Exception as exc:  # noqa: BLE001
                        row["projection_error"] = f"{type(exc).__name__}: {exc}"
        except BaseException as exc:  # noqa: BLE001 - inclui SystemExit de sha256 divergente
            if isinstance(exc, KeyboardInterrupt):
                raise
            row = {"case_id": case, "stage": "run", "error": f"{type(exc).__name__}: {exc}"}
        (rows_dir / f"{case}.json").write_text(
            json.dumps(row, indent=1, default=str), encoding="utf-8"
        )
        print(json.dumps(row, default=str), flush=True)


# --------------------------------------------------------------------------- evidência
def fp_split(pred: Any, ref: Any, tumor: Any) -> dict[str, int]:
    """Componentes previstos sem voxel de cisto de referência (conectividade 26).

    ``in_tumor``: o componente tem ao menos um voxel no rótulo de tumor (2); ``outside``: não.
    """
    import numpy as np
    from scipy.ndimage import label

    lab, n = label(pred, structure=np.ones(STRUCT26, dtype=bool))
    if n == 0:
        return {"pred_fp_components_in_tumor": 0, "pred_fp_components_outside_tumor": 0}
    touches_ref = np.zeros(n + 1, dtype=bool)
    touches_ref[np.unique(lab[pred & ref])] = True
    touches_tumor = np.zeros(n + 1, dtype=bool)
    touches_tumor[np.unique(lab[pred & tumor])] = True
    fp = ~touches_ref[1:]
    return {
        "pred_fp_components_in_tumor": int((fp & touches_tumor[1:]).sum()),
        "pred_fp_components_outside_tumor": int((fp & ~touches_tumor[1:]).sum()),
    }


def detection_columns(pred: Any | None, tumor: Any, voxel_ml: float) -> dict[str, Any]:
    """Detecção descritiva (ponto do manifesto, >= 0,1 mL) com e sem voxels no tumor."""
    if pred is None:
        return {
            "pred_mask_ml": None,
            "pred_mask_ml_excl_tumor": None,
            "pred_positive": None,
            "pred_positive_excl_tumor": None,
        }
    ml = int(pred.sum()) * voxel_ml
    ml_excl = int((pred & ~tumor).sum()) * voxel_ml
    return {
        "pred_mask_ml": ml,
        "pred_mask_ml_excl_tumor": ml_excl,
        "pred_positive": bool(ml >= MIN_CYST_ML),
        "pred_positive_excl_tumor": bool(ml_excl >= MIN_CYST_ML),
    }


def case_record(
    case: str, pred_row: dict[str, Any], facts: dict[str, Any], edges: list[float]
) -> dict[str, Any]:
    """Linha de evidência de um caso (Dice e secundárias só na população do item)."""
    import numpy as np

    ref_npz = OUT / "reference" / f"{case}.npz"
    ref, tumor = crlm._load_packed(ref_npz, "ref"), crlm._load_packed(ref_npz, "tumor")
    mask = OUT / "masks" / f"{case}.npz"
    pred = crlm._load_packed(mask, "pred") if mask.is_file() and "error" not in pred_row else None
    if pred is not None and pred.shape != ref.shape:
        raise SystemExit(f"{case}: predição {pred.shape} vs referência {ref.shape}")
    if pred is not None:
        status = "ok" if pred.any() else "empty_prediction"
    elif "error" in pred_row:
        status = "loader_refused" if pred_row.get("stage") == "loader" else "error"
    else:
        status = "abstained"
    record: dict[str, Any] = {
        "case_id": case,
        "patient_id": case,
        "image_id": case,
        "status": status,
        "ref_class": facts["ref_class"],
        "block": facts["block"],
        "ref_cyst_ml": facts["cyst_ml"],
        "pred_volume_ml": pred_row.get("kidney_cyst_volume_ml"),
        **detection_columns(pred, tumor, facts["voxel_ml"]),
        "infra_rerun": crlm.infra_failed(case, OUT),
    }
    if facts["ref_class"] == "cyst":
        if not ref.any():
            raise SystemExit(f"{case}: referência vazia na população")
        d = shared._dice(pred, ref) if pred is not None else 0.0
        record["dice"] = 0.0 if np.isnan(d) else float(d)
        record["volume_tertile"] = tertile(facts["cyst_ml"], edges)
        if pred is not None:
            record.update(crlm.lesion_counts(pred, ref))
            record.update(fp_split(pred, ref, tumor))
        else:
            record["ref_lesions"] = facts["n_cyst_components"]
            record["ref_lesions_detected"] = 0
    return record


def evidence() -> Path:
    """``evidence.parquet`` (população do item: Dice) e ``detection.parquet`` (todos)."""
    import pandas as pd

    ref = _reference()
    facts = {r["case_id"]: r for r in ref["rows"]}
    edges = ref["summary"]["volume_tertile_edges_ml"]
    rows_dir = OUT / "rows"
    records, missing = [], []
    for sel in _selection():
        case = sel["case_id"]
        path = rows_dir / f"{case}.json"
        if not path.is_file():
            missing.append(case)
            continue
        records.append(case_record(case, json.loads(path.read_text("utf-8")), facts[case], edges))
    population = [r for r in records if r["ref_class"] == "cyst"]
    n_pop = ref["summary"]["counts"]["cyst"]
    if len(population) != n_pop:
        raise SystemExit(f"{len(population)} de {n_pop} casos da população com predição")
    frame = pd.DataFrame(population)
    target = OUT / "evidence.parquet"
    frame.to_parquet(target, index=False)
    # Emenda de 01/01/2027: falha de bancada refeita na primária, erro na conservadora.
    crlm.sensitivity_frame(frame).to_parquet(OUT / "evidence_conservative.parquet", index=False)
    print(f"{len(frame)} casos; status: {frame.status.value_counts().to_dict()} -> {target}")
    print(f"falhas de bancada refeitas: {int(frame.infra_rerun.sum())}", flush=True)
    if missing:
        print(f"detection.parquet não gravado: {len(missing)} casos sem predição", flush=True)
    else:
        det = pd.DataFrame(records).drop(columns=["dice"], errors="ignore")
        det.to_parquet(OUT / "detection.parquet", index=False)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    sub.add_parser("download-ref")
    sub.add_parser("reference")
    sub.add_parser("ts-projections")
    ln = sub.add_parser("lineage")
    ln.add_argument("--limit", type=int, default=None)
    ln.add_argument("--workers", type=int, default=1)
    pr = sub.add_parser("predict")
    pr.add_argument("--one", action="append", default=[])
    pr.add_argument("--scope", choices=["primary", "all"], default="all")
    pr.add_argument("--weights-dir", type=Path, default=Path("/root/medai-cache/weights/registry"))
    sub.add_parser("evidence")
    args = parser.parse_args()
    if args.cmd == "select":
        print(write_selection())
    elif args.cmd == "download-ref":
        print(download_ref())
    elif args.cmd == "reference":
        print(reference())
    elif args.cmd == "ts-projections":
        print(len(ts_projections()))
    elif args.cmd == "lineage":
        print(lineage(args.limit, args.workers))
    elif args.cmd == "predict":
        predict(args.one, args.weights_dir, args.scope)
    elif args.cmd == "evidence":
        evidence()
    return 0


if __name__ == "__main__":
    sys.exit(main())
