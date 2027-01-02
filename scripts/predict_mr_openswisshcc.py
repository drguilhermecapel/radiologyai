#!/usr/bin/env python3
"""OpenSwissHCC (RM multifásica, CHC): lesões hepáticas do TotalSegmentator em RM x especialista.

Conjunto: OpenSwissHCC (Cazzagon, Monnin et al., Scientific Data 2026,
doi:10.1038/s41597-026-08506-3), Zenodo 21992461 (versão 2 do conceito 17517079), CC BY 4.0,
publicado pelos autores (CHUV, Lausanne). 132 pacientes adultos com hepatopatia crônica, uma RM
por paciente (2011-2020; Siemens, 97% em 3 T), 63 com CHC e até 5 lesões segmentadas por
paciente em cada fase em que eram visíveis, 69 sem CHC. Imagens já reorientadas para RAS e
com correção de campo de polarização pelos autores.

Arquivos: as planilhas (``participants.tsv``, ``annotation_status.tsv``) e ``derivatives.zip``
(máscaras) são baixados inteiros e conferidos pelo md5 do Zenodo. As imagens ficam em três zips
grandes (4,3 a 5,3 GB); deles só se lê, por requisições HTTP Range, o diretório central e os
membros necessários (a fase arterial de cada paciente com CHC), com o CRC-32 de cada membro
conferido pelo ``zipfile``. O md5 dos zips grandes não é conferível sem baixá-los inteiros.

Subcomandos
-----------
``download``     planilhas e ``derivatives.zip`` para ``download/``; confere o md5.
``index``        diretório central dos três zips de imagens -> ``members.csv``.
``select``       um exame por paciente com lesão -> ``selection.csv``; extrai a fase arterial e as
                 máscaras arteriais para ``extracted/``.
``reference``    só o PADRÃO DE REFERÊNCIA e a entrada (união das lesões arteriais, geometria,
                 binaridade, duplicatas, portões do produto sem modelo, Dice entre leitores nos
                 cinco pacientes com segunda leitura). Grava ``reference.json`` e
                 ``reference/<paciente>.npz``. Imprime só agregados.
``lineage``      regra pré-especificada: cada RM contra as 750 imagens de treino do Dataset589,
                 lidas em fluxo do Zenodo 20272347 (projeções em passa-alta, NCC >= 0,6).
``lineage-meta`` geometria de cada RM contra as 750 do ``dataset_fingerprint.json`` do Dataset589;
                 só descritivo (protocolos Siemens comuns casam por acaso).
``predict``      ``totalseg-total-mr`` (portão) e ``totalseg-liver-lesions-mr`` pelo registro do
                 produto; recusa enquanto o manifesto estiver ``planned``. Retomável.
``evidence``     Dice por paciente -> ``evidence.parquet`` e análises secundárias fixadas antes.

Regras PRÉ-ESPECIFICADAS (02/01/2027, antes de qualquer inferência no OpenSwissHCC)
--------------------------------------------------------------------------------
* População: os pacientes com ao menos uma máscara de lesão na fase arterial (derivatives,
  ``manual_lesion_annotations``). Os 69 sem CHC não têm máscara nenhuma e não entram: não são
  negativos de lesão verificados (nódulos pequenos não eram segmentados). Unidade = paciente.
* Entrada do modelo: a imagem arterial ``acq-water`` da subfase que os leitores escolheram para
  o paciente (``Arterial phase TTC selection`` do ``participants.tsv``, a mais citada entre as
  lesões, se houver máscara nela); sem essa informação, a fase com mais lesões mascaradas, e em
  empate a de menor índice TTC. Aquisição arterial única entra como está. Sem reamostragem nem
  registro.
* Referência: uma máscara arterial por lesão (L1 a L5, de qualquer tipo: CHC, nódulo displásico,
  hemangioma), a da subfase de entrada; a lesão sem máscara nela usa a de outra subfase, se
  estiver na mesma grade (mesma forma e afim, tolerância 1e-3; a tripla arterial é uma única
  apneia). Referência = união dessas máscaras. Fora da grade, o paciente sai (``geometry``),
  contado. Valores só 0/1 (senão ``nonbinary``).
* Emenda de 02/01/2027, antes de qualquer inferência e sem saída de modelo: a primeira versão
  escolhia a fase pela maioria das máscaras (empate -> menor TTC) e unia TODAS as máscaras
  arteriais. A contagem só da referência mostrou a mesma lesão delineada em duas ou três
  subfases em 2 pacientes (sub-060, sub-070), o que uniria contornos de tempos diferentes e
  escolhia, pelo desempate, uma subfase diferente da dos leitores. A regra acima usa a escolha
  dos próprios leitores e uma máscara por lesão; nos outros 61 pacientes a fase não muda.
* Duas imagens de entrada com os mesmos voxels em pacientes diferentes: os dois saem.
* Dice por paciente na grade da imagem arterial. Abstenção (inclusive o portão do
  ``totalseg-total-mr``, fígado < 100 mL), erro, predição vazia ou RM recusada pelo carregador do
  produto = Dice 0, no denominador. Barra do protocolo: Dice médio >= 0,85.
* Secundárias, sem julgamento: sensibilidade por lesão (conectividade 26) e componentes previstos
  sem voxel de referência (podem ser lesões reais não segmentadas: só as 5 maiores eram
  delineadas); Dice por tercil de volume da referência; Dice contra a segunda leitura nos
  pacientes que a têm; Dice entre leitores como teto.
* Falha de bancada (processo morto por falta de memória do contêiner com outra inferência ao
  lado) segue a regra do CRLM: arquivada em ``infra-failures/``, refeita uma vez sozinha; a
  análise conservadora (``evidence_conservative.parquet``) conta o caso como 0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import predict_ct_crlm as crlm  # noqa: E402 - contagem por lesão, falhas de bancada
import predict_ct_plethora as shared  # noqa: E402 - Dice

DATA = Path("/root/medai-cache/datasets/openswisshcc")
DOWNLOAD = DATA / "download"
EXTRACTED = DATA / "extracted"
OUT = Path("/root/medai-cache/eval-preds/totalseg-liver_lesions_mr/openswisshcc")
WEIGHTS = Path("/root/medai-cache/weights/registry")
RECORD = 21992461
ZENODO = f"https://zenodo.org/api/records/{RECORD}/files/{{}}/content"
SMALL_FILES = {  # nome -> md5 do registro Zenodo 21992461 (versão 2)
    "README.md": "1161d2370e3d3bb0f5217daa0a171173",
    "data_description.txt": "7cf6cb8fe20c0b8012c9666bb4dfbfbe",
    "participants.tsv": "e3df2cc4a825828d0fafdd09155a97c9",
    "annotation_status.tsv": "9fceca660e4d6a74b25ccf172ac380dd",
    "derivatives.zip": "45975a7018834c4ab1b827efff0b41ac",
}
IMAGE_ZIPS = {  # lidos por Range; md5 do Zenodo só registrado (não conferível sem baixar)
    "sub-001-sub-044.zip": "239f1467a839532227ea7d5a1fabeec3",
    "sub-044-sub-088.zip": "bec736598258e2d26b04492f6fad3df6",
    "sub-088-sub-132.zip": "7aae3818c25577b7585a29ba761f3b6f",
}
FINGERPRINT = "Dataset589_ct_mri_liver_lesions_750subj__dataset_fingerprint.json"
N_TRAIN_EXPECTED = 750
MODEL_ID = "totalseg-liver-lesions-mr"
UPSTREAM_ID = "totalseg-total-mr"
LABEL = "liver_lesions"
VOLUME_KEY = "liver_lesions_mr_volume_ml"
AFFINE_ATOL = 1e-3
SPACING_ATOL = 1e-3
MIN_SLICES = 10  # config.min_slices do adaptador (padrão), só conferido sobre a entrada
RANGE_BLOCK = 8 << 20
STATUSES = ("eligible", "no_input", "geometry", "nonbinary", "duplicate_image")
# Contagem só da referência (reference, 02/01/2027, antes de qualquer inferência); predict
# recusa se a contagem mudar.
PLAN_COUNTS: dict[str, int] = {
    "eligible": 63,
    "no_input": 0,
    "geometry": 0,
    "nonbinary": 0,
    "duplicate_image": 0,
}

_MASK = re.compile(
    r"(?:^|/)(sub-\d{3})_acq-water_phase-(arterial(?:-TTC-?\d)?)_T1w-L(\d)_seg\.nii(?:\.gz)?$"
)
_SECOND = "manual_lesion_annotations_second_reader/"
_FIRST = "manual_lesion_annotations/"


def parse_mask(name: str) -> tuple[str, str, int, str] | None:
    """``(paciente, fase, lesão, leitor)`` de uma máscara arterial; None para o resto.

    ``fase`` é ``arterial`` (aquisição única) ou ``arterial-TTC-<k>``; ``leitor`` é
    ``first`` ou ``second`` pela pasta de ``derivatives``.
    """
    if "__MACOSX" in name or "/._" in name:
        return None
    m = _MASK.search(name)
    if not m:
        return None
    if _SECOND in name:
        reader = "second"
    elif _FIRST in name:
        reader = "first"
    else:
        return None
    phase = m.group(2).replace("TTC-", "TTC").replace("TTC", "TTC-")
    return m.group(1), phase, int(m.group(3)), reader


def ttc_index(phase: str) -> int:
    """0 para a aquisição arterial única, k para ``arterial-TTC-k``."""
    m = re.search(r"TTC-(\d)$", phase)
    return int(m.group(1)) if m else 0


TTC_CODES = {"1": "arterial-TTC-1", "2": "arterial-TTC-2", "3": "arterial-TTC-3", "4": "arterial"}


def choose_phase(phases: list[str], readers_choice: list[str] | None = None) -> str:
    """Fase arterial de entrada de um paciente.

    1. A subfase escolhida pelos leitores (coluna ``Arterial phase TTC selection`` do
       ``participants.tsv``), a mais citada entre as lesões do paciente, se houver máscara nela;
    2. senão, a fase com mais lesões distintas mascaradas (``phases`` traz uma entrada por
       lesão e fase); empate -> menor índice TTC.
    """
    counts: dict[str, int] = {}
    for p in phases:
        counts[p] = counts.get(p, 0) + 1
    named: dict[str, int] = {}
    for p in readers_choice or []:
        if p in counts:
            named[p] = named.get(p, 0) + 1
    if named:
        return sorted(named, key=lambda p: (-named[p], ttc_index(p)))[0]
    return sorted(counts, key=lambda p: (-counts[p], ttc_index(p)))[0]


def pick_lesion_masks(masks: list[tuple[str, int, str]], phase: str) -> list[tuple[str, int, str]]:
    """Uma máscara por lesão: a da fase de entrada; sem ela, a de menor índice TTC."""
    by_lesion: dict[int, list[tuple[str, int, str]]] = {}
    for m in masks:
        by_lesion.setdefault(m[1], []).append(m)
    out = []
    for lesion in sorted(by_lesion):
        cands = by_lesion[lesion]
        same = [m for m in cands if m[0] == phase]
        out.append(same[0] if same else sorted(cands, key=lambda m: ttc_index(m[0]))[0])
    return out


def readers_ttc(participants: list[dict[str, str]]) -> dict[str, list[str]]:
    """Subfase arterial escolhida pelos leitores, por paciente (uma entrada por lesão)."""
    out: dict[str, list[str]] = {}
    for r in participants:
        code = TTC_CODES.get((r.get("Arterial phase TTC selection") or "").strip())
        if code and (r.get("Lesion index") or "").strip():
            out.setdefault(r["ID"], []).append(code)
    return out


def image_member_pattern(pid: str, phase: str) -> re.Pattern[str]:
    """Nome da imagem ``acq-water`` de uma fase arterial dentro dos zips de imagens."""
    k = ttc_index(phase)
    tag = "arterial" if k == 0 else rf"arterial-?TTC-?{k}"
    return re.compile(rf"(?:^|/){pid}/dyn/{pid}_acq-water_phase-{tag}_T1w\.nii(?:\.gz)?$")


# --------------------------------------------------------------------------- rede
class RangeFile(io.RawIOBase):
    """Arquivo remoto somente leitura por HTTP Range, com blocos em cache (para ``zipfile``)."""

    def __init__(self, url: str, size: int | None = None, block: int = RANGE_BLOCK) -> None:
        self.url, self.block, self.pos = url, block, 0
        self._cache: dict[int, bytes] = {}
        self.size = size if size is not None else self._probe_size()
        self.requests = 0

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(40):
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:  # noqa: S310
                    if resp.status != 206:
                        raise SystemExit(f"{self.url}: servidor ignorou Range ({resp.status})")
                    data: bytes = resp.read()
                self.requests += 1
                if len(data) != end - start + 1:
                    raise ConnectionError(f"{len(data)} bytes; pedidos {end - start + 1}")
                return data
            except (urllib.error.HTTPError, ConnectionError, TimeoutError, OSError) as exc:
                code = getattr(exc, "code", None)
                if code not in (None, 429, 500, 502, 503, 504):
                    raise
                time.sleep(min(30 * (attempt + 1), 180))
        raise SystemExit(f"{self.url}: Range {start}-{end} falhou repetidamente")

    def _probe_size(self) -> int:
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        for attempt in range(40):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
                    total = resp.headers["Content-Range"].split("/")[-1]
                    return int(total)
            except urllib.error.HTTPError as exc:
                if exc.code != 429:
                    raise
                time.sleep(min(30 * (attempt + 1), 180))
        raise SystemExit(f"{self.url}: tamanho indisponível")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n:
            idx = self.pos // self.block
            if idx not in self._cache:
                start = idx * self.block
                end = min(start + self.block, self.size) - 1
                if len(self._cache) > 4:
                    self._cache.clear()
                self._cache[idx] = self._get(start, end)
            blk = self._cache[idx]
            off = self.pos - idx * self.block
            take = min(n, len(blk) - off)
            out += blk[off : off + take]
            self.pos += take
            n -= take
        return bytes(out)

    def readinto(self, b: Any) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


# --------------------------------------------------------------------------- download
def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download() -> None:
    DOWNLOAD.mkdir(parents=True, exist_ok=True)
    for name, md5 in SMALL_FILES.items():
        target = DOWNLOAD / name
        if not target.is_file():
            tmp = target.with_name(f".partial.{name}")
            url = ZENODO.format(name)
            with urllib.request.urlopen(url, timeout=300) as resp, tmp.open("wb") as fh:  # noqa: S310
                shutil.copyfileobj(resp, fh, 1 << 22)
            tmp.replace(target)
        if md5_file(target) != md5:
            raise SystemExit(f"{target}: md5 não confere com o Zenodo")
        print(f"{name}: md5 conferido")


def index() -> Path:
    """Diretório central dos zips de imagens, lido por Range -> ``members.csv``."""
    import zipfile

    rows = []
    for zname in IMAGE_ZIPS:
        remote = RangeFile(ZENODO.format(zname), block=4 << 20)
        with zipfile.ZipFile(remote) as z:
            for info in z.infolist():
                if info.is_dir() or "__MACOSX" in info.filename:
                    continue
                rows.append(
                    {
                        "zip": zname,
                        "zip_bytes": remote.size,
                        "member": info.filename,
                        "bytes": info.file_size,
                        "compressed": info.compress_size,
                        "crc32": f"{info.CRC:08x}",
                    }
                )
        print(f"{zname}: {remote.size} bytes, {remote.requests} requisições", flush=True)
    path = DATA / "members.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# --------------------------------------------------------------------------- seleção
def select_rows(
    mask_names: list[str],
    members: list[dict[str, str]],
    readers_choice: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Um exame por paciente com máscara arterial do primeiro leitor.

    ``members`` são as linhas de ``members.csv``; a imagem pode estar em mais de um zip
    (pacientes na fronteira dos nomes), e nesse caso o CRC-32 precisa ser o mesmo.
    ``readers_choice``: subfase escolhida pelos leitores por paciente (``readers_ttc``).
    """
    masks: dict[str, list[tuple[str, int, str]]] = {}
    second: dict[str, list[tuple[str, int, str]]] = {}
    for name in mask_names:
        parsed = parse_mask(name)
        if not parsed:
            continue
        pid, phase, lesion, reader = parsed
        target = masks if reader == "first" else second
        target.setdefault(pid, []).append((phase, lesion, name))
    rows = []
    for pid in sorted(masks):
        phase = choose_phase([p for p, _, _ in masks[pid]], (readers_choice or {}).get(pid))
        chosen = pick_lesion_masks(masks[pid], phase)
        chosen2 = pick_lesion_masks(second.get(pid, []), phase)
        pattern = image_member_pattern(pid, phase)
        hits = [m for m in members if pattern.search(m["member"])]
        if len({m["crc32"] for m in hits}) > 1:
            raise SystemExit(f"{pid}: imagem {phase} com conteúdo diferente entre zips")
        image = hits[0] if hits else None
        rows.append(
            {
                "patient_id": pid,
                "phase": phase,
                "n_masks": len(chosen),
                "n_masks_other_phase": sum(p != phase for p, _, _ in chosen),
                "n_masks_unused": len(masks[pid]) - len(chosen),
                "lesions": ",".join(str(les) for _, les, _ in chosen),
                "mask_members": ";".join(n for _, _, n in chosen),
                "second_reader_members": ";".join(n for _, _, n in chosen2),
                "image_zip": image["zip"] if image else "",
                "image_member": image["member"] if image else "",
                "image_bytes": int(image["bytes"]) if image else 0,
                "image_crc32": image["crc32"] if image else "",
            }
        )
    return rows


def _members() -> list[dict[str, str]]:
    with (DATA / "members.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_selection() -> Path:
    import zipfile

    with zipfile.ZipFile(DOWNLOAD / "derivatives.zip") as dz:
        names = dz.namelist()
        with (DOWNLOAD / "participants.tsv").open(encoding="utf-8") as fh:
            participants = list(csv.DictReader(fh, delimiter="\t"))
        rows = select_rows(names, _members(), readers_ttc(participants))
        EXTRACTED.mkdir(parents=True, exist_ok=True)
        for row in rows:
            for member in filter(
                None, (row["mask_members"] + ";" + row["second_reader_members"]).split(";")
            ):
                dz.extract(member, EXTRACTED / "derivatives")  # CRC-32 conferido
    by_zip: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["image_member"]:
            by_zip.setdefault(row["image_zip"], []).append(row)
    for zname, zrows in by_zip.items():
        remote = RangeFile(ZENODO.format(zname))
        with zipfile.ZipFile(remote) as z:
            for row in zrows:
                target = EXTRACTED / "images" / row["image_member"]
                if target.is_file() and target.stat().st_size == row["image_bytes"]:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(f".partial.{target.name}")
                with z.open(row["image_member"]) as src, tmp.open("wb") as fh:
                    shutil.copyfileobj(src, fh, 1 << 22)  # CRC-32 conferido ao fim da leitura
                tmp.replace(target)
                print(f"{row['patient_id']}: {row['image_member']}", flush=True)
        print(f"{zname}: {remote.requests} requisições Range", flush=True)
    for row in rows:
        target = EXTRACTED / "images" / row["image_member"] if row["image_member"] else None
        row["image_sha256"] = (
            hashlib.sha256(target.read_bytes()).hexdigest() if target and target.is_file() else ""
        )
    path = DATA / "selection.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _selection() -> list[dict[str, str]]:
    with (DATA / "selection.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def image_path(sel: dict[str, str]) -> Path | None:
    return EXTRACTED / "images" / sel["image_member"] if sel["image_member"] else None


def mask_paths(sel: dict[str, str], key: str = "mask_members") -> list[Path]:
    return [EXTRACTED / "derivatives" / m for m in filter(None, sel[key].split(";"))]


# --------------------------------------------------------------------------- referência
def union_mask(masks: list[tuple[Any, Any]], shape: tuple[int, ...], affine: Any) -> dict[str, Any]:
    """União binária das máscaras ``(dados, afim)`` na grade ``(shape, affine)``."""
    import numpy as np

    ref = np.asarray(affine, dtype=np.float64)
    out = np.zeros(shape, dtype=bool)
    for data, aff in masks:
        arr = np.asarray(data)
        if arr.shape != tuple(shape) or not np.allclose(
            np.asarray(aff, dtype=np.float64), ref, atol=AFFINE_ATOL
        ):
            return {"status": "geometry", "mask": None}
        if not set(np.unique(arr).tolist()) <= {0, 1}:
            return {"status": "nonbinary", "mask": None}
        out |= arr.astype(bool)
    return {"status": "ok", "mask": out}


def mark_duplicates(rows: list[dict[str, Any]]) -> int:
    """Pacientes com os mesmos voxels na entrada saem todos; devolve quantos saíram."""
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("input_data_sha256"):
            by_hash.setdefault(row["input_data_sha256"], []).append(row)
    n = 0
    for group in by_hash.values():
        if len(group) > 1:
            for row in group:
                row["status"] = "duplicate_image"
                row["duplicate_of"] = sorted(r["patient_id"] for r in group if r is not row)
                n += 1
    return n


def n_components(mask: Any) -> int:
    """Lesões (componentes com conectividade 26) de uma máscara binária."""
    return int(crlm.lesion_counts(mask, mask)["ref_lesions"])


def voxel_ml(affine: Any) -> float:
    import numpy as np

    return float(abs(np.linalg.det(np.asarray(affine, dtype=np.float64)[:3, :3]))) / 1000.0


def reference() -> Path:
    import nibabel as nib
    import numpy as np

    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.types import Modality

    rows: list[dict[str, Any]] = []
    masks: dict[str, tuple[Any, Any]] = {}
    for sel in _selection():
        pid = sel["patient_id"]
        row: dict[str, Any] = {
            "patient_id": pid,
            "phase": sel["phase"],
            "n_masks": int(sel["n_masks"]),
            "n_masks_other_phase": int(sel["n_masks_other_phase"]),
        }
        path = image_path(sel)
        if path is None or not path.is_file():
            rows.append({**row, "status": "no_input"})
            continue
        img: Any = nib.load(str(path))
        data = np.asarray(img.dataobj)
        row["input_data_sha256"] = hashlib.sha256(data.tobytes()).hexdigest()
        row["shape_xyz"] = list(img.shape[:3])
        row["spacing_xyz_mm"] = [float(s) for s in img.header.get_zooms()[:3]]
        heads = [nib.load(str(p)) for p in mask_paths(sel)]
        first = union_mask([(h.dataobj, h.affine) for h in heads], img.shape[:3], img.affine)
        row["status"] = "eligible" if first["status"] == "ok" else first["status"]
        if first["status"] == "ok" and not first["mask"].any():
            row["status"] = "geometry"  # máscara vazia na grade: tratada como falha de geometria
        second = None
        if sel["second_reader_members"]:
            heads2 = [nib.load(str(p)) for p in mask_paths(sel, "second_reader_members")]
            same = [h for h in heads2 if h.shape[:3] == img.shape[:3]]
            second = union_mask([(h.dataobj, h.affine) for h in same], img.shape[:3], img.affine)
        try:  # portões do produto que não usam modelo: geometria e número de cortes
            image = load_nifti(path, modality=Modality.MR)
            row["loader_ok"] = True
            row["geometry_gate"] = image.spacing_mm is not None and image.affine_lps is not None
            row["n_slices"] = int(image.pixels.shape[0])
            row["n_slices_gate"] = row["n_slices"] >= MIN_SLICES
        except Exception as exc:  # noqa: BLE001 - recusa do carregador: registrada
            row["loader_ok"] = False
            row["loader_error"] = f"{type(exc).__name__}: {exc}"
        if row["status"] == "eligible":
            m1 = first["mask"]
            row["ref_voxels"] = int(m1.sum())
            row["ref_volume_ml"] = int(m1.sum()) * voxel_ml(img.affine)
            row["ref_lesions"] = n_components(m1)
            m2 = second["mask"] if second and second["status"] == "ok" else None
            if m2 is not None and m2.any():
                d = shared._dice(m1, m2)
                row["interrater_dice"] = None if np.isnan(d) else d
            masks[pid] = (m1, m2)
        rows.append(row)
    n_dup = mark_duplicates(rows)
    counts = {k: sum(r["status"] == k for r in rows) for k in STATUSES}
    eligible = [r for r in rows if r["status"] == "eligible"]
    ref_dir = OUT / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for r in eligible:
        m1, m2 = masks[r["patient_id"]]
        arrays = {"ref": np.packbits(m1), "shape": np.asarray(m1.shape)}
        if m2 is not None:
            arrays["ref2"] = np.packbits(m2)
        np.savez_compressed(ref_dir / f"{r['patient_id']}.npz", **arrays)
    vols = sorted(r["ref_volume_ml"] for r in eligible)
    inter = [r["interrater_dice"] for r in eligible if r.get("interrater_dice") is not None]
    zsp = [r["spacing_xyz_mm"][2] for r in rows if r.get("spacing_xyz_mm")]
    summary = {
        "n_patients": len(rows),
        "counts": counts,
        "duplicates_removed": n_dup,
        "matches_plan": counts == PLAN_COUNTS,
        "ref_lesions": sum(r["ref_lesions"] for r in eligible),
        "ref_masks": sum(r["n_masks"] for r in eligible),
        "masks_other_subphase_same_grid": sum(r["n_masks_other_phase"] for r in eligible),
        "ref_volume_ml_median": float(np.median(vols)) if vols else None,
        "ref_volume_ml_range": [vols[0], vols[-1]] if vols else None,
        "ref_volume_ml_tertiles": [float(x) for x in np.quantile(vols, [1 / 3, 2 / 3])]
        if vols
        else None,
        "interrater_dice": inter,
        "loader_refused": sum(r.get("loader_ok") is False for r in rows),
        "n_slices_gate_fail": sum(r.get("n_slices_gate") is False for r in rows),
        "spacing_z_mm_range": [min(zsp), max(zsp)] if zsp else None,
        "phases": {
            p: sum(r["phase"] == p for r in eligible)
            for p in sorted({r["phase"] for r in eligible})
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


# --------------------------------------------------------------------------- linhagem
def nnunet_geometry(shape_xyz: list[int], affine: Any) -> tuple[list[int], list[float]]:
    """Forma e espaçamento como o nnU-Net (``NibabelIOWithReorient``) os registra.

    A imagem é reorientada para RAS e os eixos invertidos (z, y, x), como no leitor do
    nnU-Net v2 usado pelo Dataset589 (``overwrite_image_reader_writer``).
    """
    import numpy as np
    from nibabel.orientations import io_orientation

    aff = np.asarray(affine, dtype=np.float64)
    ornt = io_orientation(aff)
    spacing = np.sqrt((aff[:3, :3] ** 2).sum(axis=0))
    shape_ras = [0, 0, 0]
    spacing_ras = [0.0, 0.0, 0.0]
    for src, (dst, _flip) in enumerate(ornt):
        shape_ras[int(dst)] = int(shape_xyz[src])
        spacing_ras[int(dst)] = float(spacing[src])
    return shape_ras[::-1], spacing_ras[::-1]


def fingerprint_candidates(
    shape_zyx: list[int], spacing_zyx: list[float], fingerprint: dict[str, Any]
) -> list[int]:
    """Imagens de treino com os três espaçamentos iguais e recorte cabendo na RM avaliada."""
    out = []
    pairs = zip(fingerprint["spacings"], fingerprint["shapes_after_crop"], strict=True)
    for i, (sp, sh) in enumerate(pairs):
        same = all(
            abs(float(a) - float(b)) <= SPACING_ATOL for a, b in zip(sp, spacing_zyx, strict=True)
        )
        fits = all(int(c) <= int(s) for c, s in zip(sh, shape_zyx, strict=True))
        if same and fits:
            out.append(i)
    return out


def lineage_meta(weights_dir: Path) -> Path:
    import nibabel as nib

    fp_path = weights_dir / MODEL_ID / FINGERPRINT
    fingerprint = json.loads(fp_path.read_text(encoding="utf-8"))
    if len(fingerprint["spacings"]) != N_TRAIN_EXPECTED:
        raise SystemExit(f"{fp_path}: {len(fingerprint['spacings'])} imagens de treino")
    sel = {s["patient_id"]: s for s in _selection()}
    rows = []
    for r in _reference()["rows"]:
        if r["status"] != "eligible":
            continue
        path = image_path(sel[r["patient_id"]])
        assert path is not None
        img: Any = nib.load(str(path))
        shape, spacing = nnunet_geometry(list(img.shape[:3]), img.affine)
        cands = fingerprint_candidates(shape, spacing, fingerprint)
        rows.append(
            {
                "patient_id": r["patient_id"],
                "shape_zyx": shape,
                "spacing_zyx": spacing,
                "n_candidates": len(cands),
                "candidates": cands,
            }
        )
    result = {
        "rule": (
            "descritivo: imagem de treino do Dataset589 com os três espaçamentos iguais "
            f"(tolerância {SPACING_ATOL} mm) e forma depois do recorte cabendo na RM"
        ),
        "fingerprint_sha256": hashlib.sha256(fp_path.read_bytes()).hexdigest(),
        "n_train_images": N_TRAIN_EXPECTED,
        "train_max_spacing_z_mm": max(float(s[0]) for s in fingerprint["spacings"]),
        "n_checked": len(rows),
        "n_with_candidates": sum(r["n_candidates"] > 0 for r in rows),
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "lineage_meta.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    return path


TRAIN_ZIP_URL = (
    "https://zenodo.org/api/records/20272347/files/Dataset589_liver_lesions_mr.zip/content"
)
TRAIN_ZIP_MD5 = "632d6a0b5ee7747998d854a10a277b37"  # página do registro Zenodo 20272347
MR_SCALE = 1000.0  # percentis 1 e 99 -> 0 e 1000: a RM não tem HU; o clip do PleThora fica inerte


def mr_normalized(vol: Any) -> Any:
    """Intensidade normalizada pelos percentis 1 e 99 da própria imagem (0 a ``MR_SCALE``)."""
    import numpy as np

    v = np.asarray(vol, dtype=np.float32)
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        return np.zeros_like(v)
    return np.clip((v - lo) / (hi - lo), 0.0, 1.0) * MR_SCALE


def mr_projections(img: Any) -> tuple[Any, Any]:
    """NIfTI -> RAS isotrópico a 1,5 mm -> intensidade normalizada -> projeções em passa-alta."""
    return shared._projections(mr_normalized(crlm._nifti_iso(img)))


def positive_control(img: Any) -> float:
    """A mesma RM por outro caminho (desloca 1 voxel, recorta bordas) precisa passar do limiar."""
    cor, sag = mr_projections(img)
    vol = mr_normalized(crlm._nifti_iso(img))[1:, 1:, 1:]
    a = vol.shape
    alt = vol[a[0] // 8 : -a[0] // 8, a[1] // 10 : -a[1] // 10, a[2] // 6 :]
    pcor, psag = shared._projections(alt)
    return min(shared._ncc_max(pcor, cor), shared._ncc_max(psag, sag))


def train_projections(max_attempts: int = 20) -> dict[str, Any]:
    """Projeções das 750 imagens de treino do Dataset589, lidas em fluxo do Zenodo 20272347.

    Mesmo fluxo do ``predict_ct_crlm.py``: o zip (20,5 GB) não é gravado; o CRC-32 de cada
    membro é conferido e o md5 do arquivo só fecha num fluxo sem interrupção.
    """
    import subprocess
    import zlib

    import nibabel as nib
    import numpy as np

    cache = DATA / "ds589_projections_mr_highpass.npz"
    partial = DATA / "ds589_projections_partial.npz"
    if cache.is_file():
        return dict(np.load(cache, allow_pickle=True)["proj"].item())
    train: dict[str, Any] = {}
    offset, resumed = 0, False
    if partial.is_file():
        z = np.load(partial, allow_pickle=True)
        train, offset, resumed = dict(z["proj"].item()), int(z["offset"]), True
    digest = hashlib.md5(usedforsecurity=False)
    for attempt in range(max_attempts):
        cmd = ["curl", "-fsS", "-L", "--retry", "8", "--retry-delay", "120"]
        if offset:
            cmd += ["-r", f"{offset}-"]
        cmd.append(TRAIN_ZIP_URL)
        try:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:  # noqa: S603
                assert proc.stdout is not None
                for name, data, next_pos in crlm._stream_members(proc.stdout, digest, offset):
                    offset = next_pos
                    if not name.startswith("imagesTr/"):
                        continue
                    img: Any = nib.Nifti1Image.from_bytes(zlib.decompress(data, 31))
                    train[name.split("/")[1][: -len("_0000.nii.gz")]] = mr_projections(img)
                    if len(train) % 25 == 0:
                        np.savez(partial, proj=np.array(train, dtype=object), offset=offset)
                        print(f"treino {len(train)}", flush=True)
                if proc.wait() != 0:
                    raise ConnectionError(f"curl terminou com {proc.returncode}")
            break
        except ConnectionError as exc:
            np.savez(partial, proj=np.array(train, dtype=object), offset=offset)
            resumed = True
            digest = hashlib.md5(usedforsecurity=False)
            print(f"tentativa {attempt + 1}: {exc}; retomando do byte {offset}", flush=True)
            time.sleep(120)
    else:
        raise SystemExit("fluxo do treino não terminou")
    if not resumed and digest.hexdigest() != TRAIN_ZIP_MD5:
        raise SystemExit(f"md5 do fluxo {digest.hexdigest()} diverge do Zenodo {TRAIN_ZIP_MD5}")
    if len(train) != N_TRAIN_EXPECTED:
        raise SystemExit(f"{len(train)} imagens de treino; esperadas {N_TRAIN_EXPECTED}")
    np.savez_compressed(cache, proj=np.array(train, dtype=object))
    (DATA / "ds589_integrity.json").write_text(
        json.dumps({"members_crc32_verified": True, "md5_verified": not resumed}),
        encoding="utf-8",
    )
    partial.unlink(missing_ok=True)
    return train


def lineage() -> Path:
    """Regra PRÉ-ESPECIFICADA (plano): cada RM elegível contra as 750 imagens de treino.

    Critério do PleThora adaptado à RM: min(NCC coronal, NCC sagital) em passa-alta >= 0,6,
    com controle positivo por caso. Qualquer correspondência declara o Dataset589 derivado do
    OpenSwissHCC (vazamento conhecido, teto C).
    """
    import nibabel as nib
    import numpy as np

    train = train_projections()
    sel = {s["patient_id"]: s for s in _selection()}
    rows = []
    for r in _reference()["rows"]:
        if r["status"] != "eligible":
            continue
        path = image_path(sel[r["patient_id"]])
        assert path is not None
        img: Any = nib.load(str(path))
        scores = crlm._best(mr_projections(img), train)
        rows.append(
            {
                "patient_id": r["patient_id"],
                "best_case": scores[0][1],
                "best_ncc": scores[0][0],
                "second_ncc": scores[1][0],
                "median_ncc": float(np.median([sc for sc, _ in scores])),
                "positive_control_ncc": positive_control(img),
                "match": bool(scores[0][0] >= shared.LINEAGE_NCC_MATCH),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    result = {
        "train_source": TRAIN_ZIP_URL,
        "n_train_images": len(train),
        "rule": f"min(NCC coronal, NCC sagital) em passa-alta >= {shared.LINEAGE_NCC_MATCH}",
        "n_checked": len(rows),
        "n_matches": sum(r["match"] for r in rows),
        "positive_controls_passed": sum(
            r["positive_control_ncc"] >= shared.LINEAGE_NCC_MATCH for r in rows
        ),
        "rows": rows,
    }
    path = OUT / "lineage.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- predição
def predict_one(pid: str, path: Path, registry: Any) -> dict[str, Any]:
    import numpy as np

    from radiologyai.analysis.base import ModelInputs
    from radiologyai.analysis.imaging import load_nifti
    from radiologyai.analysis.types import Modality
    from radiologyai.catalog.schema import ExamType

    t0 = time.monotonic()
    try:
        image = load_nifti(path, modality=Modality.MR)
    except Exception as exc:  # noqa: BLE001 - recusa do carregador: Dice 0
        return {"patient_id": pid, "stage": "loader", "error": f"{type(exc).__name__}: {exc}"}
    base = ModelInputs(images=(image,), exam_type=ExamType.MR_BODY)
    total = registry.load(UPSTREAM_ID)
    qa_total = total.applicability(base)
    if not qa_total.applicable:
        reasons = ",".join(r.value for r in qa_total.reasons)
        return {"patient_id": pid, "abstention": f"upstream:{reasons}"}
    total_out = total.predict(base)
    t_total = time.monotonic() - t0
    model = registry.load(MODEL_ID)
    inputs = ModelInputs(
        images=(image,), exam_type=ExamType.MR_BODY, upstream={UPSTREAM_ID: total_out}
    )
    qa = model.applicability(inputs)
    row: dict[str, Any] = {
        "patient_id": pid,
        "input_sha256": image.sha256,
        "n_slices": int(image.pixels.shape[0]),
        "spacing_zyx_mm": json.dumps(image.spacing_mm),
        "applicable": qa.applicable,
        "abstention": ",".join(r.value for r in qa.reasons),
        "seconds_total_mr": round(t_total, 1),
    }
    if qa.applicable:
        t1 = time.monotonic()
        out = model.predict(inputs)
        row["seconds_model"] = round(time.monotonic() - t1, 1)
        lm = out.labelmaps[0]
        code = {v: k for k, v in lm.labels.items()}[LABEL]
        # mapa ZYX do produto -> XYZ do NIfTI (grade da referência)
        pred = np.transpose(np.asarray(lm.array) == code, (2, 1, 0))
        masks = OUT / "masks"
        masks.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(masks / f"{pid}.npz", pred=np.packbits(pred), shape=pred.shape)
        meas = {m.key: m for m in out.measurements}
        row[VOLUME_KEY] = meas[VOLUME_KEY].value
        row["warnings"] = " | ".join(out.warnings)
    return row


def predict(only: list[str], weights_dir: Path) -> None:
    from radiologyai.analysis.registry import Registry
    from radiologyai.config.settings import Settings

    ref = _reference()
    if not ref["summary"]["matches_plan"]:
        raise SystemExit(f"contagem {ref['summary']['counts']} difere do plano; emende antes")
    if not (OUT / "lineage.json").is_file():
        raise SystemExit("rode lineage antes: a conferência por imagem é pré-requisito do plano")
    registry = Registry(weights_dir=weights_dir, settings=Settings(weights_dir=weights_dir))
    if registry.manifest(MODEL_ID).status != "available":
        raise SystemExit(
            f"{MODEL_ID} ainda não está available no manifesto; a predição só roda pelo "
            "registro do produto depois da execução ponta a ponta fora do OpenSwissHCC"
        )
    cases = [r["patient_id"] for r in ref["rows"] if r["status"] == "eligible"]
    if only:
        cases = [c for c in cases if c in set(only)]
    sel = {s["patient_id"]: s for s in _selection()}
    rows_dir = OUT / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    try:
        for pid in cases:
            target = rows_dir / f"{pid}.json"
            if target.is_file():
                continue
            path = image_path(sel[pid])
            assert path is not None
            try:
                row = predict_one(pid, path, registry)
            except Exception as exc:  # noqa: BLE001 - registrado como erro, nunca substituído
                row = {"patient_id": pid, "stage": "run", "error": f"{type(exc).__name__}: {exc}"}
            target.write_text(json.dumps(row, indent=1, default=str), encoding="utf-8")
            print(json.dumps({k: row.get(k) for k in ("patient_id", "stage", "error")}), flush=True)
    finally:
        registry.unload_all()


# --------------------------------------------------------------------------- evidência
def score_case(pred: Any, ref: Any, ref2: Any | None, pred_row: dict[str, Any]) -> dict[str, Any]:
    """Dice (regra do plano) e secundárias de um paciente elegível.

    ``pred`` None = sem máscara prevista (abstenção, erro ou recusa): Dice 0.
    """
    import numpy as np

    record: dict[str, Any] = {}
    if pred is None:
        record["dice"] = 0.0
        record["status"] = "error" if pred_row.get("error") else "abstained"
        record["dice_reader2"] = 0.0 if ref2 is not None else None
        return record
    if pred.shape != ref.shape:
        raise SystemExit(f"predição {pred.shape} vs referência {ref.shape}")
    d = shared._dice(pred, ref)
    record["dice"] = 0.0 if np.isnan(d) else d
    record["status"] = "ok" if pred.any() else "empty_prediction"
    record.update(crlm.lesion_counts(pred, ref))
    if ref2 is not None:
        d2 = shared._dice(pred, ref2)
        record["dice_reader2"] = 0.0 if np.isnan(d2) else d2
    else:
        record["dice_reader2"] = None
    return record


def volume_tertile(volume_ml: float, cuts: list[float]) -> int:
    """Tercil (1, 2, 3) do volume de referência pelos cortes gravados em ``reference``."""
    return 1 + sum(volume_ml > c for c in cuts)


def evidence() -> Path:
    """``evidence.parquet`` (Dice por paciente) e ``evidence_conservative.parquet``."""
    import numpy as np
    import pandas as pd

    ref = _reference()
    cuts = ref["summary"]["ref_volume_ml_tertiles"]
    out = []
    for r in ref["rows"]:
        if r["status"] != "eligible":
            continue
        pid = r["patient_id"]
        row_path = OUT / "rows" / f"{pid}.json"
        pred_row = json.loads(row_path.read_text(encoding="utf-8")) if row_path.is_file() else {}
        npz = OUT / "masks" / f"{pid}.npz"
        pred = crlm._load_packed(npz, "pred") if npz.is_file() else None
        ref_npz = OUT / "reference" / f"{pid}.npz"
        has2 = "ref2" in np.load(ref_npz)
        ref1 = crlm._load_packed(ref_npz, "ref")
        ref2 = crlm._load_packed(ref_npz, "ref2") if has2 else None
        record: dict[str, Any] = {"patient_id": pid, "image_id": pid}
        record.update(score_case(pred, ref1, ref2, pred_row))
        record["ref_voxels"] = int(ref1.sum())
        record["ref_volume_tertile"] = volume_tertile(r["ref_volume_ml"], cuts)
        record["interrater_dice"] = r.get("interrater_dice")
        record["pred_volume_ml"] = pred_row.get(VOLUME_KEY)
        record["infra_rerun"] = crlm.infra_failed(pid, OUT)
        out.append(record)
    frame = pd.DataFrame(out)
    target = OUT / "evidence.parquet"
    frame.to_parquet(target, index=False)
    crlm.sensitivity_frame(frame).to_parquet(OUT / "evidence_conservative.parquet", index=False)
    print(f"{len(frame)} casos; status: {frame.status.value_counts().to_dict()} -> {target}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("download", "index", "select", "reference", "lineage", "evidence"):
        sub.add_parser(name)
    lm = sub.add_parser("lineage-meta")
    lm.add_argument("--weights-dir", type=Path, default=WEIGHTS)
    p = sub.add_parser("predict")
    p.add_argument("--weights-dir", type=Path, default=WEIGHTS)
    p.add_argument("--one", action="append", default=[])
    args = parser.parse_args()
    if args.cmd == "download":
        download()
    elif args.cmd == "index":
        print(index())
    elif args.cmd == "select":
        print(write_selection())
    elif args.cmd == "reference":
        print(reference())
    elif args.cmd == "lineage":
        print(lineage())
    elif args.cmd == "lineage-meta":
        print(lineage_meta(args.weights_dir))
    elif args.cmd == "predict":
        predict(args.one, args.weights_dir)
    elif args.cmd == "evidence":
        print(evidence())
    return 0


if __name__ == "__main__":
    sys.exit(main())
