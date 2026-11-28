"""Biblioteca dos scripts de conjuntos credenciados (não faz parte do pacote).

Leitores de rótulo dos conjuntos que exigem credencial pessoal do responsável
(VinDr-CXR e MIMIC-CXR-JPG na PhysioNet, CheXpert na Stanford AIMI, RSNA no
Kaggle/RSNA). Nenhum dado é baixado aqui: cada leitor recebe o diretório que o
próprio responsável baixou com ``cred_download.py`` e devolve uma tabela com uma
linha por unidade de avaliação (imagem ou estudo):

    image_id, patient_id, sex, age, view, paths, y_<chave>...

``paths`` é a lista (separada por ``|``) dos arquivos de imagem da unidade, relativa
à raiz do conjunto; ``y_<chave>`` usa a chave do manifesto do modelo (ex.:
``pulmonary_edema``) e vale 1, 0 ou ausente (``NA``). Regras fixas:

* rótulo incerto (``-1``) vira **ausente**, nunca negativo;
* só entram rótulos com correspondência semântica direta (tabelas ``*_MAP``);
  achado sem par direto fica de fora e é declarado em ``*_NOT_MAPPED``;
* coluna esperada ausente no arquivo é erro (nada é preenchido por omissão).

Credenciais nunca passam por aqui; ver ``cred_download.py``.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

MEDAI_CACHE = Path(os.environ.get("MEDAI_CACHE", "/root/medai-cache"))
DATASETS_ROOT = MEDAI_CACHE / "datasets"
EVAL_PREDS = Path(os.environ.get("MEDAI_EVAL_PREDS", str(MEDAI_CACHE / "eval-preds")))

PATH_SEP = "|"


class DataError(ValueError):
    """Arquivo de rótulos com formato diferente do esperado."""


def norm(name: str) -> str:
    """Nome de coluna normalizado: minúsculas, não alfanumérico -> ``_``."""
    return re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_")


# --------------------------------------------------------------------------- #
# Integridade
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    """``{caminho_relativo: sha256}`` de um SHA256SUMS(.txt) no formato do coreutils."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            raise DataError(f"linha inválida de SHA256SUMS: {line!r}")
        name = parts[1].lstrip("*").strip()
        if name.startswith("./"):
            name = name[2:]
        if name.startswith("/") or ".." in Path(name).parts:
            raise DataError(f"caminho inseguro em SHA256SUMS: {name!r}")
        out[name] = parts[0].lower()
    return out


def verify_sha256sums(
    root: Path, sums: Mapping[str, str], only: Iterable[str] | None = None
) -> dict[str, list[str]]:
    """Confere os arquivos presentes contra o SHA256SUMS publicado.

    Devolve ``{"ok": [...], "mismatch": [...], "missing": [...]}``. ``only`` restringe
    a conferência a esses caminhos (download parcial).
    """
    names = sorted(sums if only is None else set(only))
    result: dict[str, list[str]] = {"ok": [], "mismatch": [], "missing": []}
    for name in names:
        if name not in sums:
            result["missing"].append(name)
            continue
        path = root / name
        if not path.is_file():
            result["missing"].append(name)
        elif sha256_file(path) == sums[name]:
            result["ok"].append(name)
        else:
            result["mismatch"].append(name)
    return result


def write_local_sha256sums(root: Path, files: Iterable[Path], out: Path) -> int:
    """Grava o SHA256SUMS **local** (fonte sem checksum publicado). Devolve o nº de arquivos."""
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in sorted(files)]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def mask_secret_url(url: str) -> str:
    """URL com a query string (token SAS etc.) mascarada, para log."""
    return re.sub(r"\?.*$", "?<omitido>", url)


# --------------------------------------------------------------------------- #
# Mapas de rótulo (chave do manifesto -> nome no conjunto)
# --------------------------------------------------------------------------- #
# Observações do CheXpert (mesmo vocabulário no rotulador CheXpert do MIMIC-CXR-JPG
# e no teste do CheXpert). Igual a radiologyai.data.chexpert.CHEXPERT_TO_XRV.
CHEXPERT_MAP: dict[str, str] = {
    "atelectasis": "Atelectasis",
    "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation",
    "pulmonary_edema": "Edema",
    "enlarged_cardiomediastinum": "Enlarged Cardiomediastinum",
    "fracture": "Fracture",
    "lung_lesion": "Lung Lesion",
    "lung_opacity": "Lung Opacity",
    "pleural_effusion": "Pleural Effusion",
    "pneumonia": "Pneumonia",
    "pneumothorax": "Pneumothorax",
}
CHEXPERT_NOT_MAPPED = ("No Finding", "Pleural Other", "Support Devices")

# VinDr-CXR (image_labels_test.csv; nomes conforme a página do projeto na PhysioNet,
# comparados após normalização). Ficam de fora: 'Lung Opacity' (no VinDr é opacidade
# não classificada noutro rótulo; no CheXpert/xrv é a classe-mãe de consolidação,
# edema etc.), 'Rib fracture'/'Clavicle fracture' (só dois ossos; o 'fracture' do xrv
# é qualquer fratura), 'Aortic enlargement' (não é mediastino alargado), 'ILD'.
VINDR_MAP: dict[str, str] = {
    "atelectasis": "Atelectasis",
    "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation",
    "pulmonary_edema": "Edema",
    "emphysema": "Emphysema",
    "infiltration": "Infiltration",
    "pleural_effusion": "Pleural effusion",
    "pleural_thickening": "Pleural thickening",
    "pneumothorax": "Pneumothorax",
    "fibrosis": "Pulmonary fibrosis",
    "lung_lesion": "Nodule/Mass",
    "pneumonia": "Pneumonia",
}
VINDR_NOT_MAPPED = (
    "Aortic enlargement",
    "Calcification",
    "Clavicle fracture",
    "Enlarged PA",
    "ILD",
    "Lung cavity",
    "Lung cyst",
    "Lung Opacity",
    "Mediastinal shift",
    "Other lesion",
    "Rib fracture",
    "Lung tumor",
    "Tuberculosis",
    "Other diseases",
    "COPD",
    "No finding",
)

# RSNA Pneumonia: Target = opacidade pulmonar que pode representar pneumonia.
RSNA_PNEUMONIA_MAP: dict[str, str] = {"pneumonia": "Target"}

FRONTAL_VIEWS = frozenset({"PA", "AP"})


def _require_columns(columns: Iterable[str], wanted: Iterable[str], what: str) -> dict[str, str]:
    """``{nome_esperado: nome_real}`` comparando nomes normalizados; ausente -> erro."""
    by_norm = {norm(c): c for c in columns}
    out: dict[str, str] = {}
    missing = []
    for w in wanted:
        real = by_norm.get(norm(w))
        if real is None:
            missing.append(w)
        else:
            out[w] = real
    if missing:
        raise DataError(f"{what}: colunas ausentes {missing}; presentes {sorted(columns)}")
    return out


def tristate(value: Any, *, blank_is_negative: bool) -> float | None:
    """1/0 do rótulo; ``-1`` (incerto) -> ``None``; vazio -> 0 ou ``None`` conforme a regra."""
    if value is None:
        return 0.0 if blank_is_negative else None
    if isinstance(value, float) and value != value:  # NaN
        return 0.0 if blank_is_negative else None
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return 0.0 if blank_is_negative else None
    num = float(text)
    if num == 1.0:
        return 1.0
    if num == 0.0:
        return 0.0
    if num == -1.0:
        return None
    raise DataError(f"valor de rótulo inesperado: {value!r}")


def _finish(frame: Any, keys: Iterable[str]) -> Any:
    """Tipos finais: rótulos como Float64 com NA; ids como texto."""
    for key in keys:
        frame[f"y_{key}"] = frame[f"y_{key}"].astype("Float64")
    frame["image_id"] = frame["image_id"].astype(str)
    frame["patient_id"] = frame["patient_id"].astype(str)
    return frame.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# VinDr-CXR (teste oficial, consenso de 5 radiologistas)
# --------------------------------------------------------------------------- #
VINDR_LABELS = "annotations/image_labels_test.csv"


def find_vindr_image(root: Path, image_id: str) -> str:
    """Caminho relativo do DICOM de teste (``test/<id>.dicom`` ou ``.dcm``)."""
    for name in (f"{d}/{image_id}.{ext}" for d in ("test", "Test") for ext in ("dicom", "dcm")):
        if (root / name).is_file():
            return name
    raise DataError(f"VinDr: imagem de teste {image_id} ausente em {root / 'test'}")


def read_vindr_test(root: Path, *, check_images: bool = True) -> Any:
    """VinDr-CXR, teste: uma linha por imagem, rótulo de consenso (0/1).

    O VinDr não publica id de paciente no CSV: cada imagem é tratada como um
    paciente (declarado como ressalva no plano).
    """
    import pandas as pd

    raw = pd.read_csv(root / VINDR_LABELS, dtype=str)
    cols = _require_columns(raw.columns, ["image_id", *VINDR_MAP.values()], VINDR_LABELS)
    if raw[cols["image_id"]].duplicated().any():
        # o teste traz só o consenso; id repetido indicaria leitura por radiologista
        raise DataError(f"{VINDR_LABELS}: image_id repetido (esperado 1 linha por imagem)")
    out = pd.DataFrame({"image_id": raw[cols["image_id"]]})
    out["patient_id"] = out["image_id"]
    out["sex"] = None
    out["age"] = None
    out["view"] = None
    if check_images:
        out["paths"] = [find_vindr_image(root, i) for i in out["image_id"]]
    else:
        out["paths"] = [f"test/{i}.dicom" for i in out["image_id"]]
    for key, name in VINDR_MAP.items():
        out[f"y_{key}"] = [tristate(v, blank_is_negative=False) for v in raw[cols[name]]]
    return _finish(out, VINDR_MAP)


# --------------------------------------------------------------------------- #
# MIMIC-CXR-JPG 2.1.0
# --------------------------------------------------------------------------- #
MIMIC_SPLIT = "mimic-cxr-2.0.0-split.csv.gz"
MIMIC_META = "mimic-cxr-2.0.0-metadata.csv.gz"
MIMIC_CHEXPERT = "mimic-cxr-2.0.0-chexpert.csv.gz"
MIMIC_RADIOLOGIST = "mimic-cxr-2.1.0-test-set-labeled.csv"


def mimic_jpg_path(subject_id: str, study_id: str, dicom_id: str) -> str:
    """Caminho relativo do JPG no layout ``files/pXX/pSUBJECT/sSTUDY/DICOM.jpg``."""
    return f"files/p{subject_id[:2]}/p{subject_id}/s{study_id}/{dicom_id}.jpg"


def _mimic_frontal_test_images(root: Path) -> Any:
    import pandas as pd

    split = pd.read_csv(root / MIMIC_SPLIT, dtype=str)
    meta = pd.read_csv(root / MIMIC_META, dtype=str)
    _require_columns(split.columns, ["dicom_id", "study_id", "subject_id", "split"], MIMIC_SPLIT)
    _require_columns(meta.columns, ["dicom_id", "ViewPosition"], MIMIC_META)
    test = split[split["split"] == "test"]
    test = test.merge(meta[["dicom_id", "ViewPosition"]], on="dicom_id", how="left")
    test = test[test["ViewPosition"].isin(FRONTAL_VIEWS)].copy()
    test["path"] = [
        mimic_jpg_path(s, st, d)
        for s, st, d in zip(test["subject_id"], test["study_id"], test["dicom_id"], strict=True)
    ]
    return test


def read_mimic_test(root: Path) -> Any:
    """MIMIC-CXR-JPG, split oficial de teste, imagens frontais; rótulo do CheXpert labeler.

    Unidade = imagem; o rótulo é do estudo (laudo). ``1`` positivo, ``0`` negativo,
    ``-1`` incerto -> ausente, vazio (não mencionado no laudo) -> negativo
    (convenção do CheXpert; ressalva declarada no plano).
    """
    import pandas as pd

    images = _mimic_frontal_test_images(root)
    labels = pd.read_csv(root / MIMIC_CHEXPERT, dtype=str)
    cols = _require_columns(labels.columns, ["study_id", *CHEXPERT_MAP.values()], MIMIC_CHEXPERT)
    merged = images.merge(labels, on="study_id", how="inner", suffixes=("", "_lab"))
    out = pd.DataFrame(
        {
            "image_id": merged["dicom_id"],
            "patient_id": merged["subject_id"],
            "sex": None,
            "age": None,
            "view": merged["ViewPosition"],
            "paths": merged["path"],
        }
    )
    for key, name in CHEXPERT_MAP.items():
        out[f"y_{key}"] = [tristate(v, blank_is_negative=True) for v in merged[cols[name]]]
    return _finish(out, CHEXPERT_MAP)


def read_mimic_radiologist(root: Path) -> Any:
    """Estudos do teste com laudo anotado por radiologista (``test-set-labeled``).

    Unidade = estudo (rótulo é do laudo): ``paths`` lista as imagens frontais do
    estudo; o escore do estudo é o máximo dos logits das frontais (pré-especificado
    em ``cred_evidence.py``). Estudo sem imagem frontal no teste é descartado.
    """
    import pandas as pd

    images = _mimic_frontal_test_images(root)
    labels = pd.read_csv(root / MIMIC_RADIOLOGIST, dtype=str)
    cols = _require_columns(labels.columns, ["study_id", *CHEXPERT_MAP.values()], MIMIC_RADIOLOGIST)
    labels["study_id"] = labels[cols["study_id"]].str.replace(r"^s", "", regex=True)
    grouped = images.groupby("study_id").agg(
        subject_id=("subject_id", "first"),
        paths=("path", lambda s: PATH_SEP.join(sorted(s))),
        views=("ViewPosition", lambda s: ",".join(sorted(set(s)))),
    )
    merged = labels.merge(grouped, left_on="study_id", right_index=True, how="inner")
    out = pd.DataFrame(
        {
            "image_id": "s" + merged["study_id"],
            "patient_id": merged["subject_id"],
            "sex": None,
            "age": None,
            "view": merged["views"],
            "paths": merged["paths"],
        }
    )
    for key, name in CHEXPERT_MAP.items():
        out[f"y_{key}"] = [tristate(v, blank_is_negative=True) for v in merged[cols[name]]]
    return _finish(out, CHEXPERT_MAP)


# --------------------------------------------------------------------------- #
# CheXpert (validação: 3 radiologistas; teste: maioria de 5 radiologistas)
# --------------------------------------------------------------------------- #
_CHEX_PATIENT = re.compile(r"(patient\d+)")
_CHEX_ROOT = re.compile(r"^CheXpert-v1\.0(-small)?/")


def _chexpert_patient(path: str) -> str:
    m = _CHEX_PATIENT.search(path)
    if not m:
        raise DataError(f"CheXpert: caminho sem patientNNNNN: {path!r}")
    return m.group(1)


def read_chexpert_valid(root: Path) -> Any:
    """``valid.csv``: imagens frontais, rótulo de consenso (0/1). Unidade = imagem."""
    import pandas as pd

    raw = pd.read_csv(root / "valid.csv", dtype=str)
    cols = _require_columns(
        raw.columns,
        ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", *CHEXPERT_MAP.values()],
        "valid.csv",
    )
    raw = raw[raw[cols["Frontal/Lateral"]] == "Frontal"]
    paths = [_CHEX_ROOT.sub("", p) for p in raw[cols["Path"]]]
    out = pd.DataFrame(
        {
            "image_id": paths,
            "patient_id": [_chexpert_patient(p) for p in paths],
            "sex": [{"Male": "M", "Female": "F"}.get(s) for s in raw[cols["Sex"]]],
            "age": pd.to_numeric(raw[cols["Age"]], errors="coerce").to_numpy(),
            "view": raw[cols["AP/PA"]].to_numpy(),
            "paths": paths,
        }
    )
    for key, name in CHEXPERT_MAP.items():
        out[f"y_{key}"] = [tristate(v, blank_is_negative=False) for v in raw[cols[name]]]
    return _finish(out, CHEXPERT_MAP)


def read_chexpert_test(root: Path, groundtruth: Path) -> Any:
    """Teste do CheXpert (Irvin 2019): ``groundtruth.csv`` por estudo + imagens frontais.

    ``root`` contém ``test/patientN/studyM/viewK_frontal.jpg`` (imagens do teste,
    Stanford AIMI). Unidade = estudo; escore = máximo dos logits das frontais.
    """
    import pandas as pd

    raw = pd.read_csv(groundtruth, dtype=str)
    cols = _require_columns(raw.columns, ["Study", *CHEXPERT_MAP.values()], "groundtruth.csv")
    rows = []
    for _, r in raw.iterrows():
        study = _CHEX_ROOT.sub("", str(r[cols["Study"]])).rstrip("/")
        frontal = sorted(
            p.relative_to(root).as_posix() for p in (root / study).glob("*frontal*.jpg")
        )
        if not frontal:
            raise DataError(f"CheXpert teste: estudo {study} sem imagem frontal em {root}")
        row: dict[str, Any] = {
            "image_id": study,
            "patient_id": _chexpert_patient(study),
            "sex": None,
            "age": None,
            "view": None,
            "paths": PATH_SEP.join(frontal),
        }
        for key, name in CHEXPERT_MAP.items():
            row[f"y_{key}"] = tristate(r[cols[name]], blank_is_negative=False)
        rows.append(row)
    return _finish(pd.DataFrame(rows), CHEXPERT_MAP)


# --------------------------------------------------------------------------- #
# RSNA Pneumonia Detection Challenge (Kaggle, stage_2_train_labels.csv)
# --------------------------------------------------------------------------- #
RSNA_PNEUMONIA_LABELS = "stage_2_train_labels.csv"


def read_rsna_pneumonia(root: Path) -> Any:
    """Uma linha por imagem; ``Target`` = 1 se houver alguma caixa de opacidade.

    O CSV tem uma linha por caixa; a imagem é positiva se alguma linha tem
    ``Target == 1``. ``patientId`` do Kaggle é um id por imagem (sem id de paciente
    do NIH): cada imagem é tratada como paciente (ressalva no plano).
    """
    import pandas as pd

    raw = pd.read_csv(root / RSNA_PNEUMONIA_LABELS, dtype=str)
    cols = _require_columns(raw.columns, ["patientId", "Target"], RSNA_PNEUMONIA_LABELS)
    target = raw[cols["Target"]].astype(int)
    if not set(target.unique()) <= {0, 1}:
        raise DataError(f"{RSNA_PNEUMONIA_LABELS}: Target fora de {{0, 1}}")
    per_image = target.groupby(raw[cols["patientId"]]).max()
    out = pd.DataFrame(
        {
            "image_id": per_image.index.astype(str),
            "patient_id": per_image.index.astype(str),
            "sex": None,
            "age": None,
            "view": None,
            "paths": [f"stage_2_train_images/{i}.dcm" for i in per_image.index],
            "y_pneumonia": per_image.to_numpy().astype(float),
        }
    )
    return _finish(out, RSNA_PNEUMONIA_MAP)


# --------------------------------------------------------------------------- #
# RSNA Screening Mammography (Kaggle, train.csv): seleção para densidade
# --------------------------------------------------------------------------- #
RSNA_MAMMO_SALT = "medai-rsna-mammo-density-v1"
RSNA_MAMMO_N_PATIENTS = 600
RSNA_MAMMO_VIEW = "CC"
DENSITY_DENSE = {"A": 0, "B": 0, "C": 1, "D": 1}


def _h(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def select_rsna_mammo(train_csv: Path, n_patients: int = RSNA_MAMMO_N_PATIENTS) -> Any:
    """Seleção pré-especificada para densidade (determinística, sem olhar escores).

    Linhas com ``view == CC``, ``density`` em A-D e sem implante; por paciente, a mama
    (lateralidade) com menor ``sha256(SALT|pid|lado)`` e, nela, a imagem CC com menor
    ``sha256(SALT|pid|lado|image_id)``; pacientes em ordem ``sha256(SALT|pid)``, os
    primeiros ``n_patients``. ``y_dense`` = 1 para C/D, 0 para A/B.
    """
    import pandas as pd

    raw = pd.read_csv(train_csv, dtype=str)
    cols = _require_columns(
        raw.columns,
        ["site_id", "patient_id", "image_id", "laterality", "view", "age", "implant", "density"],
        "train.csv",
    )
    d = raw.rename(columns={v: k for k, v in cols.items()})
    d = d[(d["view"] == RSNA_MAMMO_VIEW) & d["density"].isin(list(DENSITY_DENSE))]
    d = d[d["implant"].fillna("0").astype(str).str.strip().isin(["0", "0.0"])]
    rows = []
    for pid, grp in d.groupby("patient_id"):
        side = min(grp["laterality"].unique(), key=lambda s: _h(RSNA_MAMMO_SALT, pid, s))
        cand = grp[grp["laterality"] == side]
        if cand["density"].nunique() != 1:
            continue  # densidade inconsistente na mesma mama: fora (regra fixa)
        best = min(cand.itertuples(), key=lambda r: _h(RSNA_MAMMO_SALT, pid, side, r.image_id))
        rows.append(
            {
                "image_id": str(best.image_id),
                "patient_id": str(pid),
                "site_id": str(best.site_id),
                "laterality": side,
                "view": RSNA_MAMMO_VIEW,
                "age": pd.to_numeric(best.age, errors="coerce"),
                "sex": "F",
                "density": best.density,
                "paths": f"train_images/{pid}/{best.image_id}.dcm",
                "y_dense": float(DENSITY_DENSE[best.density]),
                "order": _h(RSNA_MAMMO_SALT, str(pid)),
            }
        )
    sel = pd.DataFrame(rows).sort_values("order").head(n_patients).drop(columns="order")
    return sel.reset_index(drop=True)
