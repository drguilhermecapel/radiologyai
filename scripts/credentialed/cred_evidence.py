#!/usr/bin/env python3
"""Conjuntos credenciados -> fábrica de evidência (conversão e itens do plano).

``convert``
    ``<preds>/<modelo>/<conjunto>/predictions.parquet`` (de ``cred_predict.py``) ->
    ``evidence.parquet`` ao lado, com ``y_true__<chave>`` e ``y_score__<chave>`` (logit)
    para cada rótulo do manifesto que tem par semântico direto no conjunto
    (``credlib.*_MAP``). Nada é inventado: rótulo sem par não entra.

``plan``
    Itens pré-especificados (um por modelo x conjunto x rótulo) com ``status`` e
    ``reason``. ``--append`` acrescenta ao fim de ``evidence/measured/plan.yaml``
    (relido na hora; nenhum item existente é tocado; id repetido é erro).

``flip``
    Depois das predições completas: ``pending`` -> ``measure`` nos itens dos conjuntos
    pedidos (só o status e o motivo mudam; recusa se faltar predição ou linhagem).

``ids``
    Lista Markdown dos ids pendentes, para a seção de pendentes do HONEST_STATUS.

Uso::

    python scripts/credentialed/cred_evidence.py plan --status pending \\
        --reason "aguarda credenciamento do responsável (PhysioNet)" --append
    python scripts/credentialed/cred_evidence.py convert --datasets vindr-cxr-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import credlib  # noqa: E402
from cred_predict import MODELS  # noqa: E402

ROOT = HERE.parents[1]
MANIFESTS = ROOT / "src" / "radiologyai" / "analysis" / "manifests"
PLAN = ROOT / "evidence" / "measured" / "plan.yaml"
WEIGHTS_XRV = credlib.MEDAI_CACHE / "weights" / "xrv"
WEIGHTS_REGISTRY = credlib.MEDAI_CACHE / "weights" / "registry"
PREREG = (
    "Pré-especificado em 2026-11-28, antes de qualquer acesso do projeto a este conjunto "
    "(acesso pessoal do responsável ainda não obtido); passa a 'measure' só com as "
    "predições completas, sem mudar nada deste item."
)
DUA_NOTE = (
    "Termo de uso proíbe compartilhar o dado: predictions.parquet/evidence.parquet (ids de "
    "imagem e rótulos por imagem) ficam só em $MEDAI_CACHE e não são commitados; o "
    "registro medido traz apenas agregados."
)

RSNA_STAGE2_REASON = (
    "aguarda credenciamento do responsável (aceite pessoal das regras e acesso oficial "
    "ao treino Stage 2 no Kaggle)"
)
RSNA_STAGE2_DUA_NOTE = (
    "Sujeito às regras da competição Kaggle e atribuição RSNA/NIH; por política do "
    "projeto, dados, mapeamentos e predictions.parquet/evidence.parquet (ids e rótulos "
    "por imagem) ficam locais em $MEDAI_CACHE; só agregados autorizados podem sair."
)

REASONS = {
    "physionet": "aguarda credenciamento do responsável na PhysioNet (CITI + referência + DUA)",
    "aimi": "aguarda credenciamento do responsável na Stanford AIMI (Research Use Agreement)",
    "kaggle": "aguarda credenciamento do responsável (aceite das regras da competição no Kaggle)",
}

SPECS: dict[str, dict[str, Any]] = {
    "vindr-cxr-test": {
        "dataset_id": "vindr-cxr",
        "map": credlib.VINDR_MAP,
        "access": "physionet",
        "reference_standard": "radiologist_adjudicated",
        "population": (
            "VinDr-CXR 1.0.0 (PhysioNet, Vietnã); split oficial de teste: 3.000 exames "
            "(2.052 normais, 948 anormais), rótulo de consenso de 5 radiologistas (3 leitores "
            "e revisão por 2 seniores; página do projeto); annotations/image_labels_test.csv"
        ),
        "caveats": [
            "O CSV de teste não traz id de paciente: cada imagem é tratada como um paciente.",
            "'Nodule/Mass' comparado a lung_lesion; 'Lung Opacity' (no VinDr, opacidade não "
            "classificada noutro rótulo), fraturas de costela/clavícula, 'Aortic enlargement' "
            "e ILD ficam de fora por não terem par direto.",
            "Prevalência de anormais (~32%) fixada pelo desenho do teste; VPP/VPN não generalizam.",
            "DICOM lido pelo carregador do produto (load_path); fotometria do VinDr não "
            "conferida neste projeto.",
        ],
    },
    "mimic-cxr-jpg-test": {
        "dataset_id": "mimic-cxr",
        "map": credlib.CHEXPERT_MAP,
        "access": "physionet",
        "reference_standard": "report_nlp",
        "population": (
            "MIMIC-CXR-JPG 2.1.0 (PhysioNet; Beth Israel Deaconess Medical Center, Boston, "
            "EUA); split oficial de teste (mimic-cxr-2.0.0-split.csv.gz), só frontais PA/AP "
            "(ViewPosition do metadata); rótulos do CheXpert labeler sobre o laudo"
        ),
        "caveats": [
            "Rótulo do estudo (laudo) aplicado a cada imagem frontal do estudo.",
            "Rotulador automático (CheXpert labeler): 1 positivo, 0 negativo, -1 incerto -> "
            "ausente (nunca negativo), vazio (não mencionado) -> negativo (convenção do "
            "CheXpert).",
            "Os modelos xrv mimic_ch, mimic_nb e all foram treinados no MIMIC-CXR: vazamento "
            "'known' (a divisão de treino do TorchXRayVision não foi conferida contra o split "
            "oficial).",
        ],
    },
    "mimic-cxr-jpg-test-radiologist": {
        "dataset_id": "mimic-cxr-test-radiologist",
        "lineage_parent": "mimic-cxr",
        "map": credlib.CHEXPERT_MAP,
        "access": "physionet",
        "reference_standard": "other",
        "population": (
            "MIMIC-CXR-JPG 2.1.0: estudos de mimic-cxr-2.1.0-test-set-labeled.csv (laudo "
            "anotado por um radiologista em 14 categorias; página do projeto) com imagem "
            "frontal no split de teste"
        ),
        "caveats": [
            "Referência: um radiologista anotou o LAUDO, não a imagem, e a diretriz mandava "
            "anotar o achado mencionado mesmo se incerto (página do projeto); -1 -> ausente, "
            "vazio -> negativo.",
            "Unidade = estudo; escore = máximo dos logits das imagens frontais do estudo "
            "(regra pré-especificada).",
            "Chave de dataset 'mimic-cxr-test-radiologist' ainda não está na tabela de "
            "linhagem (radiologyai.evidence.leakage): registrar com derived_from mimic-cxr "
            "antes de passar a 'measure'.",
        ],
    },
    "chexpert-valid": {
        "dataset_id": "chexpert-valid",
        "map": credlib.CHEXPERT_MAP,
        "access": "aimi",
        "reference_standard": "radiologist_adjudicated",
        "population": (
            "CheXpert v1.0 (Stanford Hospital, EUA), validação oficial: 234 imagens de 200 "
            "pacientes, consenso de 3 radiologistas (Irvin 2019); só frontais"
        ),
        "caveats": [
            "Conjunto pequeno: IC largos; achados raros (fratura, lesão, pneumonia, "
            "pneumotórax) tendem a não elegíveis por min_positive.",
            "Variante reduzida (CheXpert-v1.0-small, JPEG); o modelo redimensiona para 224.",
            "chex e all foram treinados no CheXpert (vazamento 'known'); uso da validação "
            "oficial na seleção dos pesos do TorchXRayVision não conferido.",
        ],
    },
    "chexpert-test": {
        "dataset_id": "chexpert-test",
        "lineage_parent": "chexpert",
        "map": credlib.CHEXPERT_MAP,
        "access": "aimi",
        "reference_standard": "radiologist_adjudicated",
        "population": (
            "CheXpert, teste oficial (Irvin 2019): 500 estudos de 500 pacientes, maioria de 5 "
            "radiologistas (groundtruth.csv de rajpurkarlab/cheXpert-test-set-labels, commit "
            "a03eb34); imagens do teste via Stanford AIMI; só frontais"
        ),
        "caveats": [
            "Unidade = estudo; escore = máximo dos logits das imagens frontais do estudo "
            "(regra pré-especificada).",
            "Mesma instituição do treino do CheXpert (pacientes disjuntos): para chex e all a "
            "linhagem dá vazamento 'known'.",
            "Chave de dataset 'chexpert-test' ainda não está na tabela de linhagem "
            "(radiologyai.evidence.leakage): registrar com derived_from chexpert antes de "
            "passar a 'measure'.",
        ],
    },
    "rsna-pneumonia-train": {
        "dataset_id": "rsna-pneumonia",
        "map": credlib.RSNA_PNEUMONIA_MAP,
        "access": "kaggle",
        "pending_reason": RSNA_STAGE2_REASON,
        "dua_note": RSNA_STAGE2_DUA_NOTE,
        "reference_standard": "other",
        "population": (
            "RSNA Pneumonia Detection Challenge 2018, exclusivamente treino oficial Stage 2 "
            "no Kaggle: stage_2_train_labels.csv e stage_2_train_images/<patientId>.dcm; "
            "imagens frontais do NIH ChestX-ray14 anotadas por radiologistas da RSNA/STR "
            "(Shih 2019, doi:10.1148/ryai.2019180041)"
        ),
        "caveats": [
            "Target = opacidade pulmonar que pode representar pneumonia (julgamento só pela "
            "imagem); a classe negativa inclui 'Not Normal' (outras anormalidades).",
            "Número de leitores por imagem do treino e adjudicação não conferidos (artigo "
            "Shih 2019 não acessado): padrão de referência declarado 'other'.",
            "Em 2026-12-14 a RSNA confirmou que não publica os rótulos nem manifesto "
            "separado do treino Stage 2 fora do Kaggle. Sem acesso oficial e integridade "
            "dos arquivos, manter pending; não substituir pelos arquivos do site da RSNA "
            "nem incluir o teste Stage 2.",
            "Imagens do NIH ChestX-ray14: nih e all têm vazamento 'known' por linhagem "
            "(all também declara RSNA-Pneumonia); não são validação externa independente "
            "nem nível A. Não combinar coortes derivadas do NIH como disjuntas.",
            "Vazamento 'none' para pc, chex, mimic_nb e mimic_ch pela linhagem declarada "
            "de treino não comprova ausência de duplicatas ou reuso na seleção.",
            "O patientId do Kaggle é por imagem, não paciente NIH: agrupamento por imagem "
            "é substituto e pode estreitar o IC; independência por paciente não demonstrada.",
        ],
    },
}


def manifest(mid: str) -> dict[str, Any]:
    data = yaml.safe_load((MANIFESTS / f"{mid}.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def manifest_labels(man: dict[str, Any]) -> dict[str, str]:
    """chave -> condition_id para os rótulos binários com condição."""
    return {
        str(lab["key"]): str(lab["condition_id"])
        for lab in man.get("labels", [])
        if lab.get("condition_id") and lab.get("kind") == "binary"
    }


def pairs(mid: str, ds: str) -> list[tuple[str, str]]:
    """(chave, condition_id) medíveis para o par modelo x conjunto."""
    labels = manifest_labels(manifest(mid))
    return [(k, c) for k, c in sorted(labels.items()) if k in SPECS[ds]["map"]]


def expected_leakage(ds: str, training: list[str]) -> str:
    """Vazamento esperado pela tabela de linhagem (para a ressalva do item)."""
    from radiologyai.errors import EvidenceError
    from radiologyai.evidence.leakage import DATASETS, assess_leakage

    spec = SPECS[ds]
    key = spec["dataset_id"] if spec["dataset_id"] in DATASETS else spec.get("lineage_parent")
    if key is None:
        return "não calculado (chave fora da tabela de linhagem)"
    try:
        leak, note = assess_leakage(key, training)
    except EvidenceError as exc:
        return f"não calculado ({exc})"
    via = "" if key == spec["dataset_id"] else f" (pela linhagem de {key})"
    return f"{leak}{via}: {note}"


# --------------------------------------------------------------------------- #
def convert_frame(pred: Any, mid: str, ds: str) -> Any:
    """predictions.parquet -> linhas da fábrica (y_true__/y_score__ por rótulo)."""
    keep = [c for c in ("image_id", "patient_id", "sex", "age", "view") if c in pred.columns]
    out = pred[keep].copy()
    out["patient_id"] = out["patient_id"].astype(str)
    for key, _cond in pairs(mid, ds):
        ycol, lcol = f"y_{key}", f"logit_{key}"
        missing = [c for c in (ycol, lcol) if c not in pred.columns]
        if missing:
            raise credlib.DataError(f"{mid}/{ds}: colunas ausentes {missing}")
        out[f"y_true__{key}"] = pred[ycol].astype("Float64")
        out[f"y_score__{key}"] = pred[lcol].astype(float)
    return out


def convert(datasets: list[str], preds_root: Path) -> int:
    import pandas as pd

    for mid in MODELS:
        for ds in datasets:
            src = preds_root / mid / ds / "predictions.parquet"
            if not src.is_file():
                print(f"AUSENTE: {src}", file=sys.stderr)
                return 1
            out = convert_frame(pd.read_parquet(src), mid, ds)
            dst = src.with_name("evidence.parquet")
            out.to_parquet(dst, index=False)
            print(f"{mid}/{ds}: {len(out)} linhas, {len(pairs(mid, ds))} rótulos -> {dst}")
    return 0


def xrv_jobs(datasets: list[str], status: str, reason: str | None) -> list[dict[str, Any]]:
    jobs = []
    for mid in MODELS:
        man = manifest(mid)
        fname = man["weights"][0]["filename"]
        training = list(man.get("training_data", []))
        for ds in datasets:
            spec = SPECS[ds]
            leak = expected_leakage(ds, training)
            for key, cond in pairs(mid, ds):
                head: dict[str, Any] = {"id": f"{mid}@{ds}#{key}", "status": status}
                head["reason"] = reason or spec.get("pending_reason", REASONS[spec["access"]])
                jobs.append(
                    {
                        **head,
                        "model_id": mid,
                        "dataset_id": spec["dataset_id"],
                        "label": key,
                        "condition_id": cond,
                        "predictions": f"{mid}/{ds}/evidence.parquet",
                        "label_column": key,
                        "score_scale": "logit",
                        "training_data": training,
                        "reference_standard": spec["reference_standard"],
                        "population": spec["population"],
                        "weights": {"model": str(WEIGHTS_XRV / fname)},
                        "manifest": mid,
                        "caveats": [
                            PREREG,
                            *spec["caveats"],
                            f"Vazamento esperado pela tabela de linhagem: {leak}",
                            spec.get("dua_note", DUA_NOTE),
                        ],
                    }
                )
    return jobs


def mammo_jobs(status: str, reason: str | None) -> list[dict[str, Any]]:
    """Densidade (monai) medida; mammoscreen excluído (treinado no RSNA)."""
    man = manifest("monai-breast-density")
    training = list(man.get("training_data", []))
    density = {
        "id": "monai-breast-density@rsna-screening-mammo",
        "status": status,
        "reason": reason or REASONS["kaggle"],
        "endpoint": "discrimination",
        "model_id": "monai-breast-density",
        "dataset_id": "rsna-screening-mammo",
        "label": "density",
        "label_column": "density",
        "condition_id": "mg.breast_density",
        "predictions": "monai-breast-density/rsna-screening-mammo/evidence.parquet",
        "score_scale": "probability",
        "training_data": training,
        "reference_standard": "other",
        "population": (
            "RSNA Screening Mammography Breast Cancer Detection (Kaggle, train.csv; 2 sites, "
            "~20 mil estudos de rastreamento). Seleção determinística "
            "(credlib.select_rsna_mammo, sal 'medai-rsna-mammo-density-v1'): só CC, densidade "
            "A-D, sem implante; por paciente a mama de menor sha256(sal|pid|lado) e nela a "
            "imagem CC de menor sha256(sal|pid|lado|image_id); pacientes em ordem "
            "sha256(sal|pid), os primeiros 600"
        ),
        "weights": {"model": str(WEIGHTS_REGISTRY / "monai-breast-density" / "model.pt")},
        "manifest": "monai-breast-density",
        "caveats": [
            PREREG,
            "Desfecho binário pré-especificado: densa (C/D, y=1) vs não densa (A/B, y=0); "
            "escore (sC + sD) / (sA + sB + sC + sD), como no item do CBIS-DDSM.",
            "Origem da densidade no train.csv (leitura do laudo do site, número de leitores) "
            "não conferida: padrão de referência declarado 'other'.",
            "Rastreamento (não enriquecido por lesão); só o train.csv tem rótulo (o teste da "
            "competição não foi liberado).",
            "Idade e incidência do CSV passadas ao carregador do produto; recusa do portão de "
            "aplicabilidade é erro na conversão (nenhuma imagem some em silêncio).",
            "Vazamento esperado: " + expected_leakage_static("rsna-screening-mammo", training),
            DUA_NOTE,
        ],
    }
    excluded = {
        "id": "mammoscreen@rsna-screening-mammo",
        "status": "excluded",
        "reason": (
            "mammoscreen foi treinado no RSNA Screening Mammography (manifesto: training_data "
            "cbis-ddsm, rsna-screening-mammo); medir nele seria vazamento 'known' sem valor "
            "de validação externa, e o teste rotulado da competição não foi liberado"
        ),
        "model_id": "mammoscreen",
        "dataset_id": "rsna-screening-mammo",
    }
    return [density, excluded]


def expected_leakage_static(dataset_key: str, training: list[str]) -> str:
    from radiologyai.errors import EvidenceError
    from radiologyai.evidence.leakage import assess_leakage

    try:
        leak, note = assess_leakage(dataset_key, training)
    except EvidenceError as exc:
        return f"não calculado ({exc})"
    return f"{leak}: {note}"


MAMMO = "rsna-screening-mammo"


def all_jobs(datasets: list[str], status: str, reason: str | None) -> list[dict[str, Any]]:
    xrv = [d for d in datasets if d in SPECS]
    mammo = mammo_jobs(status, reason) if MAMMO in datasets else []
    return [*xrv_jobs(xrv, status, reason), *mammo]


def render_jobs(jobs: list[dict[str, Any]]) -> str:
    """YAML dos itens indentado como a lista ``jobs:`` do plano."""
    text = yaml.safe_dump(jobs, allow_unicode=True, sort_keys=False, width=100)
    return "".join(f"  {line}" if line.strip() else line for line in text.splitlines(True))


BANNER = (
    "  # ------------------------------------------------------------------ Credenciados\n"
    "  # Gerado por scripts/credentialed/cred_evidence.py plan (pré-especificação). Para medir:\n"
    "  # docs/access/README.md, seção 'Depois do credenciamento'.\n"
)


def append_to_plan(jobs: list[dict[str, Any]], plan_path: Path) -> int:
    """Acrescenta os itens ao fim do plano; relê o arquivo e recusa id repetido."""
    current = plan_path.read_text(encoding="utf-8")
    data = yaml.safe_load(current)
    existing = {j["id"] for j in data["jobs"]}
    clash = sorted(existing & {j["id"] for j in jobs})
    if clash:
        print(f"ERRO: ids já no plano: {clash[:5]}... ({len(clash)})", file=sys.stderr)
        return 2
    body = BANNER + render_jobs(jobs)
    sep = "" if current.endswith("\n") else "\n"
    new = current + sep + body
    check = yaml.safe_load(new)
    if [j["id"] for j in check["jobs"][: len(data["jobs"])]] != [j["id"] for j in data["jobs"]]:
        raise SystemExit("ERRO: o acréscimo alteraria itens existentes")
    plan_path.write_text(new, encoding="utf-8")
    print(f"{len(jobs)} itens acrescentados a {plan_path}")
    return 0


def job_dataset(job_id: str) -> str:
    """Conjunto (nome da conversão) de um id ``modelo@conjunto[#rótulo]``."""
    return job_id.split("@", 1)[1].split("#", 1)[0]


def flip_to_measure(plan_path: Path, datasets: list[str], preds_root: Path) -> int:
    """``pending`` -> ``measure`` nos itens destes conjuntos (só status e motivo mudam).

    Recusa se faltar o ``evidence.parquet`` de algum item ou se a chave de dataset não
    estiver na tabela de linhagem. Edição textual: o resto do item fica byte a byte.
    """
    from radiologyai.errors import EvidenceError
    from radiologyai.evidence.leakage import lineage

    data = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    ours = {x["id"] for x in all_jobs(datasets, "pending", None)}
    targets = [
        j for j in data["jobs"]
        if j["status"] == "pending" and "@" in j["id"] and job_dataset(j["id"]) in datasets
        and j["id"] in ours
    ]  # fmt: skip
    problems = []
    for j in targets:
        try:
            lineage(j["dataset_id"])
        except EvidenceError:
            problems.append(f"{j['id']}: chave {j['dataset_id']!r} fora da tabela de linhagem")
        path = Path(j["predictions"])
        if not (path if path.is_absolute() else preds_root / path).is_file():
            problems.append(f"{j['id']}: predições ausentes ({j['predictions']})")
    if problems:
        print("ERRO: nada alterado.\n" + "\n".join(problems[:20]), file=sys.stderr)
        return 2
    ids = {j["id"] for j in targets}
    out: list[str] = []
    lines = plan_path.read_text(encoding="utf-8").splitlines(keepends=True)
    current: str | None = None
    skipping = False
    for line in lines:
        if line.startswith("  - id: "):
            current = line[len("  - id: ") :].strip().strip("'\"")
            skipping = False
        elif current in ids and skipping:
            if line.startswith("      ") or not line.strip():
                continue  # continuação do motivo
            skipping = False
        if current in ids and line == "    status: pending\n":
            line = "    status: measure\n"
        elif current in ids and line.startswith("    reason:"):
            skipping = True
            continue
        out.append(line)
    plan_path.write_text("".join(out), encoding="utf-8")
    after = {j["id"]: j for j in yaml.safe_load("".join(out))["jobs"]}
    flipped = [i for i in ids if after[i]["status"] == "measure" and "reason" not in after[i]]
    if len(flipped) != len(ids):
        raise SystemExit("ERRO: edição incompleta do plano; revise com git diff")
    print(f"{len(ids)} itens passaram a 'measure' em {plan_path}")
    return 0


def ids_markdown(jobs: list[dict[str, Any]]) -> str:
    """Lista dos ids pendentes agrupada por conjunto (para HONEST_STATUS)."""
    by_ds: dict[str, list[str]] = {}
    for j in jobs:
        if j["status"] == "pending":
            ds = job_dataset(j["id"])
            by_ds.setdefault(ds, []).append(j["id"])
    lines = []
    for ds, ids in by_ds.items():
        lines.append(f"- `{ds}` ({len(ids)}): " + ", ".join(f"`{i}`" for i in ids))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("convert", "plan", "ids", "flip"))
    ap.add_argument("--datasets", default=",".join([*SPECS, MAMMO]), help="separados por vírgula")
    ap.add_argument("--status", choices=("measure", "pending"), default="pending")
    ap.add_argument("--reason", help="motivo comum (senão, o motivo por fonte de acesso)")
    ap.add_argument("--append", action="store_true", help="acrescenta ao plan.yaml")
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--preds-root", type=Path, default=credlib.EVAL_PREDS)
    args = ap.parse_args(argv)
    datasets = [d for d in args.datasets.split(",") if d]
    unknown = sorted(set(datasets) - {*SPECS, MAMMO})
    if unknown:
        ap.error(f"conjuntos desconhecidos: {unknown}")
    if args.command == "convert":
        return convert([d for d in datasets if d in SPECS], args.preds_root)
    if args.command == "flip":
        return flip_to_measure(args.plan, datasets, args.preds_root)
    jobs = all_jobs(datasets, args.status, args.reason)
    if args.command == "ids":
        print(ids_markdown(jobs))
        return 0
    if args.append:
        return append_to_plan(jobs, args.plan)
    sys.stdout.write(render_jobs(jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
