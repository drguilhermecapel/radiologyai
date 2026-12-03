"""Orquestrador da linha de base: dataset em disco → artefato de avaliação.

Existe para que o notebook do Colab seja **fino**: uma chamada de função no
kernel, em vez de células ``!python -m ...``. A diferença importa por dois
motivos que já custaram uma execução inteira:

1. Um subprocesso ``!python`` não herda o ``sys.path`` do kernel. Se o pacote
   não estiver instalado (o ``pip install -e .`` falha em silêncio quando a
   versão do Python não bate), o comando quebra com ``No module named`` e o
   notebook **continua** — até morrer numa célula posterior com um erro que
   não tem nada a ver com a causa.
2. Uma função no kernel levanta exceção. "Executar tudo" para na célula certa,
   com o traceback certo.

Toda a lógica aqui é testada localmente sobre um dataset sintético em formato
NIH, sem depender do Colab.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from radiologyai.data.manifest import Manifest
from radiologyai.data.nih_cxr14 import build_manifest
from radiologyai.errors import EvaluationError
from radiologyai.evaluation.predict_dataset import predict_manifest
from radiologyai.evaluation.runner import EvaluationConfig, check_leakage, run_evaluation
from radiologyai.evidence.provenance import sha256_file
from radiologyai.models import get_card
from radiologyai.models.backends import build_backend

DEFAULT_CARD = "xrv-densenet121-pc"
DEFAULT_SEED = 20260101


def _nih_adapter(data_root: Path) -> tuple[Any, Any, tuple[str, ...]]:
    """(construtor de manifest, resolvedor de caminho, limitações) do NIH."""
    from radiologyai.data.nih_cxr14 import (
        LIMITATIONS,
        build_manifest,
        discover_image_dirs,
        find_image,
    )

    image_dirs = discover_image_dirs(data_root)
    if not image_dirs:
        raise EvaluationError(
            f"nenhum diretório de imagens em {data_root}. Esperado images_0xx/images/ "
            "(distribuição oficial e Kaggle) ou images/."
        )
    return (
        lambda: build_manifest(data_root, split="test"),
        lambda image_id: find_image(image_id, image_dirs),
        LIMITATIONS,
    )


def _chexpert_adapter(data_root: Path) -> tuple[Any, Any, tuple[str, ...]]:
    """Conjunto de validação do CheXpert — rótulos por consenso de radiologistas."""
    from radiologyai.data.chexpert import (
        LIMITATIONS,
        build_valid_manifest,
        resolve_image_path,
    )

    return (
        lambda: build_valid_manifest(data_root, frontal_only=True),
        lambda image_id: resolve_image_path(image_id, data_root),
        LIMITATIONS,
    )


DATASETS: dict[str, Any] = {"nih-cxr14": _nih_adapter, "chexpert-valid": _chexpert_adapter}


@dataclass(frozen=True)
class BaselineResult:
    """Saída de :func:`run_baseline`."""

    run_dir: Path
    manifest_path: Path
    n_images: int
    n_patients: int
    leakage_status: str
    macro_auroc: float | None

    @property
    def metrics(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(
            (self.run_dir / "metrics.json").read_text(encoding="utf-8")
        )
        return data


def prepare_manifest(
    data_root: str | Path,
    manifest_path: str | Path,
    *,
    split: str = "test",
    limit: int = 0,
) -> Manifest:
    """Constrói e grava o manifest do split pedido."""
    manifest = build_manifest(data_root, split=split)
    if limit:
        manifest.rows = manifest.rows[:limit]
    manifest.to_csv(manifest_path)
    return manifest


def _verify_input_manifest(path: Path, expected: Manifest) -> None:
    try:
        supplied = Manifest.from_csv(path, name=expected.name, split=expected.split)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EvaluationError(f"manifest inválido: {path}") from exc

    # O CSV legado representa rótulos ausentes como zero. A referência do
    # dataset continua sendo a fonte dos rótulos desconhecidos na inferência.
    expected_rows = {
        row.image_id: replace(
            row,
            labels={k: row.labels.get(k, 0) for k in expected.label_names},
            patient_age_years=(
                None if row.patient_age_years is None else float(f"{row.patient_age_years:.1f}")
            ),
        )
        for row in expected
    }
    if len(supplied) != len(expected_rows) or supplied.label_names != expected.label_names:
        raise EvaluationError("manifest não corresponde ao split e aos rótulos do dataset")
    checksums: dict[str, str | None] = {}
    for row in supplied:
        canonical = expected_rows.get(row.image_id)
        if canonical != replace(row, sha256=None) or row.image_id in checksums:
            raise EvaluationError("manifest diverge da referência oficial do dataset")
        checksums[row.image_id] = row.sha256
    expected.rows = [replace(row, sha256=checksums[row.image_id]) for row in expected]


def run_baseline(
    data_root: str | Path,
    artifacts_dir: str | Path,
    *,
    dataset: str = "nih-cxr14",
    card_id: str = DEFAULT_CARD,
    manifest_path: str | Path | None = None,
    input_manifest: str | Path | None = None,
    device: str = "cpu",
    seed: int = DEFAULT_SEED,
    n_bootstrap: int = 2000,
    batch_size: int = 32,
    limit: int = 0,
    log: Callable[[str], Any] = print,
) -> BaselineResult:
    """Executa a linha de base completa e devolve o diretório do artefato.

    Args:
        data_root: diretório com o CSV oficial, ``test_list.txt`` e as imagens.
        artifacts_dir: raiz de ``artifacts/eval``.
        limit: limita o número de imagens. **Só para teste** — o resultado é
            marcado como parcial e não é a medição completa.
        log: destino das mensagens de progresso.

    Raises:
        EvaluationError: dataset incompleto, sem imagens, ou manifest vazio.
        ModelNotFoundError, WeightsIntegrityError, BackendUnavailableError:
            propagadas do carregamento do modelo — nunca absorvidas.
    """
    data_root = Path(data_root)
    artifacts_dir = Path(artifacts_dir)
    manifest_path = (
        Path(manifest_path) if manifest_path else artifacts_dir / "manifests" / "nih_cxr14_test.csv"
    )

    if dataset not in DATASETS:
        raise EvaluationError(f"dataset {dataset!r} desconhecido; disponíveis: {sorted(DATASETS)}")
    if not data_root.is_dir():
        raise EvaluationError(f"diretório do dataset não encontrado: {data_root}")
    if limit < 0 or n_bootstrap < 1 or batch_size < 1:
        raise EvaluationError("limit deve ser ≥ 0 e bootstrap e batch_size devem ser positivos")

    log(f"dataset: {dataset} em {data_root}")
    construir, resolver, limitacoes = DATASETS[dataset](data_root)

    manifest = construir()
    if input_manifest is not None:
        source = Path(input_manifest)
        if source.resolve() == manifest_path.resolve():
            raise EvaluationError("o manifest de entrada deve ser diferente do arquivo de saída")
        _verify_input_manifest(source, manifest)
    if limit:
        manifest.rows = manifest.rows[:limit]
    if not manifest.rows:
        raise EvaluationError("manifest sem imagens")

    for row in manifest:
        image = resolver(row.image_id)
        if not image.resolve().is_relative_to(data_root.resolve()):
            raise EvaluationError("manifest referencia uma imagem fora da raiz do dataset")
        if row.sha256 is not None and sha256_file(image) != row.sha256:
            raise EvaluationError(f"sha256 da imagem diverge do manifest: {row.image_id}")

    manifest.to_csv(manifest_path)
    log(
        f"manifest: {len(manifest)} imagens · {len(manifest.patient_ids)} pacientes "
        f"· split {manifest.split} · sha256 {manifest.sha256()[:16]}…"
    )
    if limit:
        log(f"AVISO: limitado a {limit} imagens — resultado NÃO é a medição completa.")

    card = get_card(card_id)
    leakage = check_leakage(card, manifest, evaluated_key=dataset)
    if leakage == "in-distribution":
        log(
            "AVISO: este dataset consta entre os dados de treino do modelo. "
            "O resultado será in-distribution, NÃO validação externa."
        )
    else:
        log(f"vazamento: {leakage}")

    log(f"carregando {card.card_id} (verificando sha256 dos pesos)…")
    backend = build_backend(card)
    if device != "cpu" and hasattr(backend, "to"):
        backend.to(device)
    log(f"backend pronto em {device}")

    total = len(manifest)
    last_reported = {"pct": -1}

    def progress(done: int, _total: int) -> None:
        pct = int(100 * done / total)
        if pct // 10 > last_reported["pct"] // 10 or done == total:
            last_reported["pct"] = pct
            log(f"  inferência {done}/{total} ({pct}%)")

    scores = predict_manifest(
        backend=backend,
        manifest=manifest,
        resolve_path=resolver,
        batch_size=batch_size,
        progress=progress,
    )

    run_dir = run_evaluation(
        card=card,
        backend=backend,
        manifest=manifest,
        y_score=scores,
        output_dir=artifacts_dir,
        config=EvaluationConfig(seed=seed, n_bootstrap=n_bootstrap),
        dataset_limitations=limitacoes,
        evaluated_key=dataset,
    )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    log(f"artefato: {run_dir}")

    return BaselineResult(
        run_dir=run_dir,
        manifest_path=manifest_path,
        n_images=len(manifest),
        n_patients=len(manifest.patient_ids),
        leakage_status=leakage,
        macro_auroc=metrics["macro_auroc"],
    )


def summarize(result: BaselineResult, log: Callable[[str], Any] = print) -> None:
    """Imprime o resumo do artefato, na mesma forma usada pelo notebook."""
    m = result.metrics
    log(f"AUROC macro: {m['macro_auroc']}")
    log(f"rótulos avaliados: {m['n_labels_evaluated']}")
    log(
        f"externo ao treino: {m['dataset']['external_to_training_data']} "
        f"({m['dataset']['leakage_status']})"
    )
    log(f"imagens/pacientes: {m['dataset']['n_images']} / {m['dataset']['n_patients']}")
    log("")
    for name, e in sorted(m["per_label"].items(), key=lambda kv: -kv[1]["auroc"]):
        lo, hi = e["auroc_ci95"]
        log(f"  {name:<26} {e['auroc']:.3f}  IC95 [{lo:.3f}, {hi:.3f}]  n+={e['n_pos']:>5}")
    if m["not_evaluated"]:
        log("")
        log("não avaliados:")
        for x in m["not_evaluated"]:
            log(f"  {x['label']:<28} {x['reason']}")
