#!/usr/bin/env bash
# Executado pelo workflow no runner autorizado com o dataset montado.
set -euo pipefail

if [[ ! -d "$EVAL_DATA_ROOT" ]]; then
    echo "Diretório do dataset não encontrado." >&2
    exit 1
fi
if [[ -n "${EVAL_MANIFEST:-}" && ! -s "$EVAL_MANIFEST" ]]; then
    echo "Manifest ausente ou vazio." >&2
    exit 1
fi

run_dir="$(mktemp -d "$RUNNER_TEMP/radiologyai-eval.XXXXXXXX")"
trap 'rm -rf -- "$run_dir"' EXIT
args=(--card "$EVAL_CARD" --dataset "$EVAL_DATASET" --data-root "$EVAL_DATA_ROOT"
      --limit "$EVAL_LIMIT" --bootstrap "$EVAL_BOOTSTRAP" --seed "$EVAL_SEED"
      --out "$run_dir")
if [[ -n "${EVAL_MANIFEST:-}" ]]; then
    args+=(--input-manifest "$EVAL_MANIFEST")
fi

uv run --no-sync radiologyai selftest
uv run --no-sync radiologyai evaluate "${args[@]}"

shopt -s nullglob
metrics=("$run_dir"/*/metrics.json)
if (( ${#metrics[@]} != 1 )) || [[ ! -s "${metrics[0]}" ]]; then
    echo "A avaliação deve produzir exatamente um arquivo de métricas agregado e não vazio." >&2
    exit 1
fi

# O artefato contém somente o JSON agregado; manifests e resultados por imagem ficam locais.
{
    printf 'metrics=%s\n' "${metrics[0]}"
    printf 'run_dir=%s\n' "$run_dir"
} >> "$GITHUB_OUTPUT"
trap - EXIT
