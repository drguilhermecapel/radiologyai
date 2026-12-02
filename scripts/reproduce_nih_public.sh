#!/usr/bin/env bash
# Execução em checkout limpo. Somente a comparação agregada sai do executor.
set -euo pipefail
export MEDAI_CACHE="$RUNNER_TEMP/nih-public"
export MEDAI_EVAL_PREDS="$MEDAI_CACHE/eval-preds"
export MEDAI_WEIGHTS_DIR="$MEDAI_CACHE/weights/registry"
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
m=xrv-densenet121-res224-pc
dataset=nih-cxr14-test
root="$MEDAI_CACHE/datasets/nih-cxr14/test"
mkdir -p "$root" "$MEDAI_CACHE/weights/xrv"
uv run --no-sync python - <<'PY'
import os
from pathlib import Path
from radiologyai.analysis.registry import Registry
r = Registry(weights_dir=Path(os.environ["MEDAI_WEIGHTS_DIR"]))
model = "xrv-densenet121-res224-pc"
r.pull(model)
for weight in r.manifest(model).weights:
    path = r.weights_dir / model / weight.filename
    (Path(os.environ["MEDAI_CACHE"]) / "weights/xrv" / path.name).hardlink_to(path)
PY
base=https://huggingface.co/datasets/timm/nih-chest-xray-14/resolve/c1bf579641b3256b4d49924436984b82bee5834d/data
: > "$root/SHA256SUMS"
while read -r sha file; do
  curl -fsSL --retry 3 "$base/$file" -o "$root/$file"
  printf '%s  %s\n' "$sha" "$root/$file" | sha256sum --check
  printf '%s  %s\n' "$sha" "$file" >> "$root/SHA256SUMS"
  shard="${file#test-}"
  shard="${shard%%-*}"
  uv run --no-sync python scripts/predict_xr_xrv.py --dataset "$dataset" --shard "$((10#$shard))" --models "$m"
done <<'HASHES'
3858703cdbd0a4bb781818046b144388c18cce39827a36cd46b6c6f7f906f89d test-00000-of-00010.parquet
c1463f281b5fefc4007dabebeec8e604b07ed13588ebffd0794c17c023ac80ea test-00001-of-00010.parquet
29f31573cb63242a8ef3e223558dd80695c425f9b7e2541c53b9023a644ae68a test-00002-of-00010.parquet
6df2ec6806bd2f39c5441a7386b61c4e274f5ef7f17fe20ad5a8222e390566a0 test-00003-of-00010.parquet
66757216f60357bf8ac5366d5817b73162db2e7eaf30dbf326b44a36cb239c7c test-00004-of-00010.parquet
3767f1f2ddbefb7f1dbaf32ffbf9778238fd5129748ed8a99e407602d0dc82ad test-00005-of-00010.parquet
71a2843b601712b10be1704faefff246f0df889acc1cc90261e33719b05accb3 test-00006-of-00010.parquet
0d8476ecc076c78d9956449fe925f0253585c000e42e5cb2d62cde8bd9622adf test-00007-of-00010.parquet
381ec894eefcb35537d86760b9af656ec266d0ddb31682e3c5719bf3ba10a6da test-00008-of-00010.parquet
f945ea1640aecd7e42e7211e413a15bc0d274e29360c1ec08478de39b3b5246a test-00009-of-00010.parquet
HASHES
uv run --no-sync python scripts/predict_xr_xrv.py --dataset "$dataset" --merge --models "$m"
uv run --no-sync python scripts/xrv_nih_evidence.py convert --datasets "$dataset" --models "$m"
uv run --no-sync python scripts/evidence_run.py --plan evidence/measured/plan.yaml --job "$m@$dataset#cardiomegaly" --cache-root "$MEDAI_CACHE" --out "$MEDAI_CACHE/aggregates"
code=0
uv run --no-sync python scripts/check_a_reproduction.py "$MEDAI_CACHE/aggregates" --dataset nih-cxr14 > "$MEDAI_CACHE/nih-cxr14.json" || code=$?
if (( code > 1 )); then exit "$code"; fi
uv run --no-sync python - <<'PY'
import json
import os
from pathlib import Path
rows = json.loads((Path(os.environ["MEDAI_CACHE"]) / "nih-cxr14.json").read_text())
if len(rows) != 1 or rows[0].get("status") not in {"confere", "divergencia"}:
    raise SystemExit("Comparação incompleta")
print(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
PY
