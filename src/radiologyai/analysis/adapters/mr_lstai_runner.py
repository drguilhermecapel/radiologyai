"""Processo filho que roda o LST-AI num ambiente PRÓPRIO — NUNCA importado pelo processo principal.

Executado por :class:`~radiologyai.analysis.adapters.mr_lstai.LSTAIAdapter` como
``<python do ambiente lst-ai> -I <este arquivo> ...``. O ambiente do LST-AI
(``lst-ai`` 2.0.0 + torch CPU + ``picsl-greedy``) fica fora do ``uv.lock`` do
projeto; por isso este módulo usa só a biblioteca padrão no nível do módulo e
só importa ``lst_ai`` dentro do filho, depois das verificações.

Antes de importar o LST-AI:

* a versão instalada de ``lst-ai`` deve ser exatamente a esperada;
* o pacote ``brainles_hd_bet`` (HD-BET; metadados AGPL-3.0) NÃO pode estar
  instalado: só o modo ``--stripped`` é suportado, e ter o pacote à mão
  permitiria um caminho de remoção de crânio que baixa pesos sem hash fixado;
* o diretório de dados (``LST_AI_DATA_DIR``) deve conter exatamente os arquivos
  do pacote verificado (atlas + 3 checkpoints ``.pt``), com o sha256 esperado;
  sem eles o LST-AI tentaria baixá-los.

O LST-AI roda sempre com ``--segment_only --stripped`` (sem HD-BET, sem
FastSurfer). Saída: a máscara binária ``space-flair_seg-lst.nii.gz`` na grade do
FLAIR de entrada + JSON lateral com versões, argumentos e tempo.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import runpy
import sys
import time
from pathlib import Path

OUTPUT_NAME = "space-flair_seg-lst.nii.gz"
STATS_NAME = "lesion_stats.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_version(expected: str) -> str:
    """Versão instalada de ``lst-ai``; diverge => encerra."""
    try:
        installed = importlib.metadata.version("lst-ai")
    except importlib.metadata.PackageNotFoundError:
        raise SystemExit("lst-ai não instalado neste interpretador") from None
    if installed != expected:
        raise SystemExit(f"lst-ai {installed} instalado; manifesto fixa {expected}")
    return installed


def check_no_hdbet() -> None:
    """Recusa rodar se o HD-BET (``brainles_hd_bet``) estiver importável."""
    if importlib.util.find_spec("brainles_hd_bet") is not None:
        raise SystemExit(
            "brainles_hd_bet instalado no ambiente do LST-AI: só o modo --stripped é "
            "suportado; remova o pacote (metadados AGPL-3.0, pesos baixados sem hash)"
        )


def check_data_dir(data_dir: Path, expected: dict[str, str]) -> None:
    """Confere arquivo a arquivo o pacote de dados do LST-AI (download é proibido)."""
    if not expected:
        raise SystemExit("lista de arquivos esperados do pacote de dados vazia")
    problems = []
    for rel, digest in sorted(expected.items()):
        path = data_dir / rel
        if not path.is_file():
            problems.append(f"{rel}: ausente")
        elif sha256_file(path) != digest:
            problems.append(f"{rel}: sha256 divergente")
    if problems:
        raise SystemExit(
            f"pacote de dados em {data_dir} reprovado: {problems}; download é proibido"
        )


def lst_argv(args: argparse.Namespace, lst_script: Path) -> list[str]:
    """Argumentos do script ``lst`` oficial: sempre ``--segment_only --stripped``."""
    return [
        str(lst_script),
        "--t1",
        str(args.t1),
        "--flair",
        str(args.flair),
        "--output",
        str(args.output_dir),
        "--temp",
        str(args.temp),
        "--segment_only",
        "--stripped",
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--threshold",
        repr(args.threshold),
        "--lesion_threshold",
        str(args.lesion_threshold),
        "--clipping",
        repr(args.clipping[0]),
        repr(args.clipping[1]),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t1", required=True, type=Path)
    parser.add_argument("--flair", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--temp", required=True, type=Path)
    parser.add_argument("--sidecar", required=True, type=Path)
    parser.add_argument("--expected-files", required=True, type=Path, help="JSON rel -> sha256")
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--lesion-threshold", type=int, default=0)
    parser.add_argument("--clipping", type=float, nargs=2, default=(0.5, 99.5))
    parser.add_argument(
        "--check-only", action="store_true", help="só as verificações prévias; não segmenta"
    )
    args = parser.parse_args(argv)

    raw_dir = os.environ.get("LST_AI_DATA_DIR", "").strip()
    if not raw_dir or not Path(raw_dir).is_dir():
        raise SystemExit("LST_AI_DATA_DIR ausente; download é proibido")
    data_dir = Path(raw_dir)
    expected = json.loads(args.expected_files.read_text(encoding="utf-8"))
    version = check_version(args.expect_version)
    check_no_hdbet()
    check_data_dir(data_dir, expected)
    lst_script = Path(sys.executable).parent / "lst"
    if not lst_script.is_file():
        raise SystemExit(f"script oficial 'lst' ausente em {lst_script.parent}")
    if args.check_only:
        args.sidecar.write_text(
            json.dumps({"lst_ai_version": version, "check_only": True}), encoding="utf-8"
        )
        return 0

    import numpy as np
    import torch

    torch.set_num_threads(max(1, args.threads))
    started = time.monotonic()
    saved_argv = sys.argv
    sys.argv = lst_argv(args, lst_script)
    try:
        runpy.run_path(str(lst_script), run_name="__main__")
    finally:
        sys.argv = saved_argv
    seconds = time.monotonic() - started
    out = args.output_dir / OUTPUT_NAME
    if not out.is_file():
        raise SystemExit(f"LST-AI não produziu {OUTPUT_NAME}")
    sidecar = {
        "lst_ai_version": version,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "picsl_greedy_version": importlib.metadata.version("picsl-greedy"),
        "nibabel_version": importlib.metadata.version("nibabel"),
        "mode": "segment_only+stripped",
        "device": args.device,
        "threads": args.threads,
        "threshold": args.threshold,
        "lesion_threshold_mm3": args.lesion_threshold,
        "clipping": list(args.clipping),
        "data_files": dict(sorted(expected.items())),
        "seconds": round(seconds, 2),
        "output": OUTPUT_NAME,
        "stats": STATS_NAME if (args.output_dir / STATS_NAME).is_file() else None,
    }
    args.sidecar.write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
