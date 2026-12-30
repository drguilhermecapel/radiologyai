#!/usr/bin/env python3
"""Precisão e poder dos tamanhos de amostra considerados para G2.

É planejamento: nada aqui foi medido em modelo ou paciente. Dá a chance de cumprir cada critério
do protocolo supondo um desempenho real. Sensibilidade e especificidade usam o binomial exato
para o número de acertos e dois intervalos de 95% (Wilson e bootstrap percentílico de um
binomial, calculado pelos quantis exatos). A AUROC usa a variância de Hanley e McNeil com
aproximação normal. Ignora agrupamento por centro e exames repetidos, que reduzem o poder.

    python scripts/g2_sample_size.py [--check]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from scipy.stats import binom, norm

from radiologyai.catalog import load_protocol

OUT = Path(__file__).resolve().parents[1] / "reports" / "planning" / "g2-sample-size.json"
SIZES = (30, 100, 150, 200, 300)
SENS_SPEC = (0.85, 0.90, 0.95)
AUROC = (0.82, 0.85, 0.90)
Z = float(norm.ppf(0.975))


def wilson(k: int, n: int) -> tuple[float, float]:
    p, z2 = k / n, Z * Z
    centre = p + z2 / (2 * n)
    half = Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (centre - half) / (1 + z2 / n), (centre + half) / (1 + z2 / n)


def bootstrap_low(k: int, n: int) -> float:
    """Limite inferior percentílico de n reamostras: o quantil 2,5% de Binomial(n, k/n)/n."""
    return float(binom.ppf(0.025, n, k / n)) / n


def power_proportion(n: int, true: float, bar: float) -> dict[str, float]:
    """Chance de o limite inferior de UMA proporção atingir ``bar``, por tipo de intervalo."""
    lows = {"wilson": lambda k: wilson(k, n)[0], "bootstrap": lambda k: bootstrap_low(k, n)}
    return {
        name: float(sum(binom.pmf(k, n, true) for k in range(n + 1) if low(k) >= bar))
        for name, low in lows.items()
    }


def auroc_se(a: float, n_pos: int, n_neg: int) -> float:
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    spread = a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)
    return math.sqrt(spread / (n_pos * n_neg))


def power_auroc(n: int, true: float, bar: float, low_bar: float) -> float:
    grid = (i / 10000 for i in range(round(bar * 10000), 10000))
    needed = next(a for a in grid if a - Z * auroc_se(a, n, n) >= low_bar)
    return float(norm.sf((needed - true) / auroc_se(true, n, n)))


def build() -> dict[str, object]:
    protocol = load_protocol()
    bar = protocol.sens_spec_ci_low_min
    rows = []
    for n in SIZES:
        single = {p: power_proportion(n, p, bar) for p in SENS_SPEC}
        rows.append(
            {
                "positives": n,
                "negatives": n,
                "wilson_ci95_of_observed_0.90": [round(x, 3) for x in wilson(round(0.9 * n), n)],
                "power_sens_and_spec": {
                    f"{p:.2f}": {k: round(v * v, 2) for k, v in single[p].items()}
                    for p in SENS_SPEC
                },
                "power_auroc": {
                    f"{a:.2f}": round(
                        power_auroc(n, a, protocol.auroc_min, protocol.auroc_ci_low_min), 2
                    )
                    for a in AUROC
                },
            }
        )
    return {
        "kind": "planning",
        "note": "cálculo de planejamento sob desempenho suposto; nenhuma medição",
        "criteria": {
            "sens_spec_ci_low_min": bar,
            "auroc_min": protocol.auroc_min,
            "auroc_ci_low_min": protocol.auroc_ci_low_min,
        },
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true", help="falha se o arquivo divergir")
    text = json.dumps(build(), ensure_ascii=False, indent=2) + "\n"
    if parser.parse_args().check:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT.name} divergente: rode python scripts/g2_sample_size.py", file=sys.stderr)
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
