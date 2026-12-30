"""Planejamento de G2: o arquivo citado nos documentos é o que o script calcula."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("scipy")
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    path = REPO / "scripts" / "g2_sample_size.py"
    spec = importlib.util.spec_from_file_location("g2_sample_size", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_file_is_current(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["x", "--check"])
    assert script.main() == 0


def test_wilson_matches_the_known_interval(script: ModuleType) -> None:
    # Exemplo de Newcombe, Stat Med 1998;17:857-872: 81/263.
    low, high = script.wilson(81, 263)
    assert (round(low, 4), round(high, 4)) == (0.2553, 0.3662)


def test_power_is_a_probability_and_grows_with_the_truth(script: ModuleType) -> None:
    weak, strong = (script.power_proportion(100, p, 0.80) for p in (0.80, 0.95))
    for kind in ("wilson", "bootstrap"):
        assert 0 <= weak[kind] < 0.06  # na barra, quase só erro tipo I (2,5% nominal)
        assert strong[kind] > 0.99
    assert script.power_auroc(100, 0.90, 0.80, 0.75) > script.power_auroc(100, 0.82, 0.80, 0.75)
