"""Testa o contrato de saída do workflow sem acessar datasets ou GitHub Actions."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/eval.yml"


@pytest.mark.parametrize("scenario", ["success", "empty", "failure", "missing_dataset"])
def test_eval_workflow_publishes_only_current_success(tmp_path, scenario):
    config = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    steps = config["jobs"]["evaluate"]["steps"]
    mount = next(step["run"] for step in steps if step.get("name") == "Conferir montagem")
    evaluate = next(step["run"] for step in steps if step.get("id") == "evaluate")
    upload = next(step for step in steps if "actions/upload-artifact" in step.get("uses", ""))
    assert upload["with"]["path"] == "${{ steps.evaluate.outputs.metrics }}"

    tools = tmp_path / "bin"
    tools.mkdir()
    uv = tools / "uv"
    uv.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$SCENARIO" == failure ]]; then exit 1; fi\n'
        'if [[ "$SCENARIO" == empty ]]; then exit 0; fi\n'
        'out="${@: -1}"\n'
        'mkdir -p "$out/run"\n'
        'printf "{}\\n" > "$out/run/metrics.json"\n'
        'printf "imagem" > "$out/run/never-upload"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    dataset_root = tmp_path / "datasets"
    if scenario != "missing_dataset":
        (dataset_root / "nih-cxr14").mkdir(parents=True)
    out = tmp_path / "outputs"
    env = {
        **os.environ,
        "PATH": f"{tools}:{os.environ['PATH']}",
        "SCENARIO": scenario,
        "DATA_ROOT": str(dataset_root),
        "DATASET": "nih-cxr14",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(out),
        "CARD": "xrv-densenet121-pc",
        "BOOTSTRAP": "2000",
        "SEED": "1",
        "LIMIT": "0",
    }
    result = subprocess.run(["bash", "-e", "-c", mount], env=env, check=False)
    if scenario == "missing_dataset":
        assert result.returncode != 0
        assert not out.exists()
        return
    assert result.returncode == 0
    result = subprocess.run(["bash", "-e", "-c", evaluate], env=env, check=False)
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    if scenario == "success":
        assert result.returncode == 0
        assert Path(outputs["metrics"]).read_text() == "{}\n"
        assert Path(outputs["metrics"]).is_relative_to(tmp_path)
    else:
        assert result.returncode != 0
        assert "metrics" not in outputs
