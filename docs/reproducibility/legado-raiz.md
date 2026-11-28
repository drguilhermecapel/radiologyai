# Scripts de treino legados retirados da raiz (2026-11-28)

Arquivos removidos da árvore versionada; continuam no histórico do git e podem ser lidos com
`git show 818c350:<arquivo>`:

| Arquivo | O que era |
|---|---|
| `advanced_training_config.py`, `medai_training_complete.py`, `organize_nih_dataset.py`, `search_images.py`, `train_100.py`, `train_gpt.py`, `train_nih_xray_optimized.py` | Scripts de treino em TensorFlow de 2025-06 (caminhos Windows `D:\NIH_CHEST_XRAY`), sem relação com o pacote `radiologyai` atual (PyTorch) e fora de ruff, mypy e testes |
| `training_results_simple.json` | Saída de um desses treinos (`mean_auc` 0,722). **Não é evidência**: sem split por paciente registrado, sem IC, sem commit, sem hash de dados; não entra em `evidence/` nem no catálogo |
| `.aider.chat.history.md`, `.aider.input.history` | Histórico de uma ferramenta de edição assistida; já constava do `.gitignore` (`.aider*`), mas tinha sido versionado antes |

O código atual não treina redes do zero: usa pesos publicados (manifestos em `src/radiologyai/analysis/manifests/`) e ajusta só sondas lineares (`scripts/probe_fit_*.py`, `src/radiologyai/analysis/probes/`).
