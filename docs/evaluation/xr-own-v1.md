# `xr-own-v1`: primeiro modelo próprio de RX de tórax

Uso exclusivo em pesquisa. As medições são retrospectivas, de algoritmo isolado, e não constituem
validação clínica. O modelo não está no produto nem no registro de modelos, portanto fica em nível D.

## Resultado

Avaliação externa intermediária no Open-i (Indiana University), com rótulos extraídos do laudo.
Fonte da tabela: `artifacts/eval/xr-own-v1/comparison.json`.

| Achado | `xr-own-v1` | `pc` | Diferença pareada | Margem de 0,05 |
|---|---|---|---|---|
| cardiomegalia | 0,830 [0,806; 0,856] | 0,874 [0,840; 0,905] | -0,044 [-0,072; -0,013] | **não respeitada** |
| derrame pleural | 0,869 [0,826; 0,912] | 0,798 [0,751; 0,843] | 0,071 [0,030; 0,112] | respeitada |
| pneumotórax | 0,716 [0,590; 0,846] | 0,509 [0,309; 0,766] | 0,208 [0,029; 0,383] | sem decisão (8 laudos positivos; mínimo 30) |

- **Derrame pleural:** superior ao peso público `pc` nesta coorte.
- **Cardiomegalia:** aprovada no protocolo (AUROC ≥ 0,80), porém inferior ao `pc` e fora da margem.
- **Pneumotórax:** os casos são poucos para qualquer conclusão.

O critério pré-especificado exige a margem nos três achados. O Open-i é intermediário e não decide o
desfecho primário, que é o VinDr-CXR ([REG-10 §3.1a](../regulatory/10-clinical-evaluation-plan.md)).
O resultado de cardiomegalia é, ainda assim, um sinal desfavorável.

## Limiares fixados no NIH e levados ao Open-i

Os limiares foram ajustados na calibração do NIH. O alvo do
[protocolo](../../src/radiologyai/catalog/protocol.yaml) é 90%, de sensibilidade na exclusão e de
especificidade na confirmação. Foram aplicados sem reajuste a todas as 4.014 frontais do Open-i.
Fonte da tabela: `artifacts/eval/xr-own-v1/comparison.json`.

| Achado | Exclusão: sensibilidade | Exclusão: especificidade | Confirmação: sensibilidade | Confirmação: especificidade |
|---|---|---|---|---|
| cardiomegalia | 62,5% [58,4; 66,8] | 83,0% [81,9; 84,2] | 57,7% [53,0; 62,6] | 88,7% [87,7; 89,7] |
| derrame pleural | 90,5% [85,6; 94,9] | 67,3% [65,9; 68,7] | 53,1% [45,3; 61,1] | 97,0% [96,5; 97,5] |
| pneumotórax | 88,5% [72,7; 100,0] | 36,0% [34,6; 37,4] | 34,6% [16,7; 54,2] | 85,4% [84,2; 86,4] |

O limiar de exclusão de cardiomegalia perdeu a sensibilidade pretendida. Um limiar ajustado em um
hospital não pode ser presumido válido em outro: isso reforça a calibração local prevista no G2.

## Como foi feito

- Especificação: [`configs/train/xr-own-v1.yaml`](../../configs/train/xr-own-v1.yaml), publicada antes
  do treino, com a margem.
- Treino: NIH ChestX-ray14, só `train_val`, adultos, 69.582 imagens de 22.623 pacientes; validação e
  calibração em pacientes distintos.
- Relatório do treino, com hashes: [`training.json`](../../artifacts/eval/xr-own-v1/training.json).
  Comparação: [`comparison.json`](../../artifacts/eval/xr-own-v1/comparison.json).
- Pesos: `xr-own-v1.safetensors`, 14.175.148 bytes, SHA-256
  `7d03931333b45fe716bdee28b915074e1dd8ee0a4d1273268f22c52a28b80554`. Não estão no git.

Histórico das épocas, em `artifacts/eval/xr-own-v1/training.json`:

| Época | AUROC macro na validação | Cardiomegalia na validação |
|---|---|---|
| 1 | 0,779 | 0,903 |
| 2 | 0,810 | 0,917 |
| 3 | 0,819 | 0,928 |

A validação escolheu a época 3. Ela é interna e não estima desempenho em outros serviços.

**Ocorrência:** a primeira previsão do teste do NIH parou porque o script procurava a coluna
`Patient Sex`; a tabela usa `Patient Gender`. Só o nome da coluna foi corrigido, depois da previsão do
Open-i. Pesos, limiares e critérios não mudaram.

## Todas as medições no protocolo

### Open-i (externo)

| Condição | AUROC [IC 95%] | positivos/n (teste) | Protocolo | Registro |
|---|---|---|---|---|
| `cxr.atelectasis` | 0,784 [0,744; 0,823] | 185/2026 | reprovado | `evidence/measured/openi/xr-own-v1/atelectasis.json` |
| `cxr.cardiomegaly` | 0,830 [0,806; 0,856] | 138/2027 | aprovado | `evidence/measured/openi/xr-own-v1/cardiomegaly.json` |
| `cxr.emphysema` | 0,650 [0,586; 0,709] | 52/2026 | reprovado | `evidence/measured/openi/xr-own-v1/emphysema.json` |
| `cxr.hernia` | 0,770 [0,669; 0,863] | 30/2026 | não elegível | `evidence/measured/openi/xr-own-v1/hernia.json` |
| `cxr.infiltration` | 0,607 [0,552; 0,659] | 60/2026 | reprovado | `evidence/measured/openi/xr-own-v1/infiltration.json` |
| `cxr.lung_mass` | 0,814 [0,627; 0,999] | 5/2025 | não elegível | `evidence/measured/openi/xr-own-v1/mass.json` |
| `cxr.lung_nodule` | 0,654 [0,541; 0,766] | 36/2028 | não elegível | `evidence/measured/openi/xr-own-v1/nodule.json` |
| `cxr.pleural_effusion` | 0,869 [0,826; 0,912] | 92/2027 | aprovado | `evidence/measured/openi/xr-own-v1/pleural_effusion.json` |
| `cxr.pleural_thickening` | 0,848 [0,701; 0,957] | 14/2026 | não elegível | `evidence/measured/openi/xr-own-v1/pleural_thickening.json` |
| `cxr.pneumonia` | 0,656 [0,562; 0,759] | 40/2028 | não elegível | `evidence/measured/openi/xr-own-v1/pneumonia.json` |
| `cxr.pneumothorax` | 0,716 [0,590; 0,846] | 12/2025 | não elegível | `evidence/measured/openi/xr-own-v1/pneumothorax.json` |
| `cxr.pulmonary_edema` | 0,872 [0,821; 0,916] | 45/2027 | não elegível | `evidence/measured/openi/xr-own-v1/pulmonary_edema.json` |
| `cxr.pulmonary_fibrosis` | 0,829 [0,741; 0,923] | 7/2026 | não elegível | `evidence/measured/openi/xr-own-v1/fibrosis.json` |

### Teste oficial do NIH (mesma instituição do treino)

| Condição | AUROC [IC 95%] | positivos/n (teste) | Protocolo | Registro |
|---|---|---|---|---|
| `cxr.atelectasis` | 0,754 [0,735; 0,772] | 1672/12113 | reprovado | `evidence/measured/nih-cxr14/xr-own-v1/atelectasis.json` |
| `cxr.cardiomegaly` | 0,895 [0,875; 0,912] | 602/12176 | aprovado | `evidence/measured/nih-cxr14/xr-own-v1/cardiomegaly.json` |
| `cxr.consolidation` | 0,742 [0,722; 0,760] | 891/12235 | reprovado | `evidence/measured/nih-cxr14/xr-own-v1/consolidation.json` |
| `cxr.emphysema` | 0,835 [0,808; 0,859] | 511/12059 | aprovado | `evidence/measured/nih-cxr14/xr-own-v1/emphysema.json` |
| `cxr.hernia` | 0,846 [0,769; 0,912] | 45/12043 | não elegível | `evidence/measured/nih-cxr14/xr-own-v1/hernia.json` |
| `cxr.infiltration` | 0,695 [0,680; 0,709] | 2813/12222 | reprovado | `evidence/measured/nih-cxr14/xr-own-v1/infiltration.json` |
| `cxr.lung_mass` | 0,790 [0,759; 0,822] | 864/12153 | reprovado | `evidence/measured/nih-cxr14/xr-own-v1/mass.json` |
| `cxr.lung_nodule` | 0,711 [0,674; 0,742] | 777/12318 | reprovado | `evidence/measured/nih-cxr14/xr-own-v1/nodule.json` |
| `cxr.pleural_effusion` | 0,831 [0,818; 0,844] | 2284/12204 | aprovado | `evidence/measured/nih-cxr14/xr-own-v1/pleural_effusion.json` |
| `cxr.pleural_thickening` | 0,742 [0,714; 0,769] | 479/11998 | reprovado | `evidence/measured/nih-cxr14/xr-own-v1/pleural_thickening.json` |
| `cxr.pneumonia` | 0,675 [0,639; 0,709] | 262/12457 | reprovado | `evidence/measured/nih-cxr14/xr-own-v1/pneumonia.json` |
| `cxr.pneumothorax` | 0,842 [0,822; 0,862] | 1197/12109 | aprovado | `evidence/measured/nih-cxr14/xr-own-v1/pneumothorax.json` |
| `cxr.pulmonary_edema` | 0,841 [0,815; 0,864] | 474/12255 | aprovado | `evidence/measured/nih-cxr14/xr-own-v1/pulmonary_edema.json` |
| `cxr.pulmonary_fibrosis` | 0,755 [0,699; 0,809] | 207/12017 | reprovado | `evidence/measured/nih-cxr14/xr-own-v1/fibrosis.json` |

## Paridade PyTorch–ONNX

Exigida no G2 (REG-10 §3.1a, item 5). Em 100 exames do Open-i sorteados com a semente do protocolo, a
maior diferença absoluta entre PyTorch e ONNX Runtime foi de 6,7e-06 no logit e 4,5e-07 na
probabilidade, para um limite de 1e-4 (`artifacts/eval/xr-own-v1/onnx-parity.json`). O registro
guarda o hash do arquivo ONNX, que não está no repositório. Esse teste compara só a rede, com a mesma
entrada.

O caminho completo do produto (leitura do DICOM, escopo, pré-processamento e backend ONNX) foi
rodado nas 284 radiografias do LIDC-IDRI aceitas pelo escopo. A maior diferença de probabilidade para
o caminho da avaliação em PyTorch foi de PRODDIFF (`artifacts/eval/xr-own-v1/onnx-backend.json`).
Não é avaliação de desempenho: essas imagens não têm rótulo aqui.

Essa conferência encontrou dois defeitos, corrigidos em seguida. A rota `/analyze` esticava o contraste
de cada imagem, o que mudaria a probabilidade em até 0,30 no pior caso e 0,0001 na mediana (REQ-209).
O backend ONNX aceitaria logits como se fossem probabilidade (REQ-208). As avaliações publicadas não
usam essa rota, e nenhum resultado muda.

    python scripts/export_onnx.py --work DIR --planes openi.npy
    python scripts/verify_onnx_backend.py --work DIR --dicom-root DIR --source LIDC-IDRI \
        --output artifacts/eval/xr-own-v1/onnx-backend.json

## Limites e próximos passos

- Rótulos de treino e de teste extraídos de laudo por software, com erro conhecido.
- O Open-i já havia sido medido neste projeto com modelos de terceiros. As escolhas de treino não
  usaram esses resultados.
- Pesos e limiares ficam congelados até o VinDr-CXR, que depende de credenciamento no PhysioNet.
- Uma versão nova exige outra especificação. Como o resultado no Open-i já é conhecido, ele passa a ser
  exploratório para qualquer versão desenhada a partir de agora.
