# Execução reproduzível G0 e G1

## Workflow com o dataset montado

O workflow manual **Avaliação Reproduzível** usa um executor autorizado com o rótulo
`radiologyai-eval`. Informe `nih-cxr14` ou `chexpert-valid` e a raiz de dados no executor.
Para conferir um manifest CSV existente, preencha o campo opcional `manifest`. O programa
confere a composição com o split oficial, verifica a disponibilidade das imagens a usar e
confronta os hashes individuais declarados antes de carregar o modelo. O executor pode
montar os pesos e apontar `MEDAI_XRV_CACHE_DIR` para o cache TorchXRayVision.

A execução usa Python 3.11 e o lockfile com os extras `eval`, `imaging`, `ml` e `cpu`.
O workflow publica apenas o `metrics.json` de uma avaliação bem-sucedida do split completo
(`limit=0`). Um limite positivo serve para verificar a execução sem publicar artefato. O nome
do artefato inclui a execução e a tentativa. Os arquivos temporários são removidos ao final.

## Repetição dos registros A

Em checkout limpo com os mesmos pesos do manifesto, monte um cache com `eval-preds`,
`weights/xrv`, `weights/registry` e os datasets a seguir.

- NIH, split oficial de teste da revisão
  `c1bf579641b3256b4d49924436984b82bee5834d` do espelho registrado. Salve os dez Parquets
  em `datasets/nih-cxr14/test/`, valide com os identificadores SHA-256 Git LFS da revisão
  e grave `SHA256SUMS`. Os pixels da revisão são JPEG.
  [Datasheet NIH adjudicado](../datasheets/nih-cxr14-google.md)
- Open-i, arquivos oficiais `NLMCXR_png.tgz` e `NLMCXR_reports.tgz` em `datasets/openi/`
  no cache. O índice é reconstruído com incidências PA/AP dos metadados DICOM e termos MeSH
  automáticos. O agrupamento é por laudo. [Datasheet Open-i](../datasheets/openi.md)
- ChestX-Det, metadados em `datasets/chestx-det/meta/` e imagens em
  `datasets/chestx-det/images/{train,test}/`. Verifique os quatro hashes pré-especificados
  antes da seleção. Preserve o agrupamento por imagem e a sobreposição com NIH, incluindo
  o efeito no cálculo de nível. [Datasheet ChestX-Det](../datasheets/chestx-det.md)

Use `scripts/prepare_public_xr_reproduction.py` para reconstruir o índice Open-i e a junção
do NIH adjudicado a partir das fontes verificadas. A tabela de junção reconstruída usa os
IDs sem sufixo dos Parquets. A comparação abaixo leva em conta o hash canônico do dataset
por rótulo, que é o hash usado em cada resultado.

```sh
export MEDAI_CACHE=/caminho/do/cache
export MEDAI_EVAL_PREDS="$MEDAI_CACHE/eval-preds"
export MEDAI_WEIGHTS_DIR="$MEDAI_CACHE/weights/registry"
uv sync --locked --python 3.11 --extra ml --extra cpu --extra eval --extra imaging

uv run --no-sync python scripts/prepare_public_xr_reproduction.py nih-cxr14 --cache-root "$MEDAI_CACHE"
uv run --no-sync python scripts/prepare_public_xr_reproduction.py openi --cache-root "$MEDAI_CACHE"
```

Para cada par abaixo, execute `scripts/predict_xr_xrv.py` com `--dataset`, `--models` e
`--shard 0` a `--shard 9`, depois `--merge` com a mesma lista de modelos. Use
`scripts/xrv_nih_evidence.py convert --datasets ... --models ...` para converter as predições.

| Dataset | IDs a passar a `--models` |
|---|---|
| `nih-cxr14-test` | `xrv-densenet121-res224-pc` |
| `openi-frontal` | `xrv-densenet121-res224-pc,xrv-densenet121-res224-nih` |
| `nih-google-adjudicated` | `xrv-densenet121-res224-chex,xrv-densenet121-res224-mimic_ch,xrv-densenet121-res224-mimic_nb` |

Repita somente os jobs A do plano, com `--job` por identificador, `--cache-root "$MEDAI_CACHE"`
e `--out` apontando para uma pasta vazia fora do repositório. O comparador fixa os seis registros A da base histórica `11bf1aa` e confere identificador,
hashes, métricas, IC, contagens e veredito em cada repetição.

```sh
uv run --no-sync python scripts/check_a_reproduction.py /caminho/dos/novos/agregados \
  --dataset nih-cxr14 --dataset nih-cxr14-google --dataset openi
```

Os registros históricos continuam no ledger. Qualquer diferença de procedência ou métrica
fica no relato da repetição. A decisão de opacidade segue suspensa até a medição de desempate.

## Repetição de opacidade pulmonar no NIH adjudicado

As coortes reconstruídas de NIH, NIH adjudicado e Open-i conferiram com os hashes canônicos
dos seis registros A históricos. A junção CSV do NIH adjudicado foi reconstruída a partir da
fonte verificada. Seu hash de arquivo diverge do CSV antigo, enquanto o hash canônico das
linhas usadas na avaliação coincide.

A repetição no NIH adjudicado usou 1.962 imagens e três modelos congelados. Os hashes dos
pesos e da coorte, as contagens, o veredito e os valores e intervalos de AUROC e AUPRC
coincidiram para os três modelos. O hash das predições brutas divergiu, assim como o erro
esperado de calibração (ECE) e seu intervalo. A maior diferença absoluta nesses valores
foi inferior a 10⁻⁹. O relatório inclui as duas proveniências, os hashes e as métricas
comparadas. A decisão de opacidade pulmonar segue suspensa até o desempate pré-especificado.
[Relatório agregado](../../reports/reproduction/nih-cxr14-google.json)

## Repetição de cardiomegalia no Open-i

Os modelos `nih` e `pc` processaram as 4.014 imagens frontais selecionadas. No teste
reservado de 2.027 imagens, 138 tinham referência positiva. Para ambos os modelos
coincidiram os hashes de pesos, coorte e predições, as contagens, os vereditos,
AUROC, AUPRC, as medidas nos pontos de operação e seus intervalos. A maior diferença
absoluta no ECE ou em seus limites foi de 5,21 × 10⁻¹⁸ para o modelo PC (`evidence/measured/openi/xrv-densenet121-res224-pc/cardiomegaly.json`).
O agrupamento por laudo e os registros originais foram preservados. [Comparação por modelo](../../reports/reproduction/openi.json)

## Teste do workflow com imagens NIH

Em 2 de dezembro de 2026, o script do workflow executou em CPU com o CSV de
metadados NIH v2020, o split oficial de 25.596 imagens e o manifest versionado.
Para o teste de execução, as primeiras 80 imagens (três pacientes) foram
reconstruídas em PNG a partir dos pixels JPEG do espelho verificado. Os pesos
PadChest conferiram com o manifesto. Com 50 reamostragens e semente 20260101,
o script produziu um único arquivo de métricas agregadas, com seis rótulos
avaliáveis. O hash v2 do manifest parcial foi
`5c50286679f6fd55290d5e4200a76a1447b84fe6d0aab0d233b118690aff47fa`.
Esta execução local verifica o caminho de software. A execução no runner
institucional e a transferência do artefato pelo GitHub Actions continuam pendentes.

## Repetição de cardiomegalia no NIH

O modelo PadChest processou as 25.596 radiografias do split oficial em dois executores
independentes. O teste reservado do protocolo reuniu 12.176 imagens, das quais 602 tinham
referência positiva. Em ambos os executores coincidiram os hashes da coorte e dos pesos,
as contagens, o veredito, a AUROC, a AUPRC e as medidas nos pontos de operação, com todos
os respectivos intervalos. O histórico usa rótulos derivados de laudo e agrupamento por paciente.

Na máquina de trabalho, o hash das predições brutas coincidiu com o histórico. A diferença
máxima entre os valores e limites de calibração foi inferior a 7 × 10⁻¹⁸. No GitHub Actions,
o hash das predições brutas divergiu. A maior diferença absoluta de calibração ficou abaixo
de 1,55 × 10⁻⁹. Ambos os relatos preservam os valores e a proveniência de cada execução.
[Comparação local](../../reports/reproduction/nih-cxr14.json) · [Comparação no GitHub Actions](../../reports/reproduction/nih-cxr14-actions.json) · [Execução](https://github.com/drguilhermecapel/radiologyai/actions/runs/46956237245)

Com esta repetição, os seis registros A da base histórica de G1 foram recalculados.
Os seis conservaram os vereditos e as métricas de discriminação. Os valores de calibração
tiveram pequenas divergências, detalhadas por modelo nos relatórios. A suspensão da decisão
para opacidade pulmonar depende da medição externa de desempate.
