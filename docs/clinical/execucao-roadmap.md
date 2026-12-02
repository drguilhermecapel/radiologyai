# Execução do roadmap do RadiologyAI

Programa de pesquisa. A aprovação de cada portão requer os artefatos e critérios do
[roadmap](../../ROADMAP.md). O [ledger](../../evidence/measured/ledger.yaml) registra
cada medição pré-especificada e o [catálogo](../../src/radiologyai/catalog/levels.json)
calcula os níveis de evidência.

| Portão | Entrega de engenharia | Condição de retomada externa |
|---|---|---|
| G0 | Ledger conferido no CI e workflow de avaliação com saída isolada. Branches e tags foram expurgadas e a proteção da main restaurada em 1º de dezembro de 2026. | GitHub Support remover o objeto legado dos refs de pull requests. Após a confirmação, verificar em clone novo e registrar o estado da rotação com o responsável. O mantenedor configura o executor da avaliação e revisa o PR. |
| G1 | Coortes públicas priorizadas, estados reconciliados e publicação revisada pelo protocolo. | Os lotes restritos entram após autorização de cada fonte e corrida no ambiente permitido. Os arquivos da sonda TB precisam coincidir com o manifesto. O CDD-CESM exige transferência Aspera oficial. O NIH necessita a montagem oficial das imagens. |
| G2 | Manifesto, verificação do isolamento por centro e paciente e roteiro para o pacote de parceria. | Dois ou mais centros externos, responsável e anuências institucionais, protocolo pré-registrado e aprovação ética. |
| G3 | Tela e API MRMC, respostas imutáveis, cegamento por braço e exportação auditada. | Após G2, fixar desenho e washout no protocolo, aprovar o estudo e recrutar leitores. |
| G4 | Verificação do modo silencioso e roteiro de integração. | Após G3, aprovação do protocolo do piloto, integração em ambiente hospitalar e execução prospectiva. |
| G5 | Mapa de dossiê e lacunas por indicação. | Evidência clínica, financiamento, empresa, responsável técnico, AFE e boas práticas, conforme enquadramento aplicável. |
| G6 | Comparação local de janelas do piloto e fluxo para registrar ocorrências. | Gatilhos acordados, padrão de referência, integração de retorno AIRA, governança de incidentes e implantação autorizada. |

## G0 e G1 · Reproduzir

O workflow manual `Avaliação Reproduzível` usa um executor Linux dedicado
`radiologyai-public-eval`, em execução efêmera e sem dados restritos. Monte o NIH em
`<MEDAI_EVAL_DATA_ROOT>/nih-cxr14` e configure a variável de repositório com o caminho absoluto
da raiz. A avaliação recompõe o manifest a partir dos metadados e confere a imagem inicial
antes de carregar o modelo. `MEDAI_XRV_CACHE_DIR` aponta para o cache dos pesos do backend
de avaliação. O artefato público contém o `metrics.json` da execução concluída.

O ChestX-Det usa os arquivos oficiais conferidos pelos hashes do
[datasheet](../datasheets/chestx-det.md). Imagem atua como aproximação de paciente.
A avaliação descritiva é inelegível para promoção de nível ou distribuição de ponto de
operação, pois o protocolo exige agrupamento por paciente.

Para o Open-i, `scripts/prepare_openi_index.py` reconstrói o índice a partir dos arquivos
oficiais `NLMCXR_png.tgz` e `NLMCXR_reports.tgz`. Use o mesmo ambiente do lockfile e fixe
`MEDAI_CACHE`, `MEDAI_EVAL_PREDS` e `MEDAI_WEIGHTS_DIR` para predição e conversão.
Compare novo relatório, hashes e partição com os registros históricos. Registre qualquer
diferença de insumo ou de serialização ao lado da comparação. Para resultados do NIH e do NIH
adjudicado, use a montagem do dataset e seus manifests oficiais no mesmo ambiente.

Para atualizar um lote de medições, mude o estado de seus itens após verificar a existência
das predições e dos pesos. Com a mudança de estado já em commit, execute da árvore limpa
`scripts/evidence_run.py --plan evidence/measured/plan.yaml --job ID --update-ledger --cache-root CAMINHO`.
Repita `--job` para cada item do lote. Essa operação preserva os registros dos outros lotes.
O [guia de acesso](../access/README.md) define as condições dos dados credenciados.

## G2 · Preparar o primeiro protocolo multicêntrico

O primeiro desfecho primário proposto é cardiomegalia em RX frontal de adulto. Registre
outros achados como desfechos pré-especificados quando houver padrão de referência e amostra
apropriados. O desenho de cada onda deve fixar a indicação, centros, inclusão, prevalência
esperada, adjudicação, margens, tamanho amostral, versão do modelo, limiares e divisão
treino/calibração/teste. As definições de G2 entram em um novo protocolo, com assinatura
do responsável e cronologia da decisão. [Plano clínico](../regulatory/10-clinical-evaluation-plan.md)

O manifesto pseudonimizado fica no ambiente do controlador. Use CSV com
`center,patient_pseudo,exam_pseudo,split,condition,target`. As partições são `train`,
`calibration` e `test`. O desfecho é `0`, `1` ou `NA`. Atribua os pseudônimos em um
espaço comum por paciente entre os centros mediante governança aprovada. O custodiante do
teste roda `scripts/check_g2_cohort.py` com os mínimos de positivos e negativos
do protocolo. O código detecta sobreposição de centros e de pacientes, conta pacientes
avaliáveis por condição e emite apenas agregados e o hash. Restrições de custódia e acesso
ao manifesto valem até o congelamento de pesos e limiares.

## G3 e G4 · Executar e verificar

- MRMC funciona em instância de pesquisa separada do piloto silencioso. Crie usuários
  `mrmc_reader` exclusivos para o estudo. O pesquisador envia à API `POST /api/v1/mrmc/assignments`
  o leitor, condição, rótulo, modelo, braço (`unaided`, `aided` ou `sequential`), semente,
  escala e os pares série/análise aprovados. O leitor abre `#/mrmc`. Cada caso usa uma série
  e o resultado binário congelado, com visualização simples para a leitura de pesquisa.
  O pesquisador baixa `GET /api/v1/mrmc/assignments/{assignment_id}/export` e confere
  `X-Content-SHA256` na trilha. Faça o *washout* e o contrabalanceamento no calendário
  do protocolo, liberando cada sessão no período previsto. [Protocolo G3](protocolo-mrmc-G3.md)
- Para G4, use um ambiente separado com `MEDAI_SHADOW_MODE` habilitado. Antes de usar dados
  do estudo, exercite envio, análise, consulta e exportação com casos sintéticos, usando
  um papel assistencial e um papel pesquisador. Confirme a ausência de saídas assistenciais,
  de envio ao PACS e a correspondência do hash do CSV à trilha. Log de inclusão, abstenções,
  indisponibilidade e carga de integração entram no relato DECIDE-AI. [Protocolo G4](protocolo-piloto-silencioso-G4.md)

## G5 e G6 · Preparar a passagem de portão

Anexe ao dossiê de cada indicação o uso pretendido, risco e mitigação, requisito e
rastreabilidade, verificação, SOUP, model card, origem e licença de pesos e dados,
resultados clínicos, controle de mudanças, privacidade e plano de vigilância. A
coordenação regulatória confirma o enquadramento, as evidências disponíveis por indicação
e as lacunas antes da submissão. [Roadmap, seção 8](../../ROADMAP.md#8-trilha-regulatória-paralela-desde-já)

Para o ensaio de vigilância, selecione janelas disjuntas de um mesmo centro, compare
a exportação pseudonimizada do piloto com `scripts/shadow_monitor.py` e salve o JSON
agregado no ambiente do estudo. Use somente parâmetros do protocolo de vigilância.
O registro de ocorrência conecta período, condição, modelo, revisão, hash do relatório,
gravidade, responsável, investigação, ação e verificação de fechamento.
[Plano de vigilância](../regulatory/15-post-market-surveillance.md)
