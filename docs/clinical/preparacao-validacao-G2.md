# Preparação da validação multicêntrica brasileira

**Proposta para discussão com os centros e para o protocolo G2.** A primeira onda é retrospectiva
e avalia cardiomegalia em RX frontal de adultos. O catálogo sustenta a escolha com medições
externas no NIH e no Open-i. Ambas usam rótulos derivados de laudo, com unidades de agrupamento
diferentes. O estudo brasileiro usará leitura independente da imagem, com adjudicação. A
inferência, o teste reservado e a análise de desempenho ocorrerão no ambiente autorizado de
cada centro. O uso permanece exclusivamente de pesquisa. [Modelo de protocolo para o CEP](protocolo-validacao-G2.md)
· [Pacote G2][pacote]
· [Plano de avaliação clínica](../regulatory/10-clinical-evaluation-plan.md)

## Proposta para a parceria

Cada centro indica investigador local e responsáveis por radiologia, custódia dos dados e
segurança. A primeira reunião deve confirmar o volume retrospectivo disponível por ano,
incidência e fabricante, acesso a imagens originais, condições para adjudicação e capacidade de
executar inferência dentro do hospital. O centro mantém a chave de pseudonimização, a
correspondência com os exames e o acesso aos dados brutos. A coordenação reúne apenas agregados
permitidos pelo termo entre os centros. Antes de iniciar, formalizar anuência de pelo menos dois
centros, responsáveis, governança, material para o CEP e autorização de cada custodiante.

**Minuta de convite**

> Estamos preparando um estudo retrospectivo multicêntrico sobre a identificação de silhueta
> cardíaca aumentada em radiografias frontais de adultos. A proposta é comparar um modelo
> congelado com leituras independentes de radiologistas, com adjudicação das discordâncias,
> em exames brasileiros reservados até o teste. Buscamos um serviço que possa indicar um
> investigador local, verificar a disponibilidade do acervo e definir com a coordenação a
> governança e o plano de leitura. Propomos uma reunião inicial de 20 minutos para discutir
> viabilidade, escopo, recursos e o fluxo de aprovação institucional. A realização depende da
> anuência do centro e da aprovação ética.

## Campos para fechar com os centros e pré-registrar

| Elemento | Proposta para a primeira onda | Decisão a registrar antes do teste |
|---|---|---|
| População | Adultos com RX de tórax PA ou AP, amostragem retrospectiva por paciente e centro | Período, critérios de elegibilidade, método de seleção, definição de exame-índice e regra para duplicatas |
| Primário | Cardiomegalia como achado radiográfico | Definição e critérios separados por incidência. Métrica primária: AUROC ([protocolo](protocolo-validacao-G2.md) §1) |
| Referência | Dois radiologistas leem independentemente, cegos à IA e à leitura do par. Terceiro adjudica divergências pela definição pré-registrada | Qualificação, regras de adjudicação, disponibilidade de informação adicional e tratamento de referência indeterminada |
| Secundário de RX | Derrame pleural, condicionado à existência de referência e amostra adequadas. Outros desfechos entram somente quando qualificados | Definição por condição, mínimos e análise de multiplicidade. Manter a suspensão da decisão de opacidade pulmonar até o desempate de G1 |
| Validação externa | Reserva independente e inacessível ao desenvolvimento, com participação de ao menos dois centros brasileiros | Separação por paciente e coorte, controle de acesso, limites por centro, incidência e equipamento |
| Amostra | Mínimo de 100 pacientes positivos e 100 negativos por condição no teste ([`G2-2026-12-v1`](protocolo-g2.yaml)). 150 e 150 para confirmar sensibilidade e especificidade em limiar fixo (ver [precisão e poder](#precisão-e-poder-do-mínimo)) | O alvo por condição e centro, com folga para perdas, abstenções e referência indeterminada. Método de IC |
| Congelamento | Modelo próprio, código, pesos, limiares, versão de pré-processamento e plano analítico fechados antes de abrir o conjunto reservado | SHA do código e hashes dos pesos, entradas, limiares e conjunto reservado, assinados pelo custodiante |
| Relato | STARD-AI e CLAIM por condição e centro. Reportar fluxograma, métricas e IC, falhas, abstenções, subgrupos e desvios | Tabela de agregados autorizados e supressão de células conforme decisão do controlador |
| Ondas seguintes | TC, RM, mamografia, ultrassom e ecocardiografia. Para eco, confirmar referência de volumes e fração de ejeção | Revisão de saídas e licenças, indicação estreita, coorte distinta, protocolo e orçamento próprios por onda |

### Precisão e poder do mínimo

Cálculo de planejamento, sem nenhuma medição: supõe um desempenho real e dá a chance de cumprir os
critérios do [plano de avaliação](../regulatory/10-clinical-evaluation-plan.md) §2. Os números estão em
[`g2-sample-size.json`](../../reports/planning/g2-sample-size.json), gerado por
`scripts/g2_sample_size.py`.

- **AUROC (primário escolhido em 2026-12-30):** 100 e 100 bastam. Um modelo com folga de cinco pontos sobre a barra passa em mais
  de 9 a cada 10 estudos.
- **Ponto de operação, se fosse o primário** (as duas medidas com limite inferior do IC na barra): com 100 e
  100, um modelo que acerta 9 em cada 10 casos nos dois grupos ainda reprova em 1 de cada 4 a 1 de cada
  3 estudos. Com 150 e 150, em cerca de 1 de cada 10. Daí a recomendação de 150 e 150 nesse caso.
- **Modelo perto da barra:** nenhum tamanho até 300 e 300 dá boa chance de aprovação a um modelo com cinco
  pontos de folga nas duas medidas. Aumentar a amostra não corrige isso.

O cálculo trata os dois grupos como independentes e ignora agrupamento por centro e exames repetidos,
que reduzem o poder. O definitivo é do estatístico do protocolo.

O teste reservado só é aberto após a assinatura de congelamento. Se um desfecho secundário não
alcançar a amostra pré-especificada, seu resultado é relatado com a limitação de elegibilidade.
Cada hospital mantém localmente o registro de inclusão, leituras, discordâncias, custódia e
inventário de versões. [Cobertura G1](../evaluation/cobertura-g1.md)

## Verificação do manifesto pelo custodiante

No ambiente autorizado, use `scripts/check_g2_cohort.py` com um CSV que contenha
`center,patient_pseudo,exam_pseudo,split,condition,target`. Use pseudônimos que permitam
conferência entre os centros nos termos aprovados. O desfecho é `0`, `1` ou `NA` e a partição
é `train`, `calibration` ou `test`. Os mínimos vêm de
[`protocolo-g2.yaml`](protocolo-g2.yaml); `--min-positive` e `--min-negative` permitem exigir mais, ou
ensaiar com menos. Coorte conferida com mínimos menores não pode ser congelada sob `G2-2026-12-v1`. O comando verifica sobreposição de pacientes e
centros. Cada paciente do teste deve ser atribuído a um único centro. Para cada condição,
o comando exige referências válidas em pelo menos dois centros de teste e aplica os mínimos
globais de pacientes positivos e negativos. O relatório contém essas contagens agregadas e o
hash do manifesto. O manifesto e as referências permanecem sob custódia até o congelamento.

Após a confirmação de elegibilidade pelo `check_g2_cohort.py`, execute `scripts/freeze_g2_manifest.py freeze` (informando `--protocol-id`, `--code-sha`, `--model-id`, `--preprocessing-version`, `--custodian`, `--weights`, `--thresholds`, `--analysis-plan` e `--cohort-commitment`) para gerar o manifesto imutável `radiologyai.g2-freeze/v1`, e valide-o com `scripts/freeze_g2_manifest.py verify` antes de abrir o conjunto de teste reservado. A análise é feita por `scripts/analyze_g2.py`: `center` em cada hospital e `combine` na coordenação ([protocolo](protocolo-validacao-G2.md) §5 e §7).

## Orçamento para cotação

A unidade de planejamento é um exame, com uma leitura por radiologista e uma adjudicação
quando necessária. As taxas de cada centro e os valores do edital entram como cotações.
As quantidades abaixo são fórmulas de planejamento. O tamanho amostral parte do mínimo do
protocolo e do desfecho primário.

| Rubrica | Quantidade | Subtotal a cotar |
|---|---|---|
| Curadoria, desidentificação e conferência de elegibilidade | N exames candidatos × minutos médios de curadoria / 60 | Horas × tarifa local, por centro |
| Leitura independente | 2 × N exames elegíveis × minutos médios de leitura / 60 | Horas × tarifa de radiologia, por centro |
| Adjudicação | N elegíveis × proporção estimada de discordâncias × minutos de adjudicação / 60 | Horas × tarifa do adjudicador, por centro |
| Estatística e protocolo | Horas de cálculo amostral, plano analítico, desenho de subgrupos e redação STARD-AI/CLAIM | Horas × tarifa da equipe |
| Engenharia e validação | Horas para preparação dos dados, treino, integração, congelamento e execução reservada | Horas × tarifa da equipe |
| Computação e armazenamento | GPU-horas de treino, horas de teste e GB-mês de dados durante a retenção aprovada | Consumo × tarifa autorizada pelo centro |
| Coordenação, ética e governança | Horas por centro para anuência, CEP, proteção de dados e gestão da pesquisa | Horas × tarifa administrativa |
| Total do projeto | Soma dos subtotais dos centros e da coordenação | Aplicar encargos e contrapartidas conforme o edital |

Para comparar propostas, os centros cotam separadamente o levantamento de viabilidade e o
estudo confirmatório. A coordenação consolida valores em reais, premissas de discordância e
custos de uso de infraestrutura institucional. Campos pendentes no pacote incluem CNPJ ou
vínculo elegível, edital, vigência, taxas e contrapartida.

[pacote]: https://docs.google.com/document/d/1U5Qd0ZRSKpWbTIBdbmkPJZWVNNb6DoAws08sHPU0jGo/edit
