---
doc_id: CLIN-G2
title: Protocolo de validação externa retrospectiva brasileira — portão G2
status: MODELO DE PROTOCOLO — não submetido a CEP; não iniciado
date: 2026-12-30
author: Dr. Guilherme Capel Pasqua (CRM-SP 175873)
depends_on: [REG-01, REG-10, REG-11]
---

# Protocolo de validação externa — portão G2 (modelo)

> **Modelo de protocolo — não submetido a CEP; não iniciado.** Nenhum centro aderiu e nenhum exame
> foi selecionado. Os campos entre `⟨…⟩` são **parâmetros a fixar** com os centros antes da submissão.
>
> **Software de pesquisa. Não é dispositivo médico.** O estudo mede o algoritmo isolado e não
> autoriza uso assistencial ([`01-intended-use.md`](../regulatory/01-intended-use.md)).

A preparação da parceria e a planilha de custos estão em
[`preparacao-validacao-G2.md`](preparacao-validacao-G2.md). Este documento é o texto a adaptar para o CEP.

## 0. O que já está decidido e o que falta

| Decisão | Estado | Quem fecha |
|---|---|---|
| Condição: cardiomegalia como achado radiográfico, em RX frontal de adulto | decidida | — |
| Desfecho primário: AUROC | decidida em 2026-12-30 ([`G2-2026-12-v1`](protocolo-g2.yaml)) | — |
| Mínimo de 100 positivos e 100 negativos no teste | decidida em 2026-12-30 (idem) | — |
| Dois centros de teste, fora do treino e da calibração | decidida (`scripts/check_g2_cohort.py` recusa o contrário) | — |
| Modelo e pesos a congelar (§5) | aberta | coordenação |
| Definição de cardiomegalia em PA e em AP (§4) | proposta | radiologistas dos centros |
| Período, amostragem e volume por centro (§3) | proposta | cada centro |
| Tamanho amostral final e variância entre centros (§6) | aberta | estatístico |
| Instituição proponente, pesquisador responsável, CEP | aberta | centros |
| Financiamento da leitura | aberta | coordenação e centros |

## 1. Pergunta e desfechos

**Pergunta:** o modelo congelado distingue exames com e sem cardiomegalia radiográfica, definida por
radiologistas, em adultos de centros brasileiros que não participaram do desenvolvimento?

| Tipo | Desfecho |
|---|---|
| Primário | AUROC calculada **dentro de cada centro** e combinada (§7). **Critério:** estimativa ≥ 0,80 **e** limite inferior do IC95 ≥ 0,75, os mesmos do protocolo [`2026-11-v1`](../../src/radiologyai/catalog/protocol.yaml) |
| Secundários | sensibilidade e especificidade no limiar congelado; calibração; resultado por centro e por incidência; abstenções e falhas técnicas |
| Exploratórios | sexo, faixa etária, equipamento; concordância com o ecocardiograma, se houver (§4) |
| Fora do escopo | uso autônomo, triagem, exclusão de doença, pediatria, incidência lateral, efeito no médico (G3) |

**Por que AUROC.** Avalia a ordenação dos exames sem depender do limiar, que foi ajustado fora do
Brasil e pode não se transferir. Com o mínimo de casos, tem poder adequado para um modelo com folga
moderada, ao contrário do par sensibilidade e especificidade
([cálculo](preparacao-validacao-G2.md#precisão-e-poder-do-mínimo)).

**O que isso não permite dizer.** Aprovar no primário **não** confirma o limiar de decisão. Os
secundários são relatados com IC e sem veredito de aprovação. Antes de G3 ou G4 usarem uma saída
binária, o limiar precisa ser confirmado em amostra dimensionada para isso (150 e 150 ou mais).

## 2. Desenho

Estudo retrospectivo de acurácia diagnóstica, multicêntrico, com teste reservado e modelo congelado
antes da abertura. Relato por STARD-AI e CLAIM 2024.

Com **dois** centros, ambos são teste: treino e calibração usam só dados públicos. Ajustar o modelo ou
o limiar com exames brasileiros exige um **terceiro** centro, que não entra no teste.

## 3. População e amostragem

| Item | Especificação (modelo) |
|---|---|
| Inclusão | `⟨≥ 18 anos⟩`; RX de tórax frontal PA ou AP, `CR`/`DX`, DICOM original; realizado em `⟨período⟩` |
| Exclusão | incidência só lateral ou não declarada; imagem ilegível pelos dois leitores; exame usado em desenvolvimento |
| Exame-índice | um por paciente: `⟨o primeiro elegível do período⟩` |
| Paciente em mais de um centro | fica em um só, por regra fixada antes |
| Limites da silhueta apagados (derrame, consolidação) | **permanecem**; os leitores podem marcar "indeterminado" |
| Rejeição ou abstenção do software | permanece no fluxograma; o motivo é desfecho |

Duas formas de amostrar. A escolha é feita uma vez, antes da seleção:

| | A. Consecutiva | B. Estratificada pelo laudo original |
|---|---|---|
| Como | todos os elegíveis do período | sorteio separado entre laudos que citam e que não citam aumento cardíaco |
| Leituras | cerca de 100 ÷ prevalência para chegar a 100 positivos | bem menos quando a prevalência é baixa |
| Análise | direta | ponderada pelo inverso da probabilidade de sorteio |
| Risco | custo de leitura | erro se as probabilidades de sorteio não forem registradas |

**Proposta:** B quando a prevalência estimada for menor que `⟨valor a fixar⟩`; senão, A. O laudo serve
só para sortear, nunca como referência. **Nenhum exame é escolhido pela saída da IA.** Sortear só casos
óbvios (grandes corações contra exames normais) infla a AUROC, por isso os dois estratos incluem
todo o espectro.

## 4. Padrão de referência

| Item | Especificação (modelo) |
|---|---|
| Leitores | dois radiologistas por exame, `⟨≥ X anos⟩` de experiência, sem papel no desenvolvimento |
| Cegamento | à IA, ao laudo original e à leitura do par |
| Resposta | presente, ausente ou indeterminado, com confiança; medida do índice cardiotorácico registrada à parte |
| Discordância | terceiro radiologista decide, sem saber qual leitor disse o quê |
| Indeterminado após adjudicação | fora da AUROC primária; contado, descrito e incluído em análise de sensibilidade (todos positivos, depois todos negativos) |
| Concordância | kappa entre os dois leitores, antes da adjudicação, por incidência |

**Definição por incidência.** A projeção AP aumenta a silhueta. Num estudo com ecocardiograma como
referência, o corte habitual em AP chamou de aumentados muitos corações normais, e os autores
recomendaram um índice maior, de 0,60 (Sahin et al., 2019). Proposta para os radiologistas discutirem: em PA, índice acima de 0,50;
em AP, `⟨corte a fixar⟩` ou julgamento global sem corte. O resultado é sempre relatado em separado para
PA e AP.

**Cardiomegalia radiográfica não é aumento de câmara.** Comparada ao ecocardiograma, a radiografia
deixa passar parte dos corações aumentados (Khan e Qamar, 2023) e da hipertrofia ventricular esquerda
(Ribeiro et al., 2012, coorte brasileira). O estudo só sustenta afirmações sobre o achado
radiográfico. Se os centros tiverem ecocardiograma em até `⟨N dias⟩`, a comparação é exploratória e
sujeita a viés de seleção, pois quem faz ecocardiograma não é amostra aleatória.

## 5. Modelo e congelamento

| Opção | O que fecha em G2 |
|---|---|
| Modelo próprio, treinado em dados públicos | o portão completo, se aprovado |
| `xrv-densenet121-res224-pc` (terceiro, nível A em cardiomegalia) | só a validação externa; a parte "modelo próprio" continua aberta |

**Proposta:** congelar os dois no mesmo dia, com o próprio como primário e o de terceiro como
comparador. Se não houver modelo próprio na data do congelamento, o de terceiro passa a primário e o
relatório diz que G2 ficou incompleto. A troca depois da abertura do teste não é permitida.

Sequência, com as ferramentas do repositório:

1. Cada centro monta o manifesto pseudonimizado; `scripts/check_g2_cohort.py` confere vazamento,
   centros e mínimos.
2. O plano de análise, em texto, inclui o hash impresso por `scripts/analyze_g2.py digest`. Se o código
   mudar depois, a análise é recusada.
3. `scripts/freeze_g2_manifest.py freeze` registra os hashes de pesos, limiares, plano de análise e
   coorte. O custodiante assina.
4. `scripts/freeze_g2_manifest.py verify` é executado antes de abrir o teste.
5. A inferência roda **uma vez**, dentro do hospital. Repetição por falha técnica é registrada.
6. Cada hospital roda `scripts/analyze_g2.py center` e entrega só o arquivo de agregados. A coordenação
   roda `combine`, que recusa centro omitido, contagem diferente da coorte congelada, congelamento
   diferente ou código diferente.

O verificador conta pacientes com referência. Por isso a leitura termina antes do congelamento, mas as
referências ficam com o custodiante: a equipe do modelo recebe só as contagens.

## 6. Tamanho amostral

O mínimo é elegibilidade, não cálculo final. O estatístico parte dele e considera:

| Entrada | Origem |
|---|---|
| AUROC suposta e margem até a barra | medição externa pública do modelo congelado, com desconto por mudança de população |
| Variação entre centros | `⟨…⟩`; com dois centros ela é mal estimada, e isso é limitação do estudo |
| Perdas por exame ilegível, indeterminado ou rejeitado | `⟨…⟩`, medida em amostra piloto fora do teste |
| Pesos da amostragem B | reduzem o tamanho efetivo |
| Calibração como objetivo formal | exige mais casos (Riley et al., 2021) |

Collins et al. (2016) recomendam no mínimo 100 eventos e, de preferência, 200 ou mais para validação
externa de modelos prognósticos. Aplicar isso a um classificador de imagem é extrapolação declarada.

## 7. Análise

| Item | Especificação |
|---|---|
| Unidade | paciente |
| AUROC primária | estimador empírico em cada centro, ponderado se a amostragem for B; média entre centros com peso igual ao número de pares positivo–negativo de cada um |
| IC95 | bootstrap percentílico por paciente, estratificado por centro, classe e estrato de sorteio; 2000 réplicas. Semente: 20261124 somada a um número derivado do nome do centro, para as réplicas serem independentes |
| Por centro | AUROC e IC de cada centro, sempre. Diferença grande entre centros é achado principal, mesmo com o critério atingido |
| Comparação entre modelos | diferença de AUROC no mesmo conjunto, pareada; secundária |
| Ausência de saída | contada e descrita. Análise de sensibilidade: pior escore possível para a classe. Se o critério só valer sem ela, o relatório diz isso ao lado do resultado |
| Subgrupos | descritivos; abaixo de 30 positivos ou 30 negativos, só contagens |
| VPP e VPN | não relatados na prevalência de amostra enriquecida |
| Multiplicidade | um só primário; secundários sem alegação confirmatória |
| Proibido após a abertura | mudar limiar, desfecho, exclusões ou modelo. Qualquer desvio é relatado |

O código é `scripts/analyze_g2.py`, testado com dados sintéticos. O resultado é publicado mesmo se o
critério não for atingido.

**Por que combinar em vez de juntar.** Uma AUROC única exigiria reunir escore e referência de cada
paciente fora do hospital. Também misturaria comparações entre centros, que refletem diferenças de
equipamento e prevalência, e não a capacidade de separar doentes de não doentes. Na combinação, só saem
estimativas, réplicas de bootstrap, contagens e um hash que prende o resultado ao centro, aos pacientes e à
referência da coorte congelada.

**Contagens pequenas.** Positivos e negativos por incidência abaixo de 5 são suprimidos, com as métricas de
PA e AP daquele centro, de onde seriam deduzidos. Já o número de indeterminados e de exames sem saída é
publicado exato, mesmo que seja 1: a sensibilidade é uma fração de pacientes analisados e já o revela, e as
diretrizes de relato (STARD) pedem que ele conste. O controlador precisa aceitar isso **antes** do
congelamento; se não aceitar, o desfecho primário daquele centro não pode ser exportado.

**Ponto para o estatístico.** Em simulação com 100 e 100, o IC percentílico foi um pouco mais permissivo que
o nominal no limite inferior; o intervalo na escala logit com variância de DeLong ficou no nominal, com
pequena perda de poder. Este modelo mantém o percentílico por coerência com o protocolo de G1. Trocar é
legítimo **até** o congelamento.

## 8. Dados, LGPD e ética

- O controlador é o hospital. Ele desidentifica na origem, guarda a chave e executa a inferência na
  própria rede. **Nenhuma imagem sai.** À coordenação chegam só agregados autorizados (§7).
- Base legal, guarda por cinco anos, dispensa de TCLE e seus pontos em aberto:
  [`protocolo-mrmc-G3.md`](protocolo-mrmc-G3.md) §10 e §11, que valem aqui. A dispensa **não é automática**:
  a Lei 14.874/2024 não a prevê expressamente, e a decisão é do CEP.
- Cada centro com participação própria tem apreciação ética própria. O fluxo entre proponente e
  coparticipante é confirmado com os CEPs.
- Os radiologistas que fazem a referência são equipe do estudo, não participantes, salvo entendimento
  diferente do CEP.

## 9. Perguntas para a primeira reunião com cada centro

1. Quem pode ser pesquisador responsável com vínculo e quem responde pela radiologia?
2. Quantos RX frontais de adultos por ano? Qual a proporção de AP? Quais fabricantes?
3. As imagens originais e os laudos são pesquisáveis por período? É possível contar laudos que citam
   aumento da área cardíaca, sem acesso nosso aos dados?
4. O hospital consegue rodar o software em máquina própria, sem internet? Há GPU? CPU basta, com mais
   tempo.
5. Dois leitores e um adjudicador têm horas disponíveis? Qual o custo e quem paga?
6. O CEP costuma aceitar dispensa de TCLE em estudo retrospectivo de imagem? Quais documentos pede?
7. O controlador aceita exportar o número exato de indeterminados e de exames sem saída, mesmo pequeno
   (§7)?
8. O centro prefere ser coordenador ou coparticipante? Como ficam autoria e publicação de resultado
   negativo?

**Decisão a buscar:** um responsável local e a autorização para a contagem do item 3. Ela define a
amostragem, o custo e o prazo.

## 10. Referências e estado de conferência

| Referência | Como foi conferida |
|---|---|
| Sounderajah V et al. STARD-AI. *Nat Med* 2025;31(10):3283-3289. DOI 10.1038/s41591-025-03953-8. **Há correção publicada** em 2026;32(9):3493, DOI 10.1038/s41591-026-04570-9 | PubMed (PMID 40954311 e 42443516), resumo; conteúdo da correção **não conferido** — ler antes de preencher a lista |
| Tejani AS et al. CLAIM: 2024 update. *Radiol Artif Intell* 2024;6(4):e240300. DOI 10.1148/ryai.240300 | PubMed (PMID 38809149) |
| Collins GS et al. *Stat Med* 2016;35(2):214-26. DOI 10.1002/sim.6787 | PubMed (PMID 26553135), resumo |
| Riley RD et al. *Stat Med* 2021;40(19):4230-4251. DOI 10.1002/sim.9025 | PubMed (PMID 34031906), resumo |
| Sahin H et al. *Int J Cardiovasc Imaging* 2019;35(1):195-206. DOI 10.1007/s10554-018-1442-x | PubMed (PMID 30143921), resumo; 130 pacientes com ecocardiograma |
| Khan AA, Qamar A. *J Pak Med Assoc* 2023;73(2):302-306. DOI 10.47391/JPMA.6089 | PubMed (PMID 36800715), resumo; 79 pacientes |
| Ribeiro SM et al. *Arq Bras Cardiol* 2012;99(3):825-33. DOI 10.1590/s0066-782x2012005000073 | PubMed (PMID 22858617), resumo; 177 hipertensos |
| Lei 14.874/2024, Decreto 12.651/2025, Res. CNS 466/2012 e 580/2018, LGPD | conferidas em `protocolo-mrmc-G3.md` §13 |
| Begg CB, Greenes RA. *Biometrics* 1983;39(1):207-15 (viés quando nem todos têm a referência) | PubMed (PMID 6871349), resumo |
| He H et al. *Stat Med* 2009;28(3):361-76. DOI 10.1002/sim.3388 (AUROC com ponderação inversa) | PubMed (PMID 18680124), resumo |
| DeLong ER et al. *Biometrics* 1988;44(3):837-45 | PubMed (PMID 3203132), resumo |
| Corte de 0,50 em PA; AUROC combinada por centro com peso por pares | prática corrente; **fonte não conferida** neste documento |

---

## Histórico de revisões

| Versão | Data | Alteração |
|---|---|---|
| v0.1 | 2026-12-30 | Criação do modelo; AUROC como desfecho primário |
