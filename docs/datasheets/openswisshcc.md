# Datasheet — OpenSwissHCC (RM multiparamétrica de fígado cirrótico, CHUV)

> Escrito à mão a partir do artigo de dados, do registro no Zenodo, dos arquivos baixados para
> o cache local (`/root/medai-cache/datasets/openswisshcc/`, fora do git) e do código que os
> consome (`scripts/predict_mr_openswisshcc.py`). Nenhum pixel nem máscara é versionado. O que
> não pôde ser conferido está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** da segmentação de lesões hepáticas em RM pelo
`totalseg-liver-lesions-mr` (tarefa `liver_lesions_mr` do TotalSegmentator). O item
`totalseg-liver-lesions-mr@openswisshcc` foi escrito em 02/01/2027, antes de qualquer
inferência. O desfecho é `segmentation`: Dice médio por paciente contra a união das lesões
segmentadas na fase arterial. O item está `pending` por três motivos:

- o manifesto ainda é `planned`, sem execução real ponta a ponta;
- a conferência de linhagem por imagem ainda não rodou;
- a predição depende das duas anteriores.

## Ressalvas principais

- **Sem negativos.** Os 69 pacientes sem CHC não têm lesão segmentada e ficam fora do item. O
  item mede segmentação; a especificidade da detecção não é avaliável.
- **Só as maiores lesões.** O protocolo de anotação delineia até as 5 maiores lesões por exame.
  Componentes previstos fora da referência podem ser lesões reais.
- **Lesões pequenas em fígado cirrótico.** O diâmetro mediano é 17 mm, e 86 das 136 lesões têm
  menos de 20 mm. O volume de referência por paciente tem mediana de 7,6 mL. O Dice penaliza
  muito erros de borda em alvos pequenos.
- **Teto interleitor com 5 pacientes.** A segunda leitura independente só existe para 5
  pacientes. A concordância entre os dois leitores nesses casos, calculada só entre máscaras
  humanas e registrada no plano, fica perto da barra do protocolo.
- **Resultado prévio baixo.** No teste interno da fonte (Nicoli et al. 2025,
  doi:10.1007/s10278-025-01716-y; 34 RM de Basileia), o desempenho em RM ficou bem abaixo da
  barra do protocolo e do desempenho em TC (números citados no plano e no manifesto).

## Fonte e licença

- Artigo de dados: OpenSwissHCC, *Scientific Data* 2026 (doi:10.1038/s41597-026-08506-3, *article
  in press*, CC BY 4.0). Coorte retrospectiva de um centro, o Centre Hospitalier Universitaire
  Vaudois (CHUV, Lausanne): 132 adultos com risco de CHC (cirrose ou fibrose F3+), RM entre 2011
  e 2020, a primeira de cada paciente.
  - 63 pacientes com CHC: ao menos uma lesão LI-RADS 5, tumor em veia, ou LI-RADS 3/4/M
    comprovado por biópsia.
  - 69 sem CHC, sorteados da mesma coorte, com RM de controle depois de pelo menos 6 meses.
- Registro Zenodo 21992461 (versão 2 do conceito 17517079; publicado em 18/08/2026), **CC BY
  4.0**, acesso aberto, publicado pelos autores. A versão 2 acrescenta:
  - `annotation_status.tsv`;
  - a segunda leitura de 5 pacientes;
  - correções de nomes e de metadados.
- Aquisição:
  - aparelhos Siemens, 97% a 3 T;
  - VIBE 3D com supressão de gordura;
  - ácido gadotérico (extracelular);
  - fases nativa, arterial (única ou tripla, TTC-1 a TTC-3), portal e tardia, mais T2 e DWI.
- Pré-processamento pelos autores:
  - reorientação para RAS;
  - correção de campo de polarização (SimpleITK).

## Quem anotou

Fígado e lesões foram delineados manualmente no MINT Lesion por um radiologista com 2 anos de
experiência em abdome. Um especialista com mais de 8 anos revisou e corrigiu as máscaras. Cada
lesão (L1 a L5) tem uma máscara binária em cada fase em que é visível. A lesão sem correlato numa
fase fica sem máscara nessa fase, e `annotation_status.tsv` registra o motivo.

## O que o projeto baixou

- `download`: `README.md`, `data_description.txt`, `participants.tsv`, `annotation_status.tsv`
  e `derivatives.zip` (113,8 MB, com as máscaras). O md5 de cada arquivo confere com o do
  Zenodo.
- `index`: lê por HTTP Range só o diretório central dos três zips de imagens (4,3 a 5,3 GB cada)
  e grava `members.csv`, com 4304 membros.
- `select`: um exame por paciente com máscara arterial (63 pacientes). Só a imagem arterial de
  cada um é extraída por Range: 63 imagens, cerca de 745 MB. O CRC-32 de cada membro é conferido
  pelo `zipfile`. O md5 dos zips inteiros **não foi conferido**, porque eles não foram baixados
  inteiros. O sha256 de cada imagem fica em `selection.csv`.

## Seleção e regras do item

- População: os 63 pacientes com CHC, sem amostragem; unidade = paciente.
- Entrada: a imagem arterial `acq-water` da subfase escolhida pelos leitores (coluna
  `Arterial phase TTC selection` do `participants.tsv`). São 27 aquisições arteriais únicas, 30
  TTC-3, 4 TTC-1 e 2 TTC-2. Não há reamostragem nem registro.
- Referência: uma máscara por lesão, na subfase de entrada, de qualquer tipo de lesão. A
  referência do paciente é a união dessas máscaras.
- Emenda de 02/01/2027, antes de qualquer inferência e sem saída de modelo:
  - A primeira regra escolhia a fase pela maioria das máscaras e unia todas as máscaras
    arteriais.
  - A contagem só da referência mostrou a mesma lesão em duas ou três subfases em 2 pacientes
    (sub-060 e sub-070).
  - A regra passou a usar a subfase dos leitores e uma máscara por lesão. A fase dos outros 61
    pacientes não mudou.
- Contagem só da referência:
  - 63 de 63 elegíveis: mesma grade e afim, máscaras binárias, nenhuma imagem duplicada;
  - nenhuma recusa do carregador do produto, e todos os exames têm de 48 a 104 cortes;
  - 136 máscaras e 134 componentes (conectividade 26);
  - 97 CHC, 34 nódulos displásicos presumidos e 5 hemangiomas;
  - volume de referência por paciente de 0,8 a 121 mL, com tercis em 4,1 e 13,0 mL.
- Predição:
  - rótulo `liver_lesions` da tarefa `liver_lesions_mr`, com o portão `totalseg-total-mr`;
  - passa pelo registro e pelo carregador NIfTI do produto;
  - o mapa ZYX do produto volta à grade XYZ do NIfTI para o Dice.
- Dice por paciente. Abstenção, erro, predição vazia ou recusa do carregador valem 0. Barra:
  Dice médio ≥ 0,85.
- Análises secundárias fixadas antes, sem julgamento:
  - sensibilidade por lesão;
  - componentes previstos sem voxel de referência;
  - Dice por tercil de volume;
  - Dice contra a segunda leitura nos 5 pacientes.
- Falha de bancada: segue a regra do item `totalseg-liver-lesions@crlm`, com uma refação e uma
  análise conservadora.

## Linhagem

- Treino do Dataset589: pelo artigo da fonte (Nicoli et al. 2025, Métodos), 750 estudos
  internos do Hospital Universitário de Basileia (429 TC e 321 RM), tirados do *data warehouse*
  clínico. Nenhuma base pública é declarada, e o pacote de pesos se chama `750subj`.
- Rede de recorte (Dataset852, TotalSegmentator MRI): treinou em RM de Basileia.
- O OpenSwissHCC é de Lausanne. Pela tabela de linhagem, o vazamento esperado é `none`.
- Datas: o OpenSwissHCC saiu em fevereiro de 2026, e os pesos do Dataset589 subiram ao release
  em 16/03/2026. A data, sozinha, não exclui sobreposição.
- Exames externos: 6 dos 63 exames têm `Machine = External`, isto é, aparelho de fora, com origem
  não descrita.

O treino do Dataset589 foi publicado no Zenodo 20272347 (CC BY 4.0, 20,5 GB, sem origem por
caso). A conferência por imagem é **obrigatória antes de medir**:

- comando: `scripts/predict_mr_openswisshcc.py lineage`, implementado e ainda não rodado;
- o zip é lido em fluxo, sem gravar em disco;
- critério: o do PleThora, adaptado à RM. A intensidade é normalizada pelos percentis 1 e 99 de
  cada imagem, e a regra exige NCC ≥ 0,6 nas projeções coronal e sagital em passa-alta a 1,5 mm,
  com controle positivo por caso;
- qualquer correspondência declara o vazamento conhecido e limita o item a C;
- o `predict` recusa enquanto não houver `lineage.json`.

Uma triagem por geometria, só descritiva, comparou cada exame com o `dataset_fingerprint.json`
do pacote de pesos. Ela rodou antes de a regra acima ser escrita. Em 12 dos 63 exames, alguma
imagem de treino tem o mesmo espaçamento e um recorte compatível (de 1 a 49 candidatas por
exame). São protocolos Siemens comuns, que casam por acaso.

## Resultados medidos

Nenhum. O item está `pending`, e nenhuma predição foi feita no OpenSwissHCC.
