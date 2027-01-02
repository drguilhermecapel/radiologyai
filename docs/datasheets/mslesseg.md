# Datasheet — MSLesSeg (RM de crânio, esclerose múltipla, Catânia)

> Escrito à mão a partir do registro e da API pública do figshare, do artigo de origem, das tabelas
> de `info_dataset` do zip e de um controle de qualidade só da referência e da entrada (nenhum
> modelo carregado, nenhuma predição). O que não pôde ser conferido está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** da carga de lesão de substância branca do `lst-ai`: item
`lst-ai@mslesseg#lesion`, desfecho `agreement`, ICC(2,1) entre o `white_matter_lesion_volume_ml`
do produto e o volume da máscara de referência. Item só de medida (REQ-134), sem limiar nem ponto
de operação. Escrito em 02/01/2027, antes de qualquer predição no MSLesSeg.

## Ressalvas principais

- **O portão de entrada do produto ainda reprova muitos casos.** O `lst-ai` só roda com entrada
  já sem crânio. A regra original abstinha quando qualquer face do volume tinha sinal ou quando o
  volume não nulo passava de 2500 mL. Essa heurística de engenharia, não validada, estava congelada
  no manifesto antes da primeira contagem e reprovou 67 dos 75 pacientes. Em 96 das 97 imagens
  reprovadas havia sinal na face inferior do volume, em z = -72 mm do MNI152. Isso é compatível com
  tronco encefálico e cerebelo cortados pelo campo, mas **não foi conferido visualmente**.
- **Emenda de 02/01/2027, antes de qualquer predição.** A regra de seis faces em zero contradizia
  o uso previsto do manifesto, que cita entradas como as do MSLesSeg. A regra nova libera só a face
  caudal, identificada pela afim, até 30 cm² de sinal. Esse limite vem da anatomia: o forame magno
  tem cerca de 8 cm², o cerebelo inferior com o tronco cerca de 28 cm² e o pescoço adulto de 80 a
  140 cm². As outras cinco faces continuam em zero, o limite de 2500 mL continua, e orientação
  incerta mantém a regra estrita. Os limiares foram escritos no manifesto e testados **antes** da
  recontagem e não foram reajustados depois dela. Na recontagem, só da entrada, passam 68 FLAIR e
  31 T1, ou seja, **31 pacientes com as duas**. Os outros 44 reprovam, todos pelo T1. Como o
  protocolo não tolera abstenção, o item **ainda reprova** pelas regras.
- **Volumes em espaço MNI.** Cada sequência foi registrada ao MNI152 de 1 mm por FLIRT afim com 12
  graus de liberdade, e o crânio foi retirado depois com FSL BET. Referência e produto medem volume
  nesse espaço, não no nativo.
- **Uma máscara por exame.** Um avaliador júnior anotou e dois seniores revisaram e validaram. Não
  há segunda anotação independente, e o teto interleitor não foi publicado.
- **Aquisição heterogênea.** Não houve protocolo único. Há aparelhos de 1,5 e 3 T, a maioria
  Philips, e muitos exames foram feitos em clínicas privadas e trazidos pelos próprios pacientes. O
  LST-AI treinou só em Philips Achieva 3 T de um centro.

## Fonte e licença

- Guarnera, Rondinella et al., "MSLesSeg: baseline and benchmarking of a new Multiple Sclerosis
  Lesion Segmentation dataset", Scientific Data 2025, doi:10.1038/s41597-025-05250-y.
- figshare 27919209 v1 (doi:10.6084/m9.figshare.27919209.v1), CC BY 4.0. O artigo informa que o
  hospital autorizou a publicação sob CC BY 4.0, com consentimento dos pacientes e parecer do
  Comitato Etico Catania 2 (prot. 810/C.E., 20/12/2020).
- Arquivo usado: `MSLesSeg Dataset.zip`, id 52771814, com 1.473.284.755 bytes. O md5
  `cb30cfb13b0981443c300a5e51dd91cd` foi conferido depois do download e coincide com o informado
  pelo figshare. Não foram usados `MSLesSeg_RAW.zip` (DICOM convertido, sem registro),
  `mat_files.zip` (transformações) nem o código de pré-processamento.
- Cache: `/root/medai-cache/datasets/mslesseg/` (`download/` com o zip, `extracted/` só com
  FLAIR, T1 e máscara do exame selecionado e as tabelas de `info_dataset`). Tabelas por paciente
  e linhas por caso ficam fora do git.

## Conteúdo

- 75 pacientes e 115 exames. No treino, 53 pacientes (P1 a P53) têm de 1 a 4 tempos em
  `train/P<n>/T<k>/`. No teste, 22 pacientes (P54 a P75) têm um tempo cada em `test/P<n>/`.
- Cada exame tem T1, T2, FLAIR e `MASK`, em NIfTI float32 de 182 x 218 x 182 voxels de 1 mm
  (orientação LAS).
- **As máscaras do teste estão no zip público.** No desafio do ICPR 2024 só o treino foi
  compartilhado com os participantes. Hoje o zip traz as 115 máscaras.
- `info_dataset/clinical_data.csv` tem idade, sexo, tipo de EM, EDSS, número e volume de lesões
  por exame. `patient_scanners_info_*.csv` traz fabricante, modelo, matriz, espaçamento, espessura
  e tempos de cada sequência.

## Quem anotou

O artigo descreve o processo. Um avaliador júnior segmentou as lesões hiperintensas no FLAIR
registrado, no JIM 9.0, e usou T2 e T1 para resolver casos ambíguos. Ele passou por sessões de
treino com os seniores e seguiu um protocolo escrito. Um neurorradiologista e um neurologista
seniores, ambos dedicados a EM, revisaram e validaram todas as máscaras. A concordância interleitor
**não foi publicada**.

## Seleção e regras do item

- Um exame por paciente: o **primeiro tempo**, isto é, `T1` no treino e o único exame no teste.
  Um primeiro tempo incompleto não é trocado por um tempo posterior.
- Treino e teste dos autores entram juntos, porque o LST-AI não treinou em nenhum dos dois.
- Critérios de elegibilidade: FLAIR, T1 e máscara presentes; mesma grade e mesma afim nas três
  imagens, com tolerância de 1e-3; máscara só com 0 e 1. Uma máscara vazia continuaria elegível,
  porque 0 mL é um valor legítimo.
- `y_true` é o número de voxels da máscara vezes o volume do voxel calculado pela afim, em mL.
  `y_pred` é o `white_matter_lesion_volume_ml` do produto, medido na grade do FLAIR de entrada.
  Abstenção, erro ou recusa ficam no denominador e reprovam, porque o protocolo 2026-11-v1 não
  tolera abstenção.
- A predição passa pelo registro do produto e não roda enquanto o manifesto do `lst-ai` estiver
  `planned`. Ela também não roda em nenhum exame do MSLesSeg antes de o modelo ficar `available`.

## Controle de qualidade (só referência e entrada, 02/01/2027)

- 75 pacientes selecionados, todos com FLAIR, T1 e máscara no primeiro tempo. O CRC-32 de cada
  membro extraído foi conferido.
- 75 elegíveis: 53 do treino e 22 do teste. Nenhuma máscara vazia, nenhuma divergência de grade ou
  afim e nenhuma máscara não binária.
- O volume calculado confere em 1% com a coluna `Lesion Volume` da tabela clínica nos 75 casos. A
  razão mediana é 1,000, o que indica que a unidade da tabela é mm³.
- Faixas de volume da referência: 37 pacientes abaixo de 5 mL, 25 entre 5 e 20 mL e 13 acima de
  20 mL.
- Portão "sem crânio" do produto, regra estrita original: 37 FLAIR e 60 T1 reprovados, 67
  pacientes ao todo. Há sinal na face inferior em 37 FLAIR e 59 T1, e 1 T1 passa de 2500 mL. O
  volume não nulo do FLAIR vai de 1634 a 3493 mL.
- Emenda de 02/01/2027, antes de qualquer predição: o portão passou a liberar só a face caudal,
  reconhecida pela afim, até 30 cm² de sinal; as outras cinco faces continuam em zero e o volume
  não nulo continua limitado a 2500 mL. Os limiares vêm da anatomia e foram fixados antes desta
  recontagem. A recontagem leu só T1 e FLAIR, sem modelo e sem máscara. A face caudal foi
  reconhecida nas 150 imagens. Passam 68 FLAIR e 31 T1, ou 31 pacientes com as duas entradas.
  Reprovam 44 pacientes, todos pelo T1 e 7 também pelo FLAIR. Em 43 T1 e 7 FLAIR a área na face
  caudal passa de 30 cm²: vai de 30,9 a 181,2 cm² no T1 e de 31,5 a 68,9 cm² no FLAIR. **Não foi
  conferido visualmente** se é tecido extracerebral deixado pelo BET ou cerebelo mais largo no
  nível do corte. 1 T1 passa de 2500 mL. O item ainda reprova por abstenção, porque o protocolo
  exige `max_abstention_fraction` 0. O limiar não será reajustado depois desta contagem.
- No primeiro exame, os pacientes têm de 18 a 58 anos: 48 mulheres e 27 homens. São 71 com EM
  remitente-recorrente, 3 com EM secundariamente progressiva e 1 com EM primariamente progressiva.
  Aparelhos: 41 Philips Ingenia, 24 Philips Achieva ou Achieva dStream, 8 GE, 1 Siemens e 1 sem
  registro. A intensidade de campo por exame não consta das tabelas.

## Linhagem

O LST-AI declara treino em 491 pares T1w + FLAIR de um único centro (TUM), que não são públicos
nem têm lista de casos. O MSLesSeg vem do Hospital Garibaldi, em Catânia, e foi publicado depois
do artigo do LST-AI (NeuroImage: Clinical 2024). O vazamento é `none` por declaração, e **não há
conferência por imagem possível**. Também **não foi conferido** se os pesos do pacote 2.0.0 são os
do artigo, sem dado de treino adicional.

## Emenda de 02/01/2027: idade (antes de qualquer predição)

O manifesto do `lst-ai` exige idade adulta, e NIfTI não traz idade. Sem esta emenda, todo caso se absteria por população não validada, além das abstenções do portão sem crânio já registradas. A idade de cada exame passa a vir de `info_dataset/clinical_data.csv` (colunas `Patient`, `Timepoint` e `Age`). Os 75 exames elegíveis têm idade, e todos são adultos.
