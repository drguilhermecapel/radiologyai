# Datasheet — Colorectal-Liver-Metastases (TC portal pré-operatória, MSKCC)

> Escrito à mão a partir do artigo de dados, da página da coleção no TCIA, dos arquivos baixados
> para o cache local (`/root/medai-cache/datasets/crlm/`, fora do git) e do código que os consome
> (`scripts/predict_ct_crlm.py`). Nenhum pixel nem máscara é versionado. O que não pôde ser
> conferido está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** da segmentação de lesões hepáticas por dois modelos, com
a mesma referência e as mesmas regras (desfecho `segmentation`, Dice médio por paciente contra a
união dos tumores segmentados):

- `totalseg-liver-lesions@crlm`, escrito em 30/12/2026 antes de qualquer inferência;
- `totalseg-liver-vessels@crlm` (rótulo `liver_tumor`), escrito no mesmo dia, antes de qualquer
  inferência desse modelo. O vazamento é conhecido de antemão (ver Linhagem).

E uma avaliação de medida, com desfecho `agreement`: a atenuação hepática em fase portal do
`ct-biomarkers` (`ct-biomarkers@crlm#steatosis_portal_venous`), escrita em 02/01/2027 antes de
qualquer predição desse modelo no CRLM (ver [a seção própria](#atenuação-hepática-portal-do-ct-biomarkers)).

## Ressalvas principais

- **Sem negativos.** A coorte só inclui pacientes com tumor visível na TC pré-operatória. O item
  mede segmentação; a especificidade da detecção não é avaliável.
- **Leitor único.** As máscaras foram feitas de forma semiautomática (Scout Liver) por um
  radiologista ou fellow. Não há segunda leitura, então o teto de concordância é desconhecido.
- **Lesões não segmentadas.** O artigo não diz se todas as lesões visíveis foram segmentadas.
  Componentes previstos fora da referência podem ser lesões reais.
- **Um tipo de lesão.** Só metástases de câncer colorretal, 62% após quimioterapia neoadjuvante.
- **Sem resultado prévio para estes pesos.** Nicoli et al. 2025 (doi:10.1007/s10278-025-01716-y)
  avaliam outro modelo (MR+TC, 750 estudos).

## Fonte e licença

- Simpson et al. 2024, *Scientific Data* (doi:10.1038/s41597-024-02981-2): 197 pacientes de 384
  ressecções consecutivas no Memorial Sloan Kettering Cancer Center, com TC portal até 6 semanas
  antes da cirurgia. Excluídos: óbito em 90 dias, seguimento menor que 24 meses, infusão arterial
  hepática prévia, ablação, mais de 3 ressecções em cunha no remanescente ou nenhum tumor visível.
- Coleção TCIA `Colorectal-Liver-Metastases` (doi:10.7937/QXK2-QG03), **CC BY 4.0** por série no
  NBIA. Uma série CT e uma série SEG por paciente, no mesmo estudo.
- Tomógrafos GE LightSpeed 16 e VCT, atraso de 80 s. As datas DICOM foram deslocadas na
  desidentificação e não são usadas.

## Quem anotou

Fígado, tumores, veias hepática e porta e remanescente hepático futuro, segmentados de forma
semiautomática por um radiologista ou fellow e convertidos para DICOM SEG no 3D Slicer. Cada tumor
é um segmento (`Tumor_N`, SNOMED 4147007 "Mass").

## O que o projeto baixou

- `select` lê a coleção no NBIA e exige uma série CT e uma SEG por paciente, no mesmo estudo: 197
  pacientes, em `selection.csv`.
- `download` baixa as duas séries por paciente, confere a contagem de arquivos contra o NBIA e
  grava o sha256 do zip baixado em `.medai-series.json`.

## Seleção e regras do item

- Todos os 197 pacientes, sem amostragem; unidade = paciente.
- Referência: união dos segmentos de tumor do SEG, posta na grade da TC pelas coordenadas do
  paciente: posição, orientação e espaçamento DICOM de cada quadro e o inverso da afim da TC. Cada
  voxel precisa cair num voxel inteiro da TC (tolerância de 0,01) ou a conversão interrompe. A
  regra escrita primeiro exigia orientação identidade e interrompeu no CRLM-CT-1074, cujo SEG está
  girado 180° no plano. Foi emendada em 30/12/2026, antes de qualquer inferência; é a mesma
  geometria, sem escolha por caso. Conferência sem o modelo: 197 de 197 referências montadas, com
  524 tumores e volume mediano de 9,5 mL.
- Predição: rótulo `liver_lesions` da tarefa `liver_lesions` (manifesto `totalseg-liver-lesions`),
  com o portão `totalseg-total-3mm`, pelo registro e pelo carregador de série do produto.
- Dice por paciente; abstenção, erro, predição vazia ou TC recusada pelo carregador valem 0. Barra:
  Dice médio ≥ 0,85.
- Análises secundárias fixadas antes: sensibilidade por lesão (conectividade 26), componentes
  previstos sem voxel de referência e Dice por tercil de volume tumoral.

## Linhagem

O treino do Dataset591 foi publicado em 2026 (Zenodo 20272572, CC BY 4.0, 842 casos em nnU-Net v2
com identificadores aleatórios, criador no Hospital Universitário de Basileia), sem origem por
caso. O MSD Task08, também do MSKCC, é uma fonte pública plausível de sobreposição. O zip tem
38,9 GB e é lido em fluxo, sem ser gravado em disco: o CRC32 de cada membro é conferido, e o md5 do arquivo inteiro só quando o fluxo não é interrompido (uma queda de conexão retoma do próximo membro por Range). Antes de o item virar
`measure`, `predict_ct_crlm.py lineage` compara cada TC com as 842 imagens de treino pelo
critério do PleThora: projeções coronal e sagital em passa-alta a 1,5 mm, correlação normalizada
≥ 0,6 nas duas, com controle positivo por caso. Qualquer correspondência torna o vazamento
conhecido. O treino da rede de recorte (`totalsegmentator-ct`) não é conferido por imagem.

### Resultado da conferência do `liver_lesions` (30/12/2026, antes de qualquer Dice)

Pela regra pré-registrada, 22 das 197 TC casaram com uma imagem de treino do Dataset591 (NCC
mínima entre as duas projeções de 0,75 a 0,86); os 197 controles positivos passaram. O
vazamento fica **conhecido** e o item, limitado a C. A regra prevalece, mas o padrão indica que
boa parte dessas correspondências é inespecífica:

- as 22 caem em só 5 imagens de treino, e uma delas casa com 13 pacientes diferentes, o que não
  pode ser identidade;
- a segunda melhor imagem de treino fica quase tão alta quanto a primeira em todos os 22 casos,
  ao contrário de uma duplicata verdadeira;
- os 22 são TC de cortes finos (mediana de 121 imagens, contra 53 nos demais).

A emenda pré-Dice também procurou as 443 TC do MSD Task08 no Dataset591: 21 casaram (19 de
treino e 2 de teste do MSD), o que declara o Dataset591 derivado do MSD Task08 pela regra. O
padrão se repete: as 21 caem em 7 imagens de treino, com a segunda melhor quase igual à
primeira. Nas TC abdominais de cortes finos, o critério de projeções parece pouco específico.
Isso fica registrado como limitação do método; os rótulos seguem as regras fixadas antes.

Uma confirmação por comparação 3D dos pares fica como análise descritiva e não muda o rótulo.

### Linhagem do `liver_vessels`

Os pesos da tarefa de vasos hepáticos foram treinados nos 303 casos de treino do MSD Task08
(o `dataset_fingerprint.json` do pacote de pesos casa 303 de 303 com as imagens publicadas).
O MSD Task08 reúne 443 TC portais do MSKCC e cita entre suas fontes Simpson et al. 2017
(doi:10.1245/s10434-017-5896-1), a mesma série de ressecções que o artigo do CRLM declara ter
usado. A ligação é documental, então o vazamento é conhecido e o item fica limitado a C. A
conferência por imagem é só descritiva, porque outra TC do mesmo paciente não seria detectada.

Resultado da conferência descritiva (01/01/2027, depois da inferência e antes de qualquer Dice,
com o vazamento já declarado): 114 das 197 TC do CRLM casam com uma das 303 imagens de treino do
MSD Task08, 109 delas com NCC ≥ 0,99, o que indica a mesma imagem e não só o mesmo paciente. Os
197 controles positivos passaram. Ao contrário das correspondências do Dataset591, as 109 caem
em 109 imagens de treino diferentes, e a segunda melhor imagem fica, na mediana, em NCC 0,39,
o padrão de uma duplicata verdadeira. O
arquivo `lineage.json` fica no cache da bancada (`eval-preds/totalseg-liver_vessels/crlm/`).

O MSD Task08 foi baixado da distribuição oficial (bucket `msd-for-monai`, AWS Open Data), com
9.347.254.784 bytes e sha256 `ee880799f12e3b6e1ef2f8645f6626c5b39de77a4f1eae6f496c25fbf306ba04`.
O mesmo conjunto serve a uma emenda do item `liver_lesions`, escrita antes de qualquer Dice: as
443 TC do MSD são procuradas no treino do Dataset591, e qualquer correspondência torna o vazamento
conhecido também para esse modelo.

## Resultados medidos

`totalseg-liver-lesions@crlm`, medido em 01/01/2027 a partir de um commit limpo. **Reprovado.** O registro é `evidence/measured/crlm/totalseg-liver-lesions/liver_lesion.json`: Dice médio 0,613 [0,577; 0,649], mediana 0,707, nos 197 pacientes; a única predição vazia conta como 0. A barra é Dice médio ≥ 0,85. O vazamento é conhecido pela regra de linhagem fixada antes de qualquer inferência, então a reprovação não refuta `ct.focal_liver_lesion` e o trio fica em D.

Houve duas falhas de bancada, CRLM-CT-1082 e CRLM-CT-1135 (falta de memória do contêiner), refeitas sozinhas. Na análise conservadora da emenda de 01/01/2027, em que os dois casos contam como 0 (`evidence_conservative.parquet`, ao lado do `evidence/measured/crlm/totalseg-liver-lesions/liver_lesion.json`), o Dice médio é 0,606 e o veredito não muda.

Análise secundária por lesão, sem julgamento, das linhas do `evidence/measured/crlm/totalseg-liver-lesions/liver_lesion.json`: 428 de 525 lesões de referência (conectividade 26) com algum voxel previsto e 463 componentes previstos sem nenhum voxel de referência.

`totalseg-liver-vessels@crlm` (rótulo `liver_tumor`), medido em 01/01/2027 a partir de um commit limpo. **Reprovado.** O registro é `evidence/measured/crlm/totalseg-liver-vessels/liver_tumor.json`: Dice médio 0,727 [0,694; 0,755], mediana 0,799, nos 197 pacientes; as 3 predições vazias contam como 0. A barra é Dice médio ≥ 0,85. Como o vazamento era conhecido antes de medir, a reprovação não refuta `ct.focal_liver_lesion` e o trio fica em D.

Houve uma falha de bancada, CRLM-CT-1026 (falta de memória do contêiner com duas inferências em paralelo), refeita sozinha. Na análise conservadora da emenda de 01/01/2027, em que esse caso conta como 0 (`evidence_conservative.parquet`, ao lado do `evidence/measured/crlm/totalseg-liver-vessels/liver_tumor.json`), o Dice médio é 0,723 e o veredito não muda.

Análise secundária por lesão, sem julgamento, das linhas do `evidence/measured/crlm/totalseg-liver-vessels/liver_tumor.json`: 392 de 525 lesões de referência (conectividade 26) com algum voxel previsto e 104 componentes previstos sem nenhum voxel de referência.

## Atenuação hepática portal do `ct-biomarkers`

Item `ct-biomarkers@crlm#steatosis_portal_venous`, pré-especificado em 02/01/2027, antes de
qualquer predição do `ct-biomarkers` no CRLM. Script: `scripts/predict_ct_crlm_biomarkers.py`
(mesma seleção e mesmos arquivos baixados pelos itens de lesão; a conversão do SEG é a mesma
função, generalizada para qualquer segmento).

- **Medida.** `liver_attenuation_portal_venous_hu`: HU médio do fígado do mapa `total` do
  `totalseg-total-3mm` erodido 5 mm. Barra do protocolo: ICC(2,1) ≥ 0,75 com ≥ 30 pacientes, sem
  abstenção tolerada.
- **Referência.** HU médio da mesma TC no parênquima de referência erodido 5 mm, com o `erode_mm`
  do produto na mesma grade. Parênquima = segmento rotulado `Liver` (o `Liver Remnant` tem o mesmo
  código SNOMED e fica fora) menos a união dos segmentos `Tumor_N`. A erosão também afasta 5 mm
  das margens dos tumores. É uma referência derivada de máscara de especialista, não uma ROI
  manual; a máscara do produto não exclui tumores, e metástase dentro do núcleo previsto conta como
  erro do produto.
- **Fase.** O artigo de dados declara todas as TC portais pré-operatórias, com atraso de 80 s. O
  avaliador fixa `ImageMeta.contrast_phase = "portal_venous"` em todos os casos, como o LNDb fixa
  "sem contraste". O portão de fase do produto fica satisfeito por construção e não é avaliado. Nos
  cabeçalhos, 195 das 197 séries nomeiam agente em `ContrastBolusAgent` (oral e/ou iodado) e 2 têm a
  tag vazia; a fase por caso **não conferida**.
- **População.** TC lida pelo carregador do produto, segmento `Liver` não vazio e núcleo de
  referência ≥ 10 mL (a regra de engenharia que o produto aplica ao seu núcleo). Fígado encostando
  no limite craniocaudal não exclui, porque o produto não se abstém por isso.
- **Contagem só da referência (02/01/2027, nenhum modelo carregado).** 197 elegíveis, 0
  com parênquima vazio, 0 com núcleo < 10 mL e 0 TC recusadas pelo carregador. Entre
  os elegíveis: 10 abaixo de 80 HU, 7 entre 80 e 90 HU e 180 com 90 HU ou mais;
  28 com fígado encostando no limite craniocaudal; em 197 a maior parte dos voxels de
  tumor cai dentro do segmento `Liver`, o que confirma que ele inclui os tumores.
- **Secundária descritiva, sem julgamento.** Concordância da decisão nos pontos de operação do
  manifesto (80 e 90 HU, Pickhardt 2024). Atenuação não é esteatose por RM-PDFF nem por biópsia, e
  62% dos pacientes receberam quimioterapia neoadjuvante.
- **Linhagem.** Pela tabela, `crlm` e `totalsegmentator-ct` não têm linhagem comum (vazamento
  `none`). O CRLM contém 109 cópias de imagens de treino do MSD Task08 (conferência do
  `totalseg-liver-vessels@crlm`), e não se sabe se o MSD Task08 ou o CRLM entram no TotalSegmentator.
  Antes de virar `measure`, cada TC elegível é comparada às 1939 TC do TotalSegmentator v3 pelo
  critério do PleThora, do KiTS23 e do AMOS; qualquer correspondência torna o vazamento conhecido
  (teto C). As projeções do CRLM ficaram em cache na contagem da referência.
- **Conhecimento prévio.** O `totalseg-total-3mm` já rodou nessas TC como portão dos itens de lesão
  hepática, sem gravar a máscara `total` nem atenuação; os Dice daqueles modelos já eram conhecidos.
  Nenhum resultado do `ct-biomarkers` no CRLM é conhecido.

### Levantamento que levou a esta escolha (02/01/2027)

As outras medidas da linha "Biomarcadores em HU" do roteiro não têm, por ora, conjunto aberto com
referência independente que o produto consiga medir sem abstenção:

- **Diâmetro aórtico.** O AVT (figshare 14806362) segue sem licença no registro (campo `license`
  nulo na API em 02/01/2027) e inclui casos do KiTS19; o AortaSeg24 exige termo de uso assinado; o
  AortaSeg-60 (Zenodo, CC0) tem máscaras do próprio TotalSegmentator, sem correção manual. A aorta
  do AMOS continua fora (região abdominal definida pelas vértebras do próprio modelo).
- **L1 trabecular.** O VerSe tem máscaras de vértebra abertas, mas só em NIfTI, sem kVp nem idade:
  o produto exige 120 kV e adulto e se absteria em todos os casos. O LUMOS (Zenodo 18173664, TC
  lombar com DXA, CC BY-NC 4.0) mede outra grandeza (DMO por DXA) e não foi conferido por limite
  de taxa do Zenodo.
- **%LAA-950.** Nenhum conjunto aberto com escore manual de enfisema e TC sem contraste confirmada,
  corte fino e kernel conhecido foi encontrado.
- **Índice de Evans.** É saída do `totalseg-ventricle-parts`, não do `ct-biomarkers`; fica fora
  desta frente.
