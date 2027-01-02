# Datasheet — Heart Dataset (RX de tórax PA, Mendeley Data)

> Escrito à mão a partir da página e da API pública do Mendeley Data, do artigo de origem e de um
> controle de qualidade só da referência (nenhum modelo carregado). O que não pôde ser conferido
> está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** do índice cardiotorácico (ICT) do `xrv-pspnet-chestxdet`
(item `xrv-pspnet-chestxdet@mendeley-heart`, desfecho `agreement`, ICC(2,1) entre o ICT do modelo e
o ICT das máscaras manuais). Escrito em 01/01/2027, antes de qualquer predição neste conjunto.

## Ressalvas principais

- **Procedência fraca.** O artigo não nomeia o hospital, declara o comitê de ética "não
  aplicável" e não cita origem pública das imagens. O resultado serve para pesquisa e não
  sustenta sozinho uma indicação.
- **Sem DICOM.** As imagens foram redimensionadas pelos autores para 512 x 512 e distribuídas em
  NIfTI, sem metadados. A incidência PA ortostática vem da descrição do conjunto, não de metadado;
  o REQ-124 exige metadado DICOM para aplicar o limiar 0,5, então este item mede só a
  concordância do ICT, não a decisão de cardiomegalia.
- **Unidade = imagem.** Não há id de paciente. Três pares de imagens têm pixels idênticos e ficam
  com uma imagem cada (111 imagens medidas). Quase-duplicatas não são detectáveis.
- **Definição de coração diferente.** A máscara de coração dos leitores sobe pelo mediastino
  superior, e a do ChestX-Det separa coração e mediastino. Observado antes de qualquer predição;
  pode aparecer como viés do ICT e não é ajustado.
- **Redimensionamento anisotrópico.** O ICT é razão de duas larguras horizontais e não muda com a
  escala horizontal, mas a escala vertical desconhecida altera a forma das estruturas vistas pelo
  modelo.

## Fonte e licença

- Jalal et al., "Heart Dataset", Mendeley Data, versão 2 de 24/01/2025,
  [DOI 10.17632/czmn5ypdz5.2](https://doi.org/10.17632/czmn5ypdz5.2), CC BY 4.0 (campo
  `data_licence` da API). Uso comercial permitido com atribuição.
- Artigo de origem: *Applied Sciences* 2024;14(21):10020,
  [DOI 10.3390/app142110020](https://doi.org/10.3390/app142110020).
- Instituição declarada no registro: Salahaddin University-Hawler. Hospital **não conferido**.
- Download pelo zip oficial da API do Mendeley (`czmn5ypdz5-2.zip`, sha256
  `31e0694ff9c62706b6e2700e11f95a451f638f3201c49a78d60cc111e494ce51`). Os 457 arquivos de imagem,
  segmentação e README batem com o sha256 que a API publica para cada arquivo. O zip traz também
  uma pasta `.git` dos autores, que não é usada.
- Aparelhos: Siemens Ysio Max ou Axiom Luminos dRF. Período **não conferido**.

## Quem anotou

Três radiologistas segmentaram pulmões (rótulo 1, os dois juntos) e coração (rótulo 2) em cada
imagem; anotaram separadamente e depois discutiram juntos para uniformizar o processo. São
distribuídas as três máscaras por imagem (`{i}_{1,2,3}`).

## Seleção e regras do item

- População: as 114 imagens das partições `training` (65) e `testing` (49) dos autores, menos as
  três duplicatas exatas (`training-7`, `training-10` e `training-60`): 111 imagens.
- Referência primária: consenso por maioria de pixel (>= 2 dos 3 leitores) para cada rótulo; o
  pulmão é dividido nos dois maiores componentes 8-conexos (o de centroide de coluna menor é o
  direito). O ICT de referência sai do mesmo `cardiothoracic_ratio` do produto.
- Entrada do modelo: faixa de intensidade declarada como (mínimo, máximo) de cada imagem, porque
  as intensidades foram reamostradas pelos autores e não têm faixa representável conhecida;
  depois o pré-processamento do produto.
- Abstenção do produto conta no denominador e reprova (o protocolo 2026-11-v1 não tolera
  abstenção).
- Secundárias descritivas: ICT de cada leitor (teto humano) e Dice do coração contra o consenso.

## Controle de qualidade (só referência, 01/01/2027)

- 114 imagens de 512 x 512, todas com os rótulos 0, 1 e 2 nas três máscaras.
- Pulmão de consenso: 2 componentes em 102 imagens, 3 em 11 e 4 em 1; sempre exatamente 2
  componentes com >= 3% da imagem.
- ICT de referência calculável nas 114 imagens, pelo consenso e por cada leitor.
- Intensidade: mínimo entre 0 e cerca de 14 mil, máximo entre cerca de 20 mil e 65 mil.

## Linhagem

O PSPNet foi treinado no ChestX-Det, subconjunto renomeado do NIH ChestX-ray14. Nada indica que
as imagens deste conjunto venham do NIH: os aparelhos são Siemens, a instituição declarada fica em
Erbil (Curdistão iraquiano) e o artigo tem coautores poloneses. Mas o hospital não é declarado:
vazamento `none` pela linhagem declarada, sem conferência por imagem.

## Resultados medidos

`xrv-pspnet-chestxdet@mendeley-heart`, medido em 02/01/2027 a partir de um commit limpo. **Não elegível.** O registro é `evidence/measured/mendeley-heart/xrv-pspnet-chestxdet/cardiomegaly_ctr.json`. O produto se absteve em 1 das 111 imagens (testing-9: o pulmão toca a borda lateral, tórax cortado), e o protocolo 2026-11-v1 não tolera abstenção. Nas outras 110 imagens, o ICC(2,1) do ICT foi 0,829 [0,746; 0,892], com viés de Bland-Altman −0,026 (limites de concordância −0,095 e 0,042) e erro absoluto médio 0,031. Mesmo sem a abstenção, o limite inferior (0,746) ficaria abaixo da barra de 0,75. O viés negativo (ICT do modelo menor que o dos leitores) é compatível com a diferença de definição registrada antes de medir: a máscara de coração dos leitores sobe pelo mediastino superior. A medição é exploratória (sem id de paciente, procedência e ética não declaradas), então o trio `cxr.cardiomegaly` × `cardiomegaly_ctr` fica em D e não é refutado.
