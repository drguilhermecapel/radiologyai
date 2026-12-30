# Datasheet — PleThora (derrame pleural e cavidade torácica em TC do NSCLC-Radiomics)

> Escrito à mão a partir das páginas oficiais, dos arquivos baixados para o cache local
> (`/root/medai-cache/datasets/plethora/`, fora do git) e do código que os consome
> (`scripts/predict_ct_plethora.py`). Nenhum pixel nem máscara é versionado. O que não pôde ser
> conferido está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** da segmentação de derrame pleural do
`totalseg-pleural-pericard-effusion` (item `totalseg-pleural-pericard-effusion@plethora`,
desfecho `segmentation`, Dice médio por paciente contra a máscara do revisor primário). O item foi
escrito em 30/12/2026, antes de qualquer inferência nos 78 casos.

## Ressalvas principais

- **Sem negativos verificados.** Os 324 casos com `Effusion.Event = 0` foram triados por um
  estudante de medicina, sem revisão de radiologista. O PleThora sustenta só a segmentação; a
  especificidade da detecção não é avaliável aqui.
- **Teto de concordância perto da barra.** No CSV oficial, o Dice entre os revisores Rad3 e Rad4
  tem média de 0,867 e mediana de 0,930 nos 78 casos. A barra do protocolo é Dice médio ≥ 0,85.
- **Derrame mínimo sem regra prévia.** O artigo declara que não houve regra prévia sobre
  segmentar líquido em traço.
- **Resultado prévio conhecido.** Sexauer et al. 2022 (doi:10.1097/RLI.0000000000000869) relatam Dice mediano de 0,71 em 34 casos do PleThora com o modelo do artigo (ressalva registrada em `evidence/measured/plan.yaml`).
  Não está documentado se os pesos publicados do Dataset315 são esse mesmo modelo, que foi
  treinado em 224 TC; o pacote publicado tem 600.
- **Orientação.** O TCIA avisa que as máscaras estão em RPI e o DICOM em RAI. A inversão de eixos
  é fixada sem o modelo (ver abaixo).

## Fonte e licença

| Campo | Valor |
|---|---|
| Página | https://www.cancerimagingarchive.net/analysis-result/plethora/ (lida em 30/12/2026) |
| DOI do conjunto | 10.7937/tcia.2020.6c7y-gq39 |
| Artigo | Kiser KJ, et al. *PleThora: Pleural effusion and thoracic cavity segmentations in diseased lungs for benchmarking chest CT processing pipelines*. Med Phys 2020;47(11):5941-5952, doi:10.1002/mp.14424 (PMC7722027) |
| Licença das máscaras | CC BY 3.0 (página do TCIA) |
| TC de origem | coleção NSCLC-Radiomics (Maastro), doi:10.7937/K9/TCIA.2015.PF0M9REI, licença CC BY-NC 3.0 (campo `LicenseName` do NBIA). Uso só em pesquisa não comercial |

## Quem anotou

Segundo a página do TCIA, as máscaras de derrame foram delineadas por um estudante de medicina e
revisadas por um radiologista. O artigo diz que cada máscara de derrame foi revisada por ao menos
dois especialistas (quatro radiologistas e três radio-oncologistas no total), e um subconjunto por
três. A versão 2 do conjunto revisou e corrigiu as 78 máscaras primárias.

## O que o projeto baixou

| Item | Valor |
|---|---|
| `PleThora-Effusions-June-2020.zip` | 172 máscaras NIfTI de 78 pacientes (78 primeiro revisor, 78 segundo, 16 terceiro); sha256 `5dd07c327fb5723c5bbb48f2a02d7f365513d3ad136811fbe4def330ef2d7f6a` |
| `PleThora-Thoracic_Cavities-June-2020.zip` | 402 máscaras do revisor primário, 86 do secundário e 1 variante com conglomerado nodal; sha256 `6dfcb60e46c7b0ccf240bc5d13acb1c45c8d2f4922223f7b2fbd5e37acff2be0` |
| `Thoracic-and-Pleural-Effusion-Segmentations-April-2020.csv` | 422 linhas (78 com derrame, 324 sem, 20 sem valor); sha256 `e17eb7c206d4fd2c64131b3736c7c826e0489e8a2a1e257b42b5be71aed629fd` |
| TC | uma série `CT` por paciente baixada do NBIA (`getImage`), 9.404 cortes nos 78 casos; o sha256 de cada zip fica em `dicom/<paciente>/.medai-series.json` |

## Seleção e regras do item

Todos os 78 pacientes com `Effusion.Event = 1` que têm máscara no pacote de junho de 2020, sem
amostragem. A referência é a máscara `*_effusion_first_reviewer` (revisor primário do CSV: Rad4 em
77 casos, Rad3 em 1), com os dois lados juntos. Abstenção, erro ou predição vazia valem Dice 0.

Orientação: conversão fixa de RPI para o DICOM documentada pelo TCIA, com inversão só do eixo
ântero-posterior, igual em todos os casos. A regra escrita primeiro escolhia a inversão pela
fração de ar dentro da cavidade torácica e exigia unanimidade com margem ≥ 0,2. Ela falhou antes
de qualquer inferência: o tórax é quase simétrico entre esquerda e direita, e as margens ficaram
entre 0,07 e 0,2. Três critérios por caso, calculados só com a TC e as máscaras, também não
separaram as inversões com segurança: volumes por lado do CSV, contenção do derrame na cavidade e
densidade de líquido sob a máscara. Ficaram registrados três achados sobre a referência:

- os volumes de derrame do CSV (abril de 2020) não batem com as máscaras corrigidas de junho de
  2020 em vários dos primeiros casos;
- em alguns casos a máscara de derrame cai em boa parte fora da cavidade torácica do mesmo
  paciente;
- no controle de qualidade da conversão fixa, a mediana é de 0,88 dos voxels da referência entre
  −100 e 100 HU. Em 4 casos (LUNG1-013, LUNG1-117, LUNG1-195, LUNG1-253) outra inversão casa melhor
  com a TC.

Os casos ficam na conta; um desalinhamento residual só pode baixar o Dice.

O carregador do produto recusa a série do LUNG1-095 por espaçamento irregular entre cortes (1 a
3 mm). O caso conta como abstenção, com Dice 0.

## Resultado (30/12/2026)

Reprovado. O registro é `evidence/measured/plethora/totalseg-pleural-pericard-effusion/pleural_effusion.json`: Dice médio de 0,402 [0,339; 0,463], mediana 0,375, nos 78 pacientes. A barra é 0,85. Seis predições vazias e a TC recusada do LUNG1-095 contam como 0, conforme a regra pré-especificada. O item refuta `ct.pleural_effusion`, que fica em D.

As análises abaixo são descritivas e não foram pré-especificadas:

- O Dice cresce com o tamanho do derrame: mediana de 0,14, 0,37 e 0,72 por tercil de volume da referência, calculada do parquet cujo sha256 está em `evidence/measured/plethora/totalseg-pleural-pericard-effusion/pleural_effusion.json`. Isso confirma que a orientação fixa está certa, já que um eixo trocado zeraria também os derrames grandes.
- Contra o segundo revisor, o Dice médio fica em 0,399. Entre os dois revisores, a média é 0,88. Mesmo parquet de `evidence/measured/plethora/totalseg-pleural-pericard-effusion/pleural_effusion.json`.
- O tercil de derrames maiores fica perto da mediana de 0,71 descrita por Sexauer et al. em 34 casos do mesmo conjunto (ver `evidence/measured/plan.yaml`). A queda na amostra completa vem dos derrames pequenos, que a referência inclui sem limite de volume.

## Linhagem

O treino do Dataset315 foi publicado em 2026 (Zenodo 20272295, CC BY 4.0, 600 casos em nnU-Net v2
com identificadores aleatórios). Os casos foram reamostrados a 1,5 mm isotrópico e recortados no
tórax, e não há origem por caso. O artigo de Sexauer et al. usa o PleThora só como teste externo.
Antes de o item virar `measure`, `predict_ct_plethora.py lineage` compara cada uma das 78 TC com as
600 imagens de treino. A comparação usa projeções coronal e sagital da TC a 1,5 mm, depois de um
filtro passa-alta, com busca de translação. Conta como sobreposição uma correlação normalizada
≥ 0,6 nas duas projeções. Cada caso tem um controle positivo: a mesma TC reamostrada por outro
caminho e recortada, que precisa passar do limiar.

O critério escrito primeiro usava projeções sem filtro e limiar de 0,9. Ele foi trocado em
30/12/2026, sem saída do modelo examinada, porque não discriminava: a silhueta do tórax fazia
quaisquer duas TCs correlacionarem acima de 0,9, e o mesmo caso de treino casava com pacientes
diferentes. Com o passa-alta, pacientes diferentes ficaram entre 0,09 e 0,34 e os controles
positivos testados entre 0,94 e 0,96.

Resultado: nenhuma correspondência nas 77 TCs conferidas, com maior correlação de 0,38. Os 77
controles positivos passaram do limiar, o menor com 0,89. O LUNG1-095 não foi conferido, porque o
carregador recusa a TC, e já conta como Dice 0.

Qualquer
correspondência torna o vazamento conhecido. O treino da rede de recorte (`totalsegmentator-ct`)
não é conferido por imagem.

## Domínio

TC de planejamento de radioterapia de pacientes com câncer de pulmão não pequenas células.
Cortes de 3 mm e matriz de 512 × 512; uso de contraste não conferido por caso. Pelo NBIA, 53
séries vêm de equipamentos Siemens (Biograph 40, Sensation 16 e Sensation Open) e 25 trazem
"CMS, Inc. XiO" como fabricante, que é o sistema de planejamento e não o tomógrafo. O modelo foi desenvolvido em kernel de partes moles e cortes finos. O CSV não traz
sexo nem idade, então os subgrupos por sexo e idade não são avaliáveis.
