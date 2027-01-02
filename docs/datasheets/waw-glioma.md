# Datasheet — WAW-Glioma (RM de crânio, glioma difuso, Varsóvia)

> Escrito à mão a partir do registro e da API pública do Zenodo, dos arquivos de validação técnica e
> de código do próprio registro e de um controle de qualidade só da referência (nenhum modelo
> carregado, nenhuma predição, nenhuma imagem baixada). O que não pôde ser conferido está marcado
> **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** das sub-regiões de glioma do `monai-brats` (bundle MONAI
`brats_mri_segmentation`): itens `monai-brats@waw-glioma#WT`, `#TC` e `#ET`, desfecho
`segmentation`, Dice por paciente contra a máscara de referência, barra Dice médio ≥ 0,85 em cada
sub-região. Escrito em 02/01/2027, antes de qualquer predição no WAW-Glioma. Depois do
pré-registro, no mesmo dia, o modelo passou a `available` (só pesquisa, sem rota no produto), com
o adaptador `mr_brats` e os pesos fixados pelo sha256. A execução real foi verificada só em volume
sintético. A predição roda pelo registro do produto (`scripts/predict_mr_waw_glioma.py`).

A saída é segmentação de um glioma **já conhecido**. Todo paciente do conjunto tem glioma, e uma
saída não vazia nunca é lida como "tumor presente". A detecção não é julgada.

## Ressalvas principais

- **Referência semiautomática da linhagem BraTS/FeTS.** As máscaras foram iniciadas em agosto de
  2025 por um nnU-Net pré-treinado do FL-PoST/FeTS 2.0. O identificador do modelo e o comando não
  foram guardados (`fets_run_manifest.csv`). Depois, as máscaras foram corrigidas à mão no
  ITK-SNAP e revistas por radiologista com experiência em neuro-oncologia. Um modelo treinado na
  mesma convenção pode sair favorecido, então o viés otimista é possível.
- **Convenção do núcleo tumoral.** No BraTS 2018, o rótulo 1 é necrose e núcleo não realçante
  (NCR/NET). No WAW, o `segment_1` aparece como "necrotic tumour core" no Zenodo e como
  "necrotic/non-enhancing core" no `fets_run_manifest.csv`. Os 26 gliomas só com anormalidade
  FLAIR não têm TC na referência. Um modelo treinado no BraTS 2018 pode chamar parte dessa área de
  TC. Nenhuma reclassificação é feita.
- **Vazamento por declaração.** Nenhuma das 19 instituições que cederam dados ao BraTS 2018 é
  polonesa. A lista está nos agradecimentos de Bakas et al. 2018 (arXiv:1811.02629). O BraTS 2018
  exige cadastro no CBICA, então não há conferência por imagem. As datas dos exames não foram
  publicadas.
- **T1 pós-contraste tardio.** O arquivo co-registrado usa o `t1c`, pós-contraste tardio. O T1
  precoce (`t1ce`) só existe no arquivo bruto e não entra.

## Fonte e licença

- "Multiparametric MRI, manual segmentations, radiomics and molecular profiles of diffuse gliomas",
  Bartnik, Węgrzyn, Maj et al., Medical University of Warsaw, Centre for Credible AI e Duke
  University. Editora declarada: Scientific Data. O DOI do artigo **não foi conferido**; o registro
  do Zenodo não o traz.
- Zenodo 22205631, versão 3 de 01/09/2026 (doi:10.5281/zenodo.22205631; conceito 15621811, que
  reúne as versões anteriores WAW-GliomAI 15621812 e WAW-Glioma 17522191, não usadas). Licença
  CC BY 4.0, acesso aberto por HTTPS, sem cadastro nem termo de uso.
- Arquivos usados, com md5 e tamanho da API do Zenodo conferidos depois do download:

| Arquivo | Bytes | md5 | Baixado |
|---|---:|---|---|
| `3_1_preop_masks.zip` | 1.982.029 | `cca9e9da6d7cc4a06e0c31bebb86b592` | sim |
| `2_1_preop_scans_coreg_meta.csv` | 200.644 | `39b5d0e2ff1a3f522f80ab4842fa511f` | sim |
| `1_0_clinical_molecular_data.csv` | 23.110 | `7dd4f66797b768853898e77de76cda44` | sim |
| `1_1_clinical_molecular_metadata_dictionary.csv` | 2.494 | `f1908b5913c2e3472ab9e24286a1a38d` | sim |
| `5_technical_validation.zip` | 2.519.332 | `d0294ed8767df6d51b9b52e15f21c1dd` | sim |
| `6_reproducibility_code.zip` | 3.963.900 | `4e9ac5cfa3dd569f72b48bead346bad0` | sim |
| `2_1_preop_scans_coreg.zip` | 3.164.137.716 | `0d24a3a2c76bc6fa9b5b6468679676b1` | **não** (só para a predição) |

- Não usados: os arquivos pós-operatórios, os brutos e as tabelas de radiômica.
- Cache: `/root/medai-cache/datasets/waw-glioma/zenodo-22205631/`, com as máscaras extraídas em
  `extracted/`. A referência por caso fica em
  `/root/medai-cache/eval-preds/monai-brats/waw-glioma/reference.json`, fora do git.

## Conteúdo

- 192 adultos com glioma difuso, graus 2 a 4 da OMS CNS5, de uma coorte da Europa Central. Há 156
  exames pré-operatórios e 161 pós-operatórios. O arquivo co-registrado pré-operatório e as
  máscaras pré-operatórias cobrem **152 exames, um por paciente**, todos com índice 0. O registro
  não explica por que os outros 4 exames pré-operatórios ficaram fora (**não conferido**).
- Imagens co-registradas: T1n, T1c, T2w e T2f em NIfTI float32, 240 x 240 x 155 voxels de 1 mm,
  afim diag(-1, -1, 1) com origem (0, 239, 0). É a grade do BraTS, produzida pelo fluxo
  FL-PoST/FeTS. As imagens estão sem crânio (SynthStrip, com as máscaras revistas à mão).
- Máscaras: um mapa de rótulos por exame na mesma grade (uint8 ou uint16): 1 núcleo necrótico, 2
  anormalidade FLAIR, 3 realce e 4 leito de ressecção.
- Aquisição (metadado do arquivo co-registrado, sequência t1c): 114 exames de 3 T, 33 de 1,5 T, 1
  de 0,38 T e 4 sem registro. São 112 exames num GE SIGNA Architect; os outros 36 com registro se
  distribuem entre 17 nomes de aparelho Siemens, GE, Philips e Hitachi.
- Tabela clínica dos 152 selecionados: 74 de grau 4, 34 de grau 3 e 44 de grau 2; 85 homens e 67
  mulheres; idade ao diagnóstico de 19 a 78 anos, mediana 47,5. Todos são adultos, como exige o
  manifesto.

## Quem anotou

O código de reprodutibilidade do registro descreve quatro etapas:

1. Remoção de crânio com SynthStrip, com as máscaras conferidas e corrigidas à mão.
2. Iniciação das máscaras de tumor pelo FL-PoST/FeTS 2.0, com a inferência padrão.
3. Correção manual no ITK-SNAP.
4. Revisão final por radiologista.

Os anotadores não são nomeados. A validação técnica traz 15 pares de leitores independentes no
pré-operatório. O teto por sub-região composta (WT, TC, ET) **não foi publicado**; por rótulo, os
autores publicam o resumo abaixo (`5_interobserver_reproducibility_summary.csv` do registro), que
fica transcrito no item WT de `evidence/measured/plan.yaml`:

| Rótulo | Pares avaliáveis | Dice mediano entre leitores |
|---|---:|---:|
| Núcleo necrótico (1) | 7 | 0,897 |
| Anormalidade FLAIR (2) | 15 | 0,981 |
| Realce (3) | 10 | 0,927 |

## Seleção e regras dos itens

- Um exame por paciente: o pré-operatório de menor índice com máscara. Na prática, o único de cada
  paciente. Um exame incompleto não é trocado por outro.
- Elegível: máscara e as quatro sequências presentes, mesma grade 240 x 240 x 155, mesma afim
  (tolerância 1e-3) e rótulos só entre 0 e 4.
- Sub-regiões pela convenção do BraTS: WT = 1 ∪ 2 ∪ 3, TC = 1 ∪ 3, ET = 3. O rótulo 4 fica fora das
  três.
- Predição: os três canais do bundle (0 TC, 1 WT, 2 ET), depois da sigmoide e do limiar 0,5 do
  próprio bundle, sem a conversão para mapa único do `inference.json`.
- População de cada item: pacientes com a sub-região ≥ 0,1 mL na referência. Sub-região sem voxel
  ou entre 0 e 0,1 mL fica fora do Dice e é só descritiva.
- Dice por paciente. Abstenção, erro, recusa do carregador ou predição vazia valem 0 e ficam no
  denominador. Os três itens são julgados em separado.
- Secundárias, sem julgamento: Dice por tercil de volume da sub-região, por intensidade de campo e
  por grau. Também se descreve o volume previsto de TC e ET nos pacientes sem essa sub-região na
  referência.
- Falha de bancada: a mesma regra do CRLM e do KiTS23, com refação isolada e análise conservadora.

## Controle de qualidade (só referência, 02/01/2027)

Rodado com `scripts/predict_mr_waw_glioma.py select` e `reference`, sem modelo e sem imagens:

- 152 pacientes e 152 elegíveis. Nenhuma divergência de grade ou afim entre a máscara e as quatro
  sequências (metadado do arquivo). Nenhum rótulo fora de 0 a 4.
- Conjuntos de rótulos: {1, 2, 3} em 81, {2, 3} em 42, {2} em 26 e {1, 2} em 3. Nenhum rótulo 4.

| Sub-região | ≥ 0,1 mL (população) | Sem voxel | Entre 0 e 0,1 mL | Limites de tercil (mL) |
|---|---:|---:|---:|---|
| WT | 152 | 0 | 0 | 42,128 e 103,362 |
| TC | 116 | 26 | 10 | 6,244 e 27,597 |
| ET | 112 | 29 | 11 | 4,755 e 20,324 |

- Volume mediano entre os casos com a sub-região: WT 65,6 mL, TC 12,1 mL, ET 8,6 mL.

## Linhagem e vazamento

- Treino do bundle: os 285 casos rotulados do BraTS 2018, com split próprio de 200, 42 e 43
  (`docs/README.md` do bundle, revisão a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4). Chave
  `brats-2018` na tabela de linhagem.
- BraTS 2018: 19 instituições contribuintes, listadas nos agradecimentos de Bakas 2018. Entre elas
  estão CBICA/UPenn, UAB, Heidelberg, Berna, Debrecen, MD Anderson, Washington University, Tata
  Memorial e as coleções TCGA-GBM e TCGA-LGG do TCIA. Nenhuma é polonesa.
- WAW-Glioma: Medical University of Warsaw, com segmentações iniciadas em 2025. Chave `waw-glioma`,
  sem derivação. `assess_leakage("waw-glioma", ["brats-2018"])` dá `none`.
- O modelo de iniciação das máscaras (FeTS 2.0) é da linhagem BraTS. Isso afeta a referência, não o
  treino do bundle, e entra como ressalva de viés, não como vazamento.

## Alternativas avaliadas e descartadas

| Conjunto | Motivo |
|---|---|
| UPENN-GBM (TCIA/IDC, CC BY 4.0) | 173 casos entraram no BraTS, e os do CBICA estão no treino de 2018 (vazamento conhecido, teto C). As máscaras oficiais só saem por Aspera. No IDC há apenas as máscaras de IA do AIMI (BAMF), com cerca de 10% corrigidas por radiologista |
| UCSF-PDGM (TCIA, CC BY 4.0) | 142 GB por Aspera; está no BraTS 2021 |
| BraTS-Africa (TCIA, CC BY 4.0) | Vazamento nenhum, mas o pacote de 1,6 GB só sai por Aspera. A porta de SSH do Aspera está bloqueada neste ambiente |
| RHUH-GBM | Aspera |
| LUMIERE (figshare) | Segmentações automáticas, sem correção especialista |
| MOTUM (G-Node) | 29 gliomas, abaixo do mínimo de 30 do protocolo; cortes de 5 mm; sem núcleo necrótico rotulado |
| EGD (Erasmus) | Exige termo de uso |
| BraTS 2021 e 2023 (Synapse) | Exige cadastro e inclui TCGA |

## Emenda de 02/01/2027: idade e modelo executável (antes de qualquer predição)

Escrita antes de baixar as imagens e antes de qualquer predição. O manifesto `monai-brats` passou a `available` com os pesos já fixados no plano (sha256 `860ccb3f…41a750ae`). O adaptador se abstém sem as quatro sequências, fora de 1 mm, com grades diferentes ou quando uma sequência não parece sem crânio, pelo mesmo critério do `lst-ai` (até 2500 mL e face caudal até 30 cm²). Esses limiares foram fixados no manifesto antes de qualquer contato com as imagens, e abstenção vale Dice 0.

O manifesto exige idade adulta, e NIfTI não traz idade. Sem esta emenda, todo caso se absteria por população não validada. A idade passa a vir da tabela clínica publicada (`1_0_clinical_molecular_data.csv`, coluna `age`). Os 152 elegíveis têm idade, e todos são adultos.

Contagem só da entrada, em 02/01/2027, com os portões do adaptador fixados antes e sem nenhuma inferência da rede: dos 152 elegíveis, 140 passam e 12 se abstêm por pré-condição de aquisição. Esses 12 valem Dice 0 em cada sub-região em que estão na população. Nenhum limiar muda depois desta contagem.

## Resultados medidos

Os três itens foram medidos em 02/01/2027 a partir de um commit limpo. Todos **reprovaram** contra a barra de Dice médio ≥ 0,85. Sem vazamento conhecido, a medição refuta os três trios do `monai-brats`. As 12 abstenções por pré-condição de aquisição, contadas só pela entrada antes da inferência, valem Dice 0 em cada sub-região em que o paciente está na população.

| Sub-região | Pacientes | Dice médio [IC 95%] | Mediana | Abstenções | Registro |
|---|---|---|---|---|---|
| WT | 152 | 0,814 [0,771; 0,857] | 0,935 | 12 | `evidence/measured/waw-glioma/monai-brats/WT.json` |
| TC | 116 | 0,690 [0,631; 0,751] | 0,886 | 9 | `evidence/measured/waw-glioma/monai-brats/TC.json` |
| ET | 112 | 0,763 [0,711; 0,811] | 0,899 | 9 | `evidence/measured/waw-glioma/monai-brats/ET.json` |

Análises secundárias pré-especificadas, sem julgamento (linhas de `evidence/measured/waw-glioma/monai-brats/WT.json`, `evidence/measured/waw-glioma/monai-brats/TC.json` e `evidence/measured/waw-glioma/monai-brats/ET.json`):

| Análise (`evidence/measured/waw-glioma/monai-brats/WT.json`) | WT | TC | ET |
|---|---|---|---|
| Dice médio só nos aplicáveis (descritivo, fora da regra; `evidence/measured/waw-glioma/monai-brats/WT.json`) | 0,884 (140) | 0,748 (107) | 0,830 (103) |
| Dice médio por tercil de volume, do menor ao maior (`evidence/measured/waw-glioma/monai-brats/WT.json`) | 0,773 / 0,873 / 0,798 | 0,572 / 0,711 / 0,788 | 0,705 / 0,810 / 0,776 |
| Dice médio a 3 T e a 1,5 T (`evidence/measured/waw-glioma/monai-brats/WT.json`) | 0,821 (114) / 0,803 (33) | 0,692 (79) / 0,685 (32) | 0,781 (76) / 0,727 (31) |
| Dice médio por grau OMS 2 / 3 / 4 (`evidence/measured/waw-glioma/monai-brats/WT.json`) | 0,745 (44) / 0,880 (34) / 0,826 (74) | 0,574 (19) / 0,554 (27) / 0,774 (70) | 0,693 (16) / 0,741 (26) / 0,787 (70) |
| Sem a sub-região na referência: aplicáveis com volume previsto ≥ 0,1 mL (`evidence/measured/waw-glioma/monai-brats/WT.json`) | — | 25 de 25 (mediana 11,8 mL) | 19 de 28 (mediana 0,19 mL) |

Leitura: o desempenho cai nos gliomas de grau 2 e 3 e nos volumes pequenos, e o modelo prevê núcleo tumoral em todos os gliomas aplicáveis sem núcleo na referência. Isso é compatível com treino no BraTS 2018, de maioria glioblastoma, mas é hipótese, não medido. Um exame a 0,38 T e quatro sem registro de campo ficam fora da tabela por campo.
