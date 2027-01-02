# Coortes candidatas à expansão do G1

Avaliação de fontes públicas de 2 de dezembro de 2026. A [cobertura calculada](cobertura-g1.md)
mostra os pares e as coortes já declarados. A independência de cada candidato depende do confronto
com os dados de treino, seleção e validação do checkpoint exato.

| Modalidade e saída | Referência e condição para avaliar |
|---|---|
| RX · múltiplas saídas torácicas | VinDr-CXR cobre o maior número de condições abaixo de B entre os lotes declarados. CheXpert e MIMIC têm pares adicionais. Esses lotes exigem acesso formal. A decisão de opacidade continua suspensa até o desempate. [Ordem dos lotes](cobertura-g1.md) · [Acesso](../access/README.md) |
| Mamografia · malignidade e densidade | Os quatro pares do CDD-CESM foram medidos. A reprodução independente requer os arquivos originais. Usar o pacote oficial TCIA e somente imagens de baixa energia. Preservar os lados e as referências próprias de cada desfecho. A população é diagnóstica. [Datasheet](../datasheets/cdd-cesm.md) |
| RX · classificadores TorchXRayVision no Open-i | O Open-i (Indiana University, 4014 frontais, rótulos MeSH automáticos por substring) já mediu os seis densenet121-res224. Os dois classificadores restantes do catálogo foram pré-registrados em 02/01/2027, antes de qualquer predição deles: `xrv-resnet50-res512-all` (15 rótulos, entrada 512x512) e `xrv-densenet121-res224-rsna` (pneumonia e opacidade pulmonar). O treino declarado de ambos não inclui o Open-i (vazamento esperado `none`); os resultados dos seis já eram conhecidos. [Plano](../../evidence/measured/plan.yaml) · [Script](../../scripts/xrv_nih_evidence.py) |
| RX · índice cardiotorácico | O Heart Dataset (Mendeley Data, CC BY 4.0) tem 114 RX PA com pulmões e coração segmentados por três radiologistas. A concordância do ICT do `xrv-pspnet-chestxdet` foi pré-especificada em 01/01/2027 (`xrv-pspnet-chestxdet@mendeley-heart`) e medida em 02/01/2027: **não elegível** por 1 abstenção em 111 (tórax cortado); nas outras 110, ICC 0,829 [0,746; 0,892], limite inferior abaixo da barra de 0,75 (`evidence/measured/mendeley-heart/xrv-pspnet-chestxdet/cardiomegaly_ctr.json`). Procedência fraca e sem DICOM: só a concordância é julgada. JSRT com máscaras SCR é a alternativa clássica, mas exige o termo da JSRT. [Datasheet](../datasheets/mendeley-heart.md) |
| TC · volume esplênico | O AMOS 2022 (Zenodo, CC BY 4.0 no registro e CC-BY-SA 4.0 no `dataset.json`) tem 300 TC rotuladas de dois hospitais de Shenzhen. A concordância do volume esplênico do `ct-biomarkers` foi pré-especificada em 01/01/2027 (`ct-biomarkers@amos-ct#splenomegaly`; 290 TC elegíveis pela referência). Emenda de 02/01/2027, antes de qualquer predição: volume hepático na mesma passada (`ct-biomarkers@amos-ct#hepatomegaly`; 277 TC elegíveis, medida pura). A linhagem contra o TotalSegmentator v3 é conferida por imagem antes da medida. [Datasheet](../datasheets/amos-ct.md) |
| TC · atenuação hepática portal | O Colorectal-Liver-Metastases (TCIA, CC BY 4.0), já baixado para os itens de lesão hepática, tem 197 TC portais pré-operatórias do MSKCC com fígado e tumores segmentados por um radiologista ou fellow. A concordância da atenuação hepática em fase portal do `ct-biomarkers` foi pré-especificada em 02/01/2027, antes de qualquer predição desse modelo (`ct-biomarkers@crlm#steatosis_portal_venous`; 197 TC elegíveis pela referência). A referência é o HU médio do parênquima de referência (fígado menos tumores) erodido 5 mm. A fase portal vem da declaração do artigo de dados. A linhagem contra o TotalSegmentator v3 é conferida por imagem antes da medida. As outras medidas da mesma linha do roteiro não têm conjunto aberto utilizável: AVT sem licença, AortaSeg24 com termo de uso, VerSe sem kVp nem idade e nenhum escore manual aberto de enfisema. [Datasheet](../datasheets/crlm.md#atenuação-hepática-portal-do-ct-biomarkers) |
| RM · carga de lesão de substância branca | O MSLesSeg (figshare, CC BY 4.0) tem 75 pacientes de EM de Catânia, com T1w e FLAIR já no MNI152 e sem crânio e máscaras manuais validadas por dois seniores; as máscaras do teste estão no zip público. A concordância do volume de lesão do `lst-ai` foi pré-especificada em 02/01/2027 (`lst-ai@mslesseg#lesion`; só medida, sem limiar; 75 pacientes elegíveis pela referência, primeiro exame de cada um). O portão "sem crânio" do produto reprovava 67 dos 75 pela entrada (sinal na face inferior do volume); a emenda anatômica de 02/01/2027, antes de qualquer predição (face caudal com até 30 cm² de sinal, limiar fixado antes da recontagem), ainda reprova 44 dos 75, e o item reprova por abstenção. O modelo ainda está `planned`. [Datasheet](../datasheets/mslesseg.md) |
| RM · lesões hepáticas (`liver_lesions_mr`) | O OpenSwissHCC (Zenodo 21992461, CC BY 4.0, publicado pelos autores) tem 132 RM multiparamétricas de hepatopatas crônicos do CHUV (Lausanne). Dos 132, 63 têm CHC, com até 5 lesões por paciente delineadas em cada fase por um radiologista e revisadas por um especialista; os outros 69 não têm lesão segmentada. A segmentação do `totalseg-liver-lesions-mr` na fase arterial foi pré-especificada em 02/01/2027 (`totalseg-liver-lesions-mr@openswisshcc`). Pela referência, os 63 são elegíveis, com 136 lesões e volume mediano de 7,6 mL por paciente. A segunda leitura independente existe só para 5 pacientes. O vazamento é `none` pela documentação: o treino do Dataset589 é interno de Basileia. A conferência por imagem contra o treino publicado (Zenodo 20272347, 20,5 GB) é obrigatória antes de medir. O modelo ainda está `planned`. [Datasheet](../datasheets/openswisshcc.md) · [Outras fontes avaliadas](#lesões-hepáticas-em-rm-fontes-avaliadas) |
| TC · `pleural_effusion` | PleThora tem máscaras de derrame pleural revisadas por radiologista e TC pareada da coorte NSCLC-Radiomics. Verificar a atribuição de presença ou ausência, o pareamento das séries e a afim. Conferir a linhagem com os 600 exames publicados para a tarefa `pleural_pericard_effusion`, incluindo a rede de recorte. A saída pericárdica requer outra referência. Pré-especificado e medido em 30/12/2026 como segmentação (`totalseg-pleural-pericard-effusion@plethora`; sem negativos verificados, a detecção não é avaliável): reprovado, Dice médio 0,402 [0,339; 0,463] em 78 pacientes (`evidence/measured/plethora/totalseg-pleural-pericard-effusion/pleural_effusion.json`); [datasheet](../datasheets/plethora.md). [PleThora](https://www.cancerimagingarchive.net/analysis-result/plethora/) · [Treino publicado](https://zenodo.org/records/20272295) |
| TC · `lung_nodule`, `liver_lesion` e `liver_tumor` | LNDb tem 294 exames de um centro português com anotações de radiologistas, sob licença não comercial. A detecção de nódulo por paciente foi pré-especificada em 30/12/2026 (`totalseg-lung-nodules@lndb`, vazamento possível); [datasheet](../datasheets/lndb.md). A segmentação de cistos renais foi pré-especificada no KiTS23 (`totalseg-kidney-cysts@kits23`) e medida em 02/01/2027: reprovada com vazamento conhecido (Dice médio 0,425 [0,384; 0,467], `evidence/measured/kits23/totalseg-kidney-cysts/kidney_cyst.json`), sem refutar; [datasheet](../datasheets/kits23.md). Colorectal-Liver-Metastases tem TC portal, histologia e máscaras por lesão de 197 pacientes operados. É candidata a avaliar a segmentação das duas saídas hepáticas no mesmo lote. As segmentações de lesões do `totalseg-liver-lesions` e do `liver_tumor` do `totalseg-liver-vessels` foram pré-especificadas em 30/12/2026 (`totalseg-liver-lesions@crlm`, `totalseg-liver-vessels@crlm`); o segundo tem vazamento conhecido pelo MSD Task08. [Datasheet](../datasheets/crlm.md). Especificidade e outros tipos de lesão exigem outra amostra. [LNDb v4](https://zenodo.org/records/8348419) · [Coleção de metástases](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/) |
| Ultrassom · `breast_lesion_malignant` | BUS-BRA e BrEaST-Lesions-USG já forneceram medições com caixas derivadas das máscaras. Uma medição independente requer novas caixas de leitores cegos à referência e verificação de sobreposição com o pré-treino BiomedCLIP. Agrupar por paciente, estratificar biópsia e seguimento e esclarecer os termos dos pesos e do treino BUSI antes de ampliar a indicação. [BUS-BRA](../datasheets/bus-bra.md) · [BrEaST](../datasheets/breast-lesions-usg.md) · [BUSI](../datasheets/busi.md) |
| Ultrassom · `liver_steatosis` | A coorte saudita usa graus de esteatose vinculados a biópsia e vem de centros distintos do estudo Byra. O arquivo público omite identificadores de pacientes. Obter identificadores codificados ou uma partição por paciente antes da pré-especificação. A saída de malignidade hepática ainda precisa de confirmação por caso e região marcada sem acesso à referência. [Coorte saudita](https://pmc.ncbi.nlm.nih.gov/articles/PMC11774810/) · [Treino Byra](../datasheets/byra-fatty-liver.md) |
| RM · `ET`, `TC` e `WT` (glioma) | O WAW-Glioma (Zenodo 22205631 v3, CC BY 4.0, Medical University of Warsaw) tem 152 exames pré-operatórios com T1c, T1n, T2w e T2f já na grade do BraTS, sem crânio, e máscaras de quatro compartimentos iniciadas pelo FL-PoST/FeTS 2.0, corrigidas à mão e revistas por radiologista. As sub-regiões do `monai-brats` foram pré-especificadas em 02/01/2027, antes de qualquer predição (`monai-brats@waw-glioma#WT`, `#TC`, `#ET`; 152, 116 e 112 pacientes pela referência; Dice médio ≥ 0,85). Nenhuma das 19 instituições do BraTS 2018 é polonesa: vazamento nenhum por declaração, sem conferência por imagem. Medidos em 02/01/2027: **reprovados** nas três sub-regiões, com Dice médio WT 0,814 [0,771; 0,857], TC 0,690 [0,631; 0,751] e ET 0,763 [0,711; 0,811] (`evidence/measured/waw-glioma/monai-brats/WT.json`, `evidence/measured/waw-glioma/monai-brats/TC.json`, `evidence/measured/waw-glioma/monai-brats/ET.json`). Descartados: UPENN-GBM (173 casos no BraTS, com os do CBICA no treino de 2018; máscaras oficiais só por Aspera; no IDC só as máscaras de IA do AIMI), UCSF-PDGM (142 GB por Aspera), BraTS-Africa (pacote de 1,6 GB só por Aspera), RHUH-GBM (Aspera), LUMIERE (segmentação automática), MOTUM (29 gliomas, cortes de 5 mm, sem núcleo necrótico) e EGD (termo de uso). [Datasheet](../datasheets/waw-glioma.md) |
| RM · `lesion` | MSSEG-1, Ljubljana e ISBI 2015 constam na avaliação dos autores do LST-AI. O MSSEG-II rotula lesões novas, enquanto o desfecho proposto exige máscaras de carga lesional total. O `lst-ai` já tem adaptador e pesos verificados, mas ainda não teve execução real ponta a ponta; o `monai-brats` já tem adaptador e pesos fixados, com execução real verificada só em volume sintético. [Bundle MONAI](https://huggingface.co/MONAI/brats_mri_segmentation) · [LST-AI](https://pmc.ncbi.nlm.nih.gov/articles/PMC11088188/) · [MSSEG-II](https://github.com/Inria-Empenn/lesion-segmentation-challenge-miccai21/blob/master/DATASET.md) |
| Ecocardiografia · `lv_ef` e estenose aórtica | A extensão MIMIC-IV-ECHO A4C oferece cine DICOM e referência volumétrica sob acesso credenciado. Verificar espaçamento, idade, linhagem e adequação da referência ao Simpson monoplanar. Caixas e quadros ED/ES devem vir de leitores cegos à referência. EchoNet-Dynamic distribui 112 × 112 pixels, abaixo do mínimo no manifesto atual. TMED-2 tem diagnóstico de estenose aórtica em 599 estudos, com imagens estáticas e sem Doppler. Ainda falta uma saída de modelo adequada à sua entrada. [PhysioNet](https://doi.org/10.13026/713s-z339) · [EchoNet-Dynamic](https://echonet.github.io/dynamic/) · [TMED-2](https://tmed.cs.tufts.edu/tmed_v2.html) |

Antes da primeira inferência de cada novo par, fixar no plano os hashes, as condições de
aquisição, a unidade de análise, as exclusões, os mínimos de suporte, os pontos de operação,
a análise e as permissões de publicação. Um lote pode cobrir vários pares, com vereditos e
intervalos calculados por condição.

## Lesões hepáticas em RM: fontes avaliadas

Em 02/01/2027, antes de escolher a coorte do `liver_lesions_mr`, exigimos três coisas: download
aberto na fonte oficial, sem credenciamento nem espelho, e máscaras de lesão feitas por
especialista.

- **OpenSwissHCC** (Sci Data 2026, doi:10.1038/s41597-026-08506-3; Zenodo 21992461, CC BY 4.0):
  **escolhido**. Tem 63 pacientes com lesão segmentada, acima do mínimo de 30 do protocolo, e
  cada lesão tem máscara em cada fase.
- **LiverHccSeg** (Gross et al. 2023, doi:10.1016/j.dib.2023.109662; Zenodo 8179129, CC BY
  4.0): são RM multifásicas do TCGA-LIHC com CHC segmentado por dois leitores. O conjunto foi
  baixado e a referência contada, sem nenhum modelo: 17 pacientes, dos quais só 14 têm tumor
  segmentado. Isso fica abaixo do mínimo de 30 positivos, e o item sairia "não elegível". Ficou
  como alternativa.
- **ATLAS 2023** (RM de CHC em T1 com contraste): exige cadastro no desafio e tem licença CC
  BY-NC-SA. Fica fora pelo critério de download aberto.
- **LLD-MMRI**: tem só caixas delimitadoras, sem máscara, e o acesso é por solicitação.
- **CHAOS, AMOS-MRI, Duke Liver e CirrMRI600+**: segmentam o fígado, não as lesões. CHAOS e
  AMOS serviram de teste externo do próprio TotalSegmentator MRI.
- **WAW-TACE**: coorte de CHC de Varsóvia com segmentação, achada na busca. Modalidade,
  hospedagem e licença não foram conferidas.

## Desempate de opacidade pulmonar

Os itens `xrv-densenet121-res224-mimic_nb@chexpert-test#lung_opacity` e
`xrv-densenet121-res224-mimic_ch@chexpert-test#lung_opacity` já foram pré-especificados.
O teste oficial do CheXpert fornece referência por cinco radiologistas e é externo
ao treino desses dois modelos. Os itens do CheXpert para os modelos `chex` e `all`
têm sobreposição conhecida. A anotação de laudos do MIMIC pode complementar a análise
do modelo `chex`. Para decidir sobre a transferência dos modelos `chex` e `all`,
segue pendente uma coorte de imagens lidas e adjudicadas por radiologistas com a
mesma definição de opacidade e independente de cada treino. O rótulo do VinDr é
mais estreito. O nível A retrospectivo e a suspensão da decisão permanecem
registrados. [Plano](../../evidence/measured/plan.yaml) · [Suspensão](../../evidence/decision_holds.yaml)

## Ecocardiografia com o PanEcho

O titular publica o código sob AGPL-3.0 e os pesos v1.0 sob CC BY-NC-SA 4.0. O ativo
`panecho.pt` baixado do release v1.0 tem 505.054.604 bytes e SHA-256
`896a279d2e5d669dd762adb2077e948ec38087006d2b4001657b87a132e2da35`.
A revisão das tarefas e da licença é `836c46ef6bc4eace50b7dc36704ecef2d33affde`.
A tabela e os tensores do release contêm 40 chaves de saída. O artigo relata 39 tarefas.
A avaliação proposta é de pesquisa não comercial, em executor separado do pacote.
[Licenças](https://github.com/CarDS-Yale/PanEcho/blob/836c46ef6bc4eace50b7dc36704ecef2d33affde/LICENSES.md) · [Release](https://github.com/CarDS-Yale/PanEcho/releases/tag/v1.0) · [Tarefas](https://github.com/CarDS-Yale/PanEcho/blob/836c46ef6bc4eace50b7dc36704ecef2d33affde/content/tasks.md)

O teste técnico offline carregou todos os tensores em modo estrito nas classes originais
`FrameTransformer` e `MultiTaskModel`. Em um clipe sintético de 16 quadros de 224 × 224
pixels, as 40 saídas foram finitas e corresponderam às chaves da tabela. Para repetir,
inicializar a ConvNeXt Tiny sem pesos auxiliares, construir as tarefas a partir de
`content/tasks.md`, carregar o checkpoint verificado com `weights_only=True` e executar
em modo `eval`. A acurácia clínica ainda depende de imagens e referências da coorte.
[Resultado técnico](../../reports/reproduction/panecho-smoke.json)

O lote candidato é o subconjunto DICOM do MIMIC-IV-Echo 1.0.1 (7.228 exames de 4.572
pacientes). O BIDMC é uma origem diferente do treino declarado no Yale New Haven Health
System. Conferir as demais coortes dos autores e a sobreposição por paciente. A
PhysioNet exige acesso credenciado. A vinculação entre DICOM e medida estruturada
está publicada, com laudo quando disponível. A disponibilidade e o suporte das
referências abaixo precisam ser conferidos antes de registrar cada par no plano.
[Coorte e termos](https://physionet.org/content/mimic-iv-echo/1.0.1/) · [Artigo](https://doi.org/10.1001/jama.2025.8731)

| Condição do catálogo | Saída publicada | Referência a confirmar |
|---|---|---|
| `echo.reduced_lvef` | `EF`, `LVSystolicFunction` | FE de Simpson e grau sistólico. Fixar qual é o desfecho primário. |
| `echo.aortic_stenosis` | `AVStenosis`, `AVPkVel(m\|s)` | Grau integrado pelo cardiologista, com Doppler espectral. A primeira classe combina estenose leve e moderada. |
| `echo.aortic_regurgitation` | `AVRegurg` | Grau por Doppler e leitura integrada. Preservar o agrupamento "ausente ou traço". |
| `echo.mitral_regurgitation` | `MVRegurgitation` | Grau por Doppler e leitura integrada. |
| `echo.tricuspid_regurgitation` | `TVRegurgitation` | Grau por Doppler e leitura integrada. |
| `echo.mitral_stenosis` | `MVStenosis` | Leitura clínica com área valvar e gradiente médio. A saída agrupa os graus positivos. |
| `echo.pericardial_effusion` | `pericardial-effusion` | Leitura do derrame por grau. Verificar a definição de traço antes de construir os negativos. |
| `echo.rv_systolic_dysfunction` | `RVSystolicFunction`, `TAPSE`, `RVSVel` | Leitura integrada do VD. Comparar TAPSE e S’ com suas medidas próprias. |
| `echo.rv_dilation` | `RVSize`, `RVIDd` | Grau e dimensão diastólica do VD na aquisição prevista. |
| `echo.la_dilation` | `LASize`, `LAVol` | Volume indexado e grau do AE. Confirmar unidade e área de superfície corporal. |
| `echo.ra_dilation` | `RASize`, `RADimensionM-L(cm)` | Grau do AD e dimensão no plano correspondente. |
| `echo.bicuspid_aortic_valve` | `AVStructure` | Morfologia valvar confirmada, com resolução de discordâncias. |
| `echo.aortic_root_dilation` | `AORoot` em cm | Medida por local anatômico e regra de dilatação apropriada à aquisição e à indexação. |
| `echo.diastolic_dysfunction` | `LVDiastolicFunction`, `E\|EAvg` | Grau diastólico do laudo. A saída reúne grau leve e indeterminado. |
| `echo.elevated_pa_pressure` | `RVSP` como medida candidata | Pressão estimada com Doppler. Conversão em desfecho depende da ausência de obstrução da via de saída do VD e de referência adequada. |
| `echo.mitral_annular_calcification` | Saída direta a identificar | Leitura morfológica do anel mitral. |
| `echo.dilated_ivc` | Saída direta a identificar | Diâmetro e aquisição respiratória da VCI. `RAP-8-or-higher` mede outra grandeza. |

A pré-especificação deve fixar seleção de clipes, agrupamento por exame e paciente,
atribuição de rótulos indeterminados, mínimos de suporte e análise por condição.
Integrar os arquivos de pesos conferidos em ambiente offline e carregar somente tensores.
O carregador demonstrativo do titular consulta uma tabela em pickle remoto. A tabela de
tarefas em texto fornece o esquema local para conferir as saídas.
