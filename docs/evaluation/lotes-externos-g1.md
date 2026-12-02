# Coortes candidatas à expansão do G1

Avaliação de fontes públicas de 2 de dezembro de 2026. A [cobertura calculada](cobertura-g1.md)
mostra os pares e as coortes já declarados. A independência de cada candidato depende do confronto
com os dados de treino, seleção e validação do checkpoint exato.

| Modalidade e saída | Referência e condição para avaliar |
|---|---|
| RX · múltiplas saídas torácicas | VinDr-CXR cobre o maior número de condições abaixo de B entre os lotes declarados. CheXpert e MIMIC têm pares adicionais. Esses lotes exigem acesso formal. A decisão de opacidade continua suspensa até o desempate. [Ordem dos lotes](cobertura-g1.md) · [Acesso](../access/README.md) |
| Mamografia · malignidade e densidade | O CDD-CESM cobre quatro pares declarados em duas condições. Usar o pacote oficial TCIA e somente imagens de baixa energia. Preservar os lados e as referências próprias de cada desfecho. A população é diagnóstica. [Datasheet](../datasheets/cdd-cesm.md) |
| TC · `pleural_effusion` | PleThora tem máscaras de derrame pleural revisadas por radiologista e TC pareada da coorte NSCLC-Radiomics. Verificar a atribuição de presença ou ausência, o pareamento das séries e a afim. Conferir a linhagem com os 600 exames publicados para a tarefa `pleural_pericard_effusion`, incluindo a rede de recorte. A saída pericárdica requer outra referência. [PleThora](https://www.cancerimagingarchive.net/analysis-result/plethora/) · [Treino publicado](https://zenodo.org/records/20272295) |
| TC · `lung_nodule`, `liver_lesion` e `liver_tumor` | LNDb tem 294 exames de um centro português com anotações de radiologistas, sob licença não comercial. Cotejar o split anotado com o treino do checkpoint. Colorectal-Liver-Metastases tem TC portal, histologia e máscaras por lesão de 197 pacientes operados. É candidata a avaliar a segmentação das duas saídas hepáticas no mesmo lote. Especificidade e outros tipos de lesão exigem outra amostra. [LNDb v4](https://zenodo.org/records/8348419) · [Coleção de metástases](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/) |
| Ultrassom · `breast_lesion_malignant` | BUS-BRA e BrEaST-Lesions-USG já forneceram medições com caixas derivadas das máscaras. Uma medição independente requer novas caixas de leitores cegos à referência e verificação de sobreposição com o pré-treino BiomedCLIP. Agrupar por paciente, estratificar biópsia e seguimento e esclarecer os termos dos pesos e do treino BUSI antes de ampliar a indicação. [BUS-BRA](../datasheets/bus-bra.md) · [BrEaST](../datasheets/breast-lesions-usg.md) · [BUSI](../datasheets/busi.md) |
| Ultrassom · `liver_steatosis` | A coorte saudita usa graus de esteatose vinculados a biópsia e vem de centros distintos do estudo Byra. O arquivo público omite identificadores de pacientes. Obter identificadores codificados ou uma partição por paciente antes da pré-especificação. A saída de malignidade hepática ainda precisa de confirmação por caso e região marcada sem acesso à referência. [Coorte saudita](https://pmc.ncbi.nlm.nih.gov/articles/PMC11774810/) · [Treino Byra](../datasheets/byra-fatty-liver.md) |
| RM · `ET`, `TC`, `WT` e `lesion` | Para glioma, o bundle MONAI foi treinado no BraTS 2018. Verificar uma partição posterior de exames pré-tratamento, caso a caso, com as quatro sequências e máscaras equivalentes. MSSEG-1, Ljubljana e ISBI 2015 constam na avaliação dos autores do LST-AI. O MSSEG-II rotula lesões novas, enquanto o desfecho proposto exige máscaras de carga lesional total. Os dois modelos ainda exigem adaptador, pesos verificados e validação do pré-processamento. [Bundle MONAI](https://huggingface.co/MONAI/brats_mri_segmentation) · [LST-AI](https://pmc.ncbi.nlm.nih.gov/articles/PMC11088188/) · [MSSEG-II](https://github.com/Inria-Empenn/lesion-segmentation-challenge-miccai21/blob/master/DATASET.md) |
| Ecocardiografia · `lv_ef` e estenose aórtica | A extensão MIMIC-IV-ECHO A4C oferece cine DICOM e referência volumétrica sob acesso credenciado. Verificar espaçamento, idade, linhagem e adequação da referência ao Simpson monoplanar. Caixas e quadros ED/ES devem vir de leitores cegos à referência. EchoNet-Dynamic distribui 112 × 112 pixels, abaixo do mínimo no manifesto atual. TMED-2 tem diagnóstico de estenose aórtica em 599 estudos, com imagens estáticas e sem Doppler. Ainda falta uma saída de modelo adequada à sua entrada. [PhysioNet](https://doi.org/10.13026/713s-z339) · [EchoNet-Dynamic](https://echonet.github.io/dynamic/) · [TMED-2](https://tmed.cs.tufts.edu/tmed_v2.html) |

Antes da primeira inferência de cada novo par, fixar no plano os hashes, as condições de
aquisição, a unidade de análise, as exclusões, os mínimos de suporte, os pontos de operação,
a análise e as permissões de publicação. Um lote pode cobrir vários pares, com vereditos e
intervalos calculados por condição.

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
