# Datasheet — CDD-CESM (Categorized Digital Database for Low energy and Subtracted CESM, TCIA)

> Escrito à mão em 2026-11-29 a partir da página oficial da coleção na TCIA, do artigo dos autores
> (Sci Data 2022, acesso aberto), da planilha `Radiology-manual-annotations.xlsx` baixada da TCIA e
> lida por `scripts/predict_mg_cddcesm.py`, e do pacote Aspera listado (não baixado). Na elaboração inicial,
> nenhum pixel foi baixado. As imagens permanecem fora do Git. O que não pôde ser conferido está marcado **não conferido**.

## Uso no projeto

Avaliação externa pré-especificada (quatro itens `measure` em `evidence/measured/plan.yaml`):

| Item | Desfecho | Observação |
|---|---|---|
| `mammoscreen@cdd-cesm#cancer` | mama maligna vs benigna/normal | primário |
| `mammoscreen@cdd-cesm#malignant_vs_benign` | mama maligna vs benigna (normais fora) | comparável ao CMMD |
| `mammoscreen@cdd-cesm#dense` | densa (ACR C/D) vs não densa (A/B) | cabeça de densidade do mammoscreen (rota principal) |
| `monai-breast-density@cdd-cesm#dense` | idem, só CC | modelo só de pesquisa: **limitado a D** |

Só as imagens de **baixa energia** (`*_DM_*`) entram; as subtraídas (`*_CM_*`) não são mamografia
convencional e nenhum modelo do catálogo as aceita.

## Resultado da reconciliação

O [ledger](../../evidence/measured/ledger.yaml) incorporou os quatro registros agregados
do protocolo 2026-11-v1. O algoritmo Mammoscreen atingiu o critério para densidade binária
(AUROC 0,856 em 208 mamas, `evidence/measured/cdd-cesm/mammoscreen/density.json`). Os dois desfechos de malignidade foram reprovados.
A medição de densidade do MONAI passou no protocolo e permanece restrita à pesquisa.
Os [resultados e intervalos](../../HONEST_STATUS.md) refletem a população diagnóstica
e as imagens de baixa energia. Não houve repetição da inferência na reconciliação.

## Histórico de acesso no ambiente inicial

As imagens só são distribuídas pela TCIA como pacote IBM Aspera Faspex (link público na página da
coleção). A API do Faspex responde por HTTPS (o pacote foi listado com `ascli` 4.30.0:
`CDD-CESM.sums` e as pastas `Low energy images of CDD-CESM` e `Subtracted images of CDD-CESM`), mas a
transferência usa FASP na porta 33001 (TCP para o controle, UDP para os dados) e o `ascp` falha com
"Failed to open TCP connection for SSH": o ambiente de execução só tem saída HTTPS por proxy. A
especificação de transferência do servidor não oferece gateway HTTP nem WebSocket. O repositório
auxiliar dos autores (github.com/omar-mohamed/CDD-CESM-Dataset) só aponta de volta para a TCIA.
Espelhos de terceiros (Kaggle etc.) não são usados.

Em 2 de dezembro de 2026, o arquivo de anotações foi recuperado pela página oficial
arquivada da TCIA. O SHA-256 coincidiu com o registrado abaixo. A seleção pré-especificada
reproduziu 401 mamas de 234 pacientes, com 125 referências benignas, 136 malignas e 140 normais.
A seleção usa somente incidências de baixa energia. O cliente portátil oficial IBM Aspera 4.30.0
listou a pasta de baixa energia e o arquivo de checksums da TCIA. Na máquina de trabalho,
o `ascp` registrou falha de conexão TCP para SSH. Dois executores efêmeros do GitHub
também expiraram ao tentar receber o arquivo de checksums. Nenhuma imagem foi processada nessas tentativas.
[Execução no GitHub Actions](https://github.com/drguilhermecapel/radiologyai/actions/runs/46945771211) · [Página de acesso da TCIA](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=109379611)

## Fonte e licença

| Campo | Valor |
|---|---|
| Fonte | TCIA, https://www.cancerimagingarchive.net/collection/cdd-cesm/ ; DOI 10.7937/29kw-ae92 (versão 1, atualizada 2021/12/31 segundo a página) |
| Citação do dado | Khaled R., Helal M., Alfarghaly O., Mokhtar O., Elkorany A., El Kassas H., Fahmy A. *Categorized Digital Database for Low energy and Subtracted Contrast Enhanced Spectral Mammography images* [Dataset]. (2021) The Cancer Imaging Archive. DOI 10.7937/29kw-ae92 |
| Artigo | Khaled R. et al. *Categorized contrast enhanced mammography dataset for diagnostic and artificial intelligence research*. Sci Data 9 (2022). DOI 10.1038/s41597-022-01238-0 |
| Licença | CC BY 4.0 (tabela de acesso da página da TCIA, para imagens, laudos, segmentações e planilha) + *TCIA Data Usage Policy*; uso comercial permitido com atribuição. Arquivo de licença dentro do pacote: **não conferido** (pacote não baixado) |
| Origem | National Cancer Institute, Universidade do Cairo, Egito; jan/2019 a fev/2021 (artigo) |
| Pacientes | 326 mulheres de 18 a 90 anos, com aprovação do comitê de ética e consentimento (artigo) |
| Equipamentos | GE Healthcare Senographe DS e Hologic Selenia Dimensions (artigo); a planilha só traz `Machine` 1/2 (DM: 940 imagens máquina 1, 63 máquina 2) — qual código é qual fabricante: **não conferido** |
| Imagens | 2.006 JPEG (1.003 baixa energia + 1.003 subtraídas), média 2355 x 1315 pixels; exportadas do DICOM "losslessly" para JPEG pelo RadiAnt; ~30% recortadas à mão para tirar bordas (artigo). Janela/VOI usada na exportação e profundidade de bits: **não conferidas** |
| Tamanho | baixa energia 0,64 GB, subtraídas 0,82 GB, pacote 1,49 GB (página) |
| Nome dos arquivos | `{paciente}_{lado}_{tipo}_{incidência}`, ex. `P1_L_CM_MLO` (artigo) |

## Planilha baixada

`Radiology-manual-annotations.xlsx` (link direto da página, 244.539 bytes, sha256
`9feef3e38a2b826b3bd75fe85b991f65c21b10e4c3d043b13041c4ef69105345`), abas `all`,
`mass_description`, `distortion`, `postoperative`, `postneoajuvant chemotherapy`, `asymmetry`,
`calcifications`, `mass enhancement_description`, `nonmass enhancement_description`. Contagens
(aba `all`, lidas pelo leitor do script):

| Item | Valor |
|---|---|
| Linhas | 2.006 (DM 1.003, CESM 1.003) |
| Classe por imagem DM | Normal 341, Benign 331, Malignant 331 |
| Incidência DM | MLO 503, CC 500; lado L 510, R 493 |
| Mamas com imagem DM | 566 de 326 pacientes (240 pacientes com as duas mamas, 86 com uma) |
| Incidências por mama | CC+MLO 433, só MLO 66, só CC 65, CC+2 MLO 2 (`P99_L_DM_MLO_2`, `P281_L_DM_MLO2`) |
| Densidade ACR (DM) | C 515, B 329, D 70, A 8, ausente (`_`) 81 imagens |
| Idade | presente para as 326 pacientes |
| Abas de exclusão | `postoperative` 159 linhas (44 pacientes); `postneoajuvant chemotherapy` 8 linhas (3 pacientes) |

Não há conflito entre o nome do arquivo e as colunas `Patient_ID`/`Side`/`View`. Em 5 mamas as
incidências DM têm classes diferentes (achado visível numa só incidência); a regra pré-especificada
usa a classe mais grave da mama.

## Padrão de referência

Coluna `Pathology Classification/ Follow up`. Segundo o artigo, "pathological results are the
gold-standard reference for radiologically-suspicious or malignant-looking lesions, and follow-up is
the gold standard for benign-looking lesions". Para mamas `Normal` o artigo não descreve
seguimento (**não conferido**). Por isso o plano declara `reference_standard: other`.
Densidade: coluna `Breast density (ACR)`, anotada por "expert radiologists" segundo o léxico ACR
BI-RADS 2013 (artigo); número de leitores e adjudicação **não conferidos**. Laudos completos
(DOCX, "written by an ensemble of radiologists") existem na página e não foram usados.

## Seleção pré-especificada (resumo; regras completas no script e no plano)

Mama = (`Patient_ID`, `Side`) com exatamente uma CC e uma MLO de baixa energia de nome canônico,
fora das abas `postoperative`/`postneoajuvant chemotherapy`, idade >= 18. Resultado (só padrão de
referência; nenhuma predição existe):

| Item | Valor |
|---|---|
| Mamas elegíveis | 401 de 234 pacientes (excluídas: 131 sem as duas incidências, 34 pós-operatórias ou pós-neoadjuvantes) |
| Classe | maligna 136, benigna 125, normal 140 |
| Pacientes | com mama maligna 132; com mama não maligna 219; com mama benigna 110 |
| Densidade | A 4, B 144, C 218, D 34, ausente 1 → densa 252 / não densa 148 mamas (146 / 88 pacientes) |
| Idade | 18 a 90, mediana 50 (por paciente) |

## Entrada dos modelos

JPEG não tem cabeçalho DICOM: o adaptador recebe raster 8 bits (o uso do cartão do mammoscreen,
`cv2.imread` em tons de cinza; o bundle MONAI também usa JPEG 8 bits) com modalidade MG, lado,
incidência, idade e sexo passados pelo script. Lateralidade e incidência vêm do nome do arquivo
(convenção do artigo) conferido contra a planilha — nunca do pixel (REQ-141/REQ-194 tratam de tags
DICOM, ausentes aqui). Polaridade assumida MONOCHROME2.

## Vieses e limitações

- População **diagnóstica** e enriquecida (CESM é exame de resolução de problema; ~1/3 das mamas
  malignas): não mede rastreamento; VPP/VPN não generalizam.
- Baixa energia da CESM (26-31 kVp, após contraste iodado) parece mamografia digital e o artigo cita
  estudos de não inferioridade, mas não é idêntica à FFDM de rastreamento em que o mammoscreen foi
  treinado.
- Um centro no Egito, dois fabricantes; exportação JPEG e recorte manual dos autores.
- Indicação clínica individual de cada exame: **não conferida**.

## Modelos treinados nele

Nenhum manifesto declara `cdd-cesm` em `training_data`. Chave registrada em
`radiologyai.evidence.leakage.DATASETS` sem linhagem derivada; vazamento esperado `none` para
`mammoscreen` (treino `cbis-ddsm`, `rsna-screening-mammo`; `mammo-crop` só `rsna-screening-mammo`)
e para `monai-breast-density` (`mayo-clinic-breast-density`).

## Des-identificação e governança

Distribuído já des-identificado pela TCIA (o artigo diz que nome, ID, data do estudo e série foram
removidos). Nenhuma imagem, planilha ou predição por mama é versionada; ficam em `$MEDAI_CACHE`.
