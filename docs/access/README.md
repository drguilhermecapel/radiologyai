# Acesso a datasets credenciados — guia passo a passo

Este guia é o **pacote de credenciamento**: o que o responsável precisa fazer, em seu
próprio nome, para que o projeto possa medir os modelos em VinDr-CXR, MIMIC-CXR-JPG,
CheXpert (validação e teste) e RSNA (Pneumonia e Screening Mammography), e os comandos
exatos para rodar depois. As medições já estão **pré-especificadas** em
`evidence/measured/plan.yaml` com `status: pending` (312 dos 339; os outros 27 medem o modelo próprio em dado aberto; lista no
[HONEST_STATUS](../../HONEST_STATUS.md)) — escritas antes de qualquer acesso ao dado.

Por que importa: a primeira linha de base mediu AUROC 0,664 (`artifacts/eval/xrv-densenet121-pc__20260912T215742Z/metrics.json`)
contra rótulos minerados por NLP; fibrose saiu em 0,448 com IC95 excluindo 0,5 (mesmo `artifacts/eval/`), o que sugere
discordância de definição entre datasets, não erro do modelo. Só conjunto adjudicado por
radiologista resolve essa ambiguidade.

**Legenda de verificação.** Tudo marcado como *conferido* foi lido na página oficial em
2026-11-28, salvo data indicada expressamente (RSNA Pneumonia: revisão de 2026-12-16).
O que está marcado **não conferido** não pôde ser lido (página dinâmica, PDF
ilegível, acesso restrito) e deve ser confirmado pelo responsável na hora.

---

## 0. Regras que valem para todos

1. **O acesso é pessoal e intransferível.** Conta, treinamento, referência e aceite dos
   termos são do responsável. Ninguém — pessoa ou agente de IA — pode obter o acesso por
   ele, e nenhum espelho não oficial (Kaggle Datasets de terceiros, Google Drive, torrents,
   Hugging Face de terceiros) é usado. Os scripts só chamam a ferramenta oficial de cada fonte.
2. **Credencial nunca vai para arquivo nem para o repositório.** Senha da PhysioNet: digitada
   no prompt do `wget --ask-password`. Link pessoal da Stanford AIMI: variável de ambiente
   na sessão (`CHEXPERT_SAS_URL`), mascarado nos logs. Kaggle: a própria CLI lê
   `~/.kaggle/kaggle.json`; os scripts não o leem.
3. **Nenhum pixel e nenhuma tabela por imagem entra no repositório.** Os dados ficam em
   `$MEDAI_CACHE/datasets/<nome>/`; `predictions.parquet` e `evidence.parquet` (ids de
   imagem + rótulo por imagem são dado derivado do conjunto) ficam em
   `$MEDAI_CACHE/eval-preds/` e **não são commitados**. O que entra no repositório é o
   registro medido (`evidence/measured/<dataset>/<modelo>/<rótulo>.json`), que só tem
   agregados (métricas, IC, contagens, sha256 do arquivo de predições) — conferido nos
   registros existentes: nenhum id de imagem ou paciente.
4. **Rode download e inferência na sua máquina** (ou num servidor sob seu controle), não numa
   sessão de agente em nuvem. A PhysioNet orienta explicitamente a não enviar dado
   credenciado a serviços de terceiros, incluindo APIs de LLM, salvo retenção zero
   verificada ([política de uso de LLM](https://physionet.org/news/post/llm-responsible-use),
   conferido). Não cole conteúdo dos CSVs em chat.
5. **O que cada termo diz sobre redistribuição** (detalhe por dataset nas seções abaixo):

| Termo | Redistribuir o dado | Dado derivado por imagem | Conferido? |
|---|---|---|---|
| PhysioNet Credentialed Health Data Use Agreement 1.5.0 (VinDr-CXR, MIMIC-CXR-JPG) | proibido ("I will not share access to PhysioNet restricted data with anyone else") | o DUA **não tem cláusula** sobre dado derivado; tratamos ids + rótulos por imagem como dado restrito (não commitar) | texto do DUA conferido |
| Stanford University Research Use Agreement (CheXpert) | proibido segundo fonte secundária (artigo do CheXpert Plus); uso só em pesquisa, não comercial | não commitar | **não conferido** (página dinâmica) |
| RSNA Pneumonia Detection Challenge — Stage 2 (Kaggle) | condições específicas da competição + atribuição RSNA/Shih 2019 e NIH/Wang 2017; não presumir que o PDF da RSNA licencia redistribuição do split Kaggle | não compartilhar nem commitar (política do projeto) | PDF RSNA e trecho público indexado das regras Kaggle conferidos em 2026-12-16; texto integral e acesso da conta **a confirmar pelo titular antes do download** |
| RSNA Screening Mammography (licença do dado) | proibido ("You may not share or redistribute a copy of any portion or all of the data in any form"); só não comercial | não commitar | conferido no AWS Open Data Registry; regras do Kaggle **não conferidas** |

6. **DUA da PhysioNet, cláusula 9:** se publicar resultados, o código que os produziu deve ir
   para repositório aberto à comunidade — este repositório e os scripts abaixo cumprem isso.

### Resumo por dataset

| Dataset | Onde | Exige | Prazo típico | Padrão de referência no plano | Itens pendentes |
|---|---|---|---|---|---|
| VinDr-CXR 1.0.0 (teste) | PhysioNet | credenciamento + CITI + DUA | 1–2 semanas após o pedido (FAQ PhysioNet, conferido) | `radiologist_adjudicated` (consenso de 5) | `*@vindr-cxr-test#*` (58) |
| MIMIC-CXR-JPG 2.1.0 (teste) | PhysioNet | idem | idem (mesma credencial) | `report_nlp` (CheXpert labeler) | `*@mimic-cxr-jpg-test#*` (59) |
| MIMIC-CXR-JPG (laudos anotados) | PhysioNet | idem | idem | `other` (1 radiologista anotou o laudo) | `*@mimic-cxr-jpg-test-radiologist#*` (59) |
| CheXpert validação | Stanford AIMI | conta + Research Use Agreement | **não conferido** | `radiologist_adjudicated` (3 radiologistas) | `*@chexpert-valid#*` (59) |
| CheXpert teste | Stanford AIMI + GitHub dos autores | idem | **não conferido** | `radiologist_adjudicated` (maioria de 5) | `*@chexpert-test#*` (59) |
| RSNA Pneumonia (treino Stage 2) | exclusivamente competição oficial no Kaggle | conta própria + leitura e aceite pessoal das regras | acesso efetivo e prazo **não conferidos** | `other` | `*@rsna-pneumonia-train#pneumonia` (6) |
| RSNA Screening Mammography | Kaggle | conta Kaggle + aceite das regras | **não conferido** | `other` | `monai-breast-density@rsna-screening-mammo` (1) |

`mammoscreen@rsna-screening-mammo` está **excluído** do plano: o mammoscreen foi treinado
nesse conjunto (manifesto: `training_data: [cbis-ddsm, rsna-screening-mammo]`), vazamento
`known`, e o teste rotulado da competição não foi liberado.

---

## 1. PhysioNet — credenciamento (VinDr-CXR e MIMIC-CXR-JPG)

Processo vinculado à identidade: conta própria, treinamento em seu nome e uma referência que
atesta por você. **Ninguém pode fazer por você** — credencial obtida por terceiro é revogada
quando descoberta e leva junto o acesso a todos os datasets.

### Passo 1 — Curso CITI "Data or Specimens Only Research" (gratuito)

Instruções oficiais: <https://physionet.org/about/citi-course/> (conferido).

1. Crie a conta em <https://www.citiprogram.org/>; em *My Courses* → **Add affiliation**.
2. Procure e selecione **Massachusetts Institute of Technology Affiliates** e marque as
   concordâncias. A FAQ da PhysioNet diz que essa afiliação existe para quem faz o
   treinamento para acessar a PhysioNet, permite verificar o registro direto com a CITI e
   torna o curso gratuito (<https://physionet.org/about/faqs/>, conferido).
3. Preencha o formulário com **endereço institucional** se possível.
4. No questionário: responda as perguntas **1, 2 e 3** para o curso "Data or Specimens Only
   Research"; na pergunta **5**, responda *Yes* para *Conflicts of Interest*.
5. Faça os módulos **Data or Specimens Only Research** e **Conflicts of Interest**.
6. Em *Records* → *Completion Record* → **View-Print-Share**, baixe o **relatório de
   treinamento (Completion Report)**, não o certificado. A PhysioNet pede o relatório.
   `scripts/check_citi_report.py` confere o PDF localmente antes do envio.

Duração do curso: algumas horas (estimativa anterior deste guia: ~6 h; **não conferido**).
Validade/expiração do treinamento: a página da PhysioNet não diz (**não conferido**).

### Passo 2 — Conta, treinamento e credenciamento na PhysioNet

1. Conta: <https://physionet.org/register/> (e-mail institucional acelera a verificação —
   recomendação deste guia, não conferida na fonte).
2. Envie o relatório CITI na aba **Training** do perfil (a PhysioNet separou treinamento e
   identidade em 2022: <https://physionet.org/news/post/394/>, conferido; o caminho exato do
   menu hoje **não foi conferido**, a página exige login).
3. Pedido de credenciamento: <https://physionet.org/settings/credentialing/> (exige login;
   conteúdo do formulário **não conferido**).

Dados para o formulário:

| Campo | Valor |
|---|---|
| Nome | Guilherme Capel Pasqua |
| Profissão | Médico (*Physician*) |
| Instituição | *(sua vinculação atual — InCor/USP se o doutorado servir de vínculo)* |
| Registro profissional | CRM-SP 175873 · RQE 137036 |
| País | Brasil |

**Referência:** estudante de pós-graduação ou pós-doc **deve** indicar o orientador
(*supervisor*) na seção de referência; não indique a si mesmo (FAQ da PhysioNet / MIMIC,
conferido via busca). A PhysioNet manda e-mail de `credentialing@physionet.org` à
referência; se o pedido ficar pendente mais de uma semana, peça à referência que procure esse
e-mail (FAQ, conferido). Não há revisão expressa: os pedidos são revisados por ordem de
chegada; prazo típico **1–2 semanas** (FAQ, conferido — o "24–48 h" da versão anterior
deste guia estava errado).

**Campo de descrição da pesquisa** — texto pronto para colar:

> Retrospective evaluation of deep learning models for chest radiograph
> interpretation. I am a cardiologist (CRM-SP 175873) and PhD candidate in
> Cardiology. The project benchmarks published chest X-ray models against
> radiologist-adjudicated labels to quantify the gap between NLP-mined and
> expert-adjudicated ground truth, with per-finding confidence intervals and
> subgroup analysis. No clinical deployment is intended; the work is
> research-only and results are published with full provenance. Data will not
> be redistributed and will remain on encrypted storage under my control.

### Passo 3 — Assinar o DUA de cada projeto

Credenciado, abra a página de cada projeto, confirme que o treinamento exigido aparece como
cumprido e **assine o DUA do projeto** (cada projeto pede a assinatura separadamente):

| Projeto | Página | Licença / DUA | Treinamento exigido |
|---|---|---|---|
| VinDr-CXR 1.0.0 | <https://physionet.org/content/vindr-cxr/1.0.0/> | PhysioNet Credentialed Health Data License 1.5.0 / DUA 1.5.0 | CITI Data or Specimens Only Research |
| MIMIC-CXR-JPG 2.1.0 | <https://physionet.org/content/mimic-cxr-jpg/2.1.0/> | idem | idem |

(Conferido nas duas páginas: "Only credentialed users who sign the DUA can access the files".)
O texto do DUA 1.5.0 está em <https://physionet.org/content/vindr-cxr/view-dua/1.0.0/>
(conferido; 10 cláusulas: não reidentificar, não compartilhar acesso, segurança, reportar
identificadores a PHI-report@physionet.org, uso só em pesquisa, publicar código junto).

### Passo 4 — Download (comandos)

Pré-requisito: `wget`. Usuário por `--user` ou `PHYSIONET_USERNAME`; a **senha é pedida pelo
wget** a cada chamada (o script faz 2–3 chamadas).

```bash
export MEDAI_CACHE=/root/medai-cache          # ou o seu cache
# VinDr-CXR: SHA256SUMS.txt + annotations/ + test/ (só o teste; ~3.000 DICOM)
uv run python scripts/credentialed/cred_download.py vindr-cxr --user SEU_USUARIO
# MIMIC-CXR-JPG: tabelas (split, metadata, chexpert, negbio, test-set-labeled,
# IMAGE_FILENAMES) e depois só as imagens frontais do split oficial de teste
uv run python scripts/credentialed/cred_download.py mimic-cxr-jpg --user SEU_USUARIO
# --dry-run em qualquer um mostra os comandos sem executar nada
```

Integridade: a PhysioNet publica `SHA256SUMS.txt` na raiz de cada versão (conferido no projeto
aberto `mitdb`; nos projetos credenciados a lista só aparece após login — **não conferido**).
O script baixa o arquivo e confere cada arquivo baixado; divergência ou ausência sai com código
1. Sem `SHA256SUMS.txt`, tanto o VinDr quanto o MIMIC interrompem a transferência. O comando oficial do MIMIC-CXR-JPG (conferido) é
`wget -r -N -c -np -nH --cut-dirs=1 --user USUARIO --ask-password -i ARQUIVOS --base=https://physionet.org/files/mimic-cxr-jpg/2.1.0/`;
o script usa a mesma forma com `--cut-dirs=3` para gravar direto em
`$MEDAI_CACHE/datasets/mimic-cxr-jpg/`.

**O que se sabe dos rótulos (conferido nas páginas):**

- *VinDr-CXR, teste:* 3.000 exames (2.052 normais, 948 anormais); 3 radiologistas anotaram e
  2 radiologistas seniores revisaram; só o consenso é publicado
  (`annotations/image_labels_test.csv`, sem id de radiologista). Sem id de paciente no CSV.
  Nomes exatos das colunas: os da página (comparados sem diferenciar caixa/pontuação); coluna
  ausente é erro.
- *MIMIC-CXR-JPG:* rótulos do CheXpert e do NegBio (rotuladores automáticos do laudo):
  `1.0` positivo, `0.0` negativo, `-1.0` incerto, vazio = não mencionado.
  `mimic-cxr-2.1.0-test-set-labeled.csv`: laudos do teste anotados por **um radiologista** em
  14 categorias, anotando o achado mesmo se incerto — é leitura do laudo, não da imagem.

---

## 2. CheXpert — Stanford AIMI (validação e teste)

1. Página: <https://aimi.stanford.edu/datasets/chexpert-chest-x-rays> (conferido: 224.316
   radiografias de 65.240 pacientes, Stanford Health Care 2002–2017; DOI
   10.71718/y7pj-4v93). O download fica em
   <https://stanfordaimi.azurewebsites.net/datasets/8cbd9ed4-2eb9-4565-affc-111cf4f7ebe2>
   (link conferido; a página é dinâmica: formulário, texto do **Research Use Agreement** e
   forma de entrega — link `azcopy`/SAS — **não conferidos**).
2. Faça login/cadastro, leia e aceite o Research Use Agreement **em seu nome**. O portal
   entrega um link pessoal (tipicamente `azcopy copy "https://...?<token>"`). O link é um
   segredo: não o grave em arquivo nem o cole em chat.
3. **Teste do CheXpert** (Irvin 2019: 500 estudos de 500 pacientes; 8 radiologistas, a
   maioria de 5 é a referência; conferido em
   <https://stanfordmlgroup.github.io/competitions/chexpert/>):
   - rótulos: `groundtruth.csv` publicado pelos autores em
     <https://github.com/rajpurkarlab/cheXpert-test-set-labels> (conferido: rótulos por estudo,
     0/1; o script fixa o commit `a03eb3438ca55c28eb4379dd0dd09e3b38c0c414` e o sha256
     `307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0`). Licença do
     repositório: não declarada (conferido) — não commitar o arquivo;
   - imagens: o README dos autores aponta o conjunto da Stanford AIMI
     <https://stanfordaimi.azurewebsites.net/datasets/23c56a0d-15de-405b-87c8-99c30138950c>
     (conferido no README; conteúdo da página **não conferido**). O CheXlocalize
     (<https://aimi.stanford.edu/datasets/chexlocalize>, conferido) usa as mesmas imagens:
     668 imagens de 500 pacientes no teste; download via Redivis. Se a entrega não for
     `azcopy`, baixe pela ferramenta oficial e deixe as imagens em
     `$MEDAI_CACHE/datasets/chexpert-test/test/patientN/studyM/viewK_frontal.jpg`.

```bash
# validação (CheXpert-v1.0-small basta; o modelo redimensiona para 224)
read -rs CHEXPERT_SAS_URL && export CHEXPERT_SAS_URL      # cola o link sem eco
uv run python scripts/credentialed/cred_download.py chexpert-valid
# teste (imagens + groundtruth.csv conferido por sha256)
read -rs CHEXPERT_TEST_SAS_URL && export CHEXPERT_TEST_SAS_URL
uv run python scripts/credentialed/cred_download.py chexpert-test
unset CHEXPERT_SAS_URL CHEXPERT_TEST_SAS_URL
```

A Stanford não publica checksum (**não conferido**); o script grava `SHA256SUMS.local` na
chegada. `cred_predict.py chexpert-valid` espera `valid.csv` em
`$MEDAI_CACHE/datasets/chexpert/CheXpert-v1.0-small/` (use `--root` se o azcopy criar outro
nível). Validação: só frontais; os rótulos têm só 0/1; vazio seria ausente, nunca negativo.

O notebook `notebooks/02_chexpert_e_credenciamento.ipynb` e
`scripts/make_chexpert_dryrun.py` continuam valendo para o ensaio a seco (conjunto sintético,
nenhum número é medição).

---

## 3. RSNA Pneumonia Detection Challenge (2018) — treino Stage 2

**Fonte única para a coorte pré-especificada.** Em 2026-12-14, a área de Informática
da RSNA confirmou por correspondência que os rótulos e splits Stage 2 foram criados
para a competição de 2018 e que não publica esses rótulos nem um manifesto separado
do treino Stage 2 fora do Kaggle. O [site da RSNA](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018)
oferece arquivos de imagens, anotações e mapeamento ao NIH; úteis para pesquisa e
proveniência, **não equivalentes ao split/rótulos oficiais Stage 2**. Não reconstruir,
renomear ou substituir o CSV com os arquivos desse site ou de espelhos de terceiros.
Sem os arquivos oficiais, os seis itens permanecem `pending`.

### Acesso e condições (revisão de 2026-12-16)

- [Kaggle — Data](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data):
  a descrição pública indexada identifica `stage_2_train_labels.csv` e
  `stage_2_train_images` (ZIP/pasta), distingue o teste Stage 2 sem rótulos públicos
  e informa que o treino Stage 2 reúne o treino e o teste da Stage 1.
- [Kaggle — Rules](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules):
  as regras específicas indexadas condicionam o uso dos dados ao aceite e permitem
  pesquisa/educação e outros usos sujeitos às restrições e à atribuição exigida.
  O texto integral da página dinâmica, o estado de acesso da conta e a disponibilidade
  efetiva de download não foram verificados. O titular deve ler a versão vigente,
  confirmar a finalidade e permissões aplicáveis e aceitar pessoalmente, se concordar.
  Não usar a API para contornar uma recusa ou bloqueio; nesse caso manter `pending`.
  A exigência histórica de envio de modelo para participação competitiva na Stage 2
  não é uma autorização de acesso nem uma instrução para submeter modelos agora.
- [RSNA — Terms of Use and Attribution](https://www.rsna.org/-/media/Files/RSNA/Education/AI-resources-and-training/AI-image-challenge/pneumonia-detection-challenge-terms-of-use-and-attribution.ashx):
  proíbe reidentificar/contatar os sujeitos; requer atribuição ao NIH (link do
  dataset e Wang 2017, CVPR) e à RSNA (link da página e Shih 2019,
  DOI 10.1148/ryai.2019180041) ao compartilhar/redistribuir os arquivos nela tratados.
  Isso não demonstra permissão de redistribuição da coorte Kaggle. Aplicar ambas as
  condições pertinentes e a política mais restritiva do projeto: dados, mapeamentos,
  identificadores e predições por imagem ficam exclusivamente no cache do titular;
  só agregados autorizados podem sair. Não constitui liberação comercial do modelo.

### Execução — somente após o aceite pessoal e a confirmação de acesso

Utilizar conta própria e autenticar a CLI oficial do Kaggle (o script não lê ou
grava o token). O comando abaixo usa a competição oficial; pode baixar o pacote
inteiro, inclusive arquivos de teste, que **não fazem parte da avaliação**.
Use cache novo, sem arquivos de outra versão, e espaço local adequado.
O ensaio a seco mostra o comando, não verifica acesso nem baixa dados.

```bash
export MEDAI_CACHE=/root/medai-cache  # ajuste para armazenamento local controlado
uv run python scripts/credentialed/cred_download.py rsna-pneumonia --dry-run
# Só depois de cumprir as condições acima:
uv run python scripts/credentialed/cred_download.py rsna-pneumonia
```

**Portão de integridade antes de inferir:** conferir a origem em `DOWNLOAD.json`,
preservar `SHA256SUMS.local`, verificar os hashes (`sha256sum -c --quiet SHA256SUMS.local`
no diretório do conjunto) e exigir `stage_2_train_labels.csv` e
`stage_2_train_images/<patientId>.dcm` sob
`$MEDAI_CACHE/datasets/rsna-pneumonia/`. O manifesto local é uma impressão digital
dos arquivos recebidos, não checksum publicado pelo fornecedor nem prova de
completude/autenticidade. Conferir a listagem oficial do Kaggle, o esquema
`patientId, Target`, Target binário e a correspondência exata entre IDs únicos no
CSV e DICOM do treino (sem imagens faltantes/extras e sem teste Stage 2). Se houver
divergência, parar, não adaptar a coorte. A extração segura, as verificações de
hash dos pesos, o registro de hashes por imagem e a proveniência das predições
continuam obrigatórios.

### Seis medições pré-especificadas (todas ainda pendentes)

- `xrv-densenet121-res224-{pc,chex,mimic_nb,mimic_ch,all,nih}@rsna-pneumonia-train#pneumonia`
  (seis IDs separados no plano, sem alterar pesos, desfecho ou população).
- Referência `other`: uma linha por caixa no CSV, positivo por imagem se alguma
  linha tem `Target = 1`; avalia opacidade sugestiva de pneumonia na radiografia,
  não pneumonia clinicamente confirmada. Negativos incluem outras anormalidades.
  O número de leitores por imagem e a adjudicação específica do treino não foram
  verificados; não promover a referência para `radiologist_adjudicated` por inferência.
- `nih` e `all`: vazamento `known` por linhagem NIH (o manifesto de `all` também
  declara RSNA-Pneumonia); não são validação externa independente, nunca nível A.
  `pc`, `chex`, `mimic_nb` e `mimic_ch`: `none` **pela linhagem de treino
  declarada**, não prova de ausência de duplicatas ou de uso prévio na seleção.
  Qualquer reutilização para seleção/calibração deve ser registrada e reclassificada.
- Os conjuntos RSNA, NIH e outros derivados do NIH não são coortes independentes;
  não somar imagens nem combinar métricas como se fossem amostras disjuntas.
  O `patientId` Kaggle identifica uma imagem, não o paciente NIH: a unidade é
  imagem, agrupamento por imagem é um substituto e o IC pode ser estreito demais.
  Não alegar separação por paciente sem mapeamento e auditoria autorizados.

Seguir a seção 5 com `rsna-pneumonia-train` no lugar de `vindr-cxr-test`.
Usar todos os seis modelos e os 10 fragmentos determinísticos, cache de predições
novo ou comprovadamente ligado ao mesmo CSV/imagens/pesos. Antes de `convert` e
`flip`, confrontar localmente cada `predictions.parquet` com os IDs e rótulos do
leitor (uma linha por imagem, nenhum ausente/extra/duplicado, logits completos);
conferir a proveniência e hashes, inclusive do manifesto de arquivos. A existência
de um parquet não garante completude. Não alterar `pending` no caso de qualquer
falha, nem publicar métricas parciais.

---

## 4. RSNA Screening Mammography Breast Cancer Detection (2023)

1. Conta Kaggle → <https://www.kaggle.com/competitions/rsna-breast-cancer-detection/rules>
   → aceitar as regras (página existe; texto **não conferido**).
2. Licença do dado (conferida no
   [AWS Open Data Registry](https://registry.opendata.aws/rsna-screening-mammography-breast-cancer-detection/)):
   só não comercial (pesquisa e educação), **proibido compartilhar ou redistribuir qualquer
   parte**; não tentar identificar pacientes. O bucket da AWS é de acesso controlado via MIRA
   (<https://mira.rsna.org/dataset/3>); processo de pedido **não conferido**.
3. Documentação (conferida): <https://github.com/RSNA/AI-Challenge-Data/wiki/RSNA-Screening-Mammography-Breast-Cancer-Detection>
   — `train.csv` tem `site_id, patient_id, image_id, laterality, view, age, implant,
   machine_id, density, cancer, biopsy, invasive, BIRADS, difficult_negative_case`; muitos
   DICOM em JPEG 2000; **o teste rotulado não foi liberado** (só as primeiras linhas do teste).

```bash
# train.csv, seleção pré-especificada (600 pacientes, uma imagem CC cada) e só essas imagens
uv run python scripts/credentialed/cred_download.py rsna-mammo
```

Os ~314 GB do conjunto completo **não** são baixados: o script pede ao Kaggle só os arquivos
da seleção (`kaggle competitions download -f train_images/<pid>/<id>.dcm`; comportamento
de `-f` com arquivos grandes **não conferido** — zips são extraídos com checagem de caminho).
Origem da densidade no `train.csv` não documentada (conferido: a wiki só define A–D):
referência `other`.

---

## 5. Depois do credenciamento — do download ao nível

Rode tudo **na sua máquina**, com o repositório limpo (`git status` vazio). `$MEDAI_CACHE`
padrão: `/root/medai-cache`. Os pesos xrv precisam estar em `$MEDAI_CACHE/weights/xrv/` (caminho
declarado nos itens do plano) e em `$MEDAI_CACHE/weights/registry/<modelo>/` (lido pelo
`Registry`); a origem de cada arquivo é o campo `url` do manifesto
(`src/radiologyai/analysis/manifests/*.yaml`) e os hashes são conferidos contra o manifesto
na inferência e na medição.

```bash
# 1) download (seções 1-4)
uv run python scripts/credentialed/cred_download.py vindr-cxr --user SEU_USUARIO

# 2) inferência (retomável por fragmento; não calcula métrica)
for k in $(seq 0 9); do
  uv run python scripts/credentialed/cred_predict.py vindr-cxr-test --shard $k
done
uv run python scripts/credentialed/cred_predict.py vindr-cxr-test --merge
#    conjuntos: vindr-cxr-test, mimic-cxr-jpg-test, mimic-cxr-jpg-test-radiologist,
#               chexpert-valid, chexpert-test, rsna-pneumonia-train
#    mamografia: cred_mammo_density.py select && ... predict && ... evidence

# 3) conversão para o formato da fábrica (evidence.parquet ao lado das predições)
uv run python scripts/credentialed/cred_evidence.py convert --datasets vindr-cxr-test

# 4) pending -> measure (só status e motivo mudam; recusa se faltar predição ou linhagem)
uv run python scripts/credentialed/cred_evidence.py flip --datasets vindr-cxr-test
git diff evidence/measured/plan.yaml        # conferir: só status/reason mudaram

# 5) commit do plano ANTES de medir (a medição precisa sair de checkout limpo)
git add evidence/measured/plan.yaml && git commit -m "evidence: VinDr-CXR passa a measure"

# 6) medição em checkout limpo, só dos IDs que passaram a measure no passo 4
lote=$(mktemp -d)
uv run python scripts/evidence_run.py --plan evidence/measured/plan.yaml --out "$lote" \
  --job '<primeiro ID do lote>' --job '<segundo ID do lote>'
# Repetir --job para todos os IDs do lote. Após conferência e autorização de publicação
# pelo titular, copiar só os novos agregados de "$lote/measured/" para evidence/measured/.

# 7) níveis e documentos de estado
uv run python scripts/evidence_check_ledger.py --write
uv run python scripts/evidence_build_levels.py
uv run python scripts/evidence_coverage.py
# Atualizar o resumo e o KPI em README.md, ROADMAP.md e HONEST_STATUS.md.
uv run python scripts/evidence_check_ledger.py
uv run python scripts/evidence_build_levels.py --check
uv run pytest -q tests/unit/test_status_docs_levels.py   # HONEST_STATUS lista cada registro
git add evidence/ src/radiologyai/catalog/levels.json docs/evaluation/cobertura-g1.md \
  README.md ROADMAP.md HONEST_STATUS.md
git commit -m "evidence: medição VinDr-CXR (consenso de 5 radiologistas)"
```

O passo 4 confere `chexpert-test` e `mimic-cxr-test-radiologist` na tabela de linhagem.
Elas já estão registradas como derivadas de `chexpert` e `mimic-cxr`, respectivamente.
[Tabela de linhagem](../../src/radiologyai/evidence/leakage.py)

Nunca commite `predictions.parquet`, `evidence.parquet`, `selection*.csv`, `groundtruth.csv`
nem nada de `$MEDAI_CACHE/datasets/`. Se publicar, cite cada dataset como pedem as páginas
(VinDr-CXR e MIMIC-CXR-JPG: citação da PhysioNet + artigo original; CheXpert: DOI
10.71718/y7pj-4v93 e Irvin 2019; RSNA: Shih 2019 e Wang 2017).

### Regras de rótulo pré-especificadas (resumo)

- Incerto (`-1`) é **ausente**, nunca negativo. Vazio: negativo no MIMIC (convenção do
  CheXpert para "não mencionado no laudo"); ausente nos demais.
- Só rótulos com par semântico direto (tabelas `*_MAP` em `scripts/credentialed/credlib.py`).
  VinDr: `Nodule/Mass` → `lung_lesion`; fora: `Lung Opacity` do VinDr, fraturas de
  costela/clavícula, `Aortic enlargement`, ILD. CheXpert/MIMIC: as 11 observações de
  `radiologyai.data.chexpert.CHEXPERT_TO_XRV`.
- Unidade com várias imagens (estudo do teste do CheXpert e dos laudos anotados do MIMIC):
  escore = máximo dos logits das imagens frontais.
- Vazamento pelos manifestos: `chex` e `all` treinados no CheXpert; `mimic_ch`, `mimic_nb` e
  `all` no MIMIC-CXR; `nih` e `all` no NIH (de onde vêm as imagens do RSNA Pneumonia) →
  `known`, nunca nível A. VinDr-CXR é externo para os seis densenet121 (o `all` não lista
  VinDr); o `xrv-resnet50-res512-all` foi treinado no VinDr e não está no plano.


## Como retomar uma transferência interrompida

Antes de tentar novamente, confirme o acesso pessoal à fonte. Use o mesmo diretório para aproveitar os arquivos já recebidos. O script preserva o recibo anterior como `DOWNLOAD.previous.json`, com sufixo de data quando necessário. A opção `--dry-run` não altera os recibos.

Só avance após o comando retornar zero e gerar um novo `DOWNLOAD.json`. Arquivos parciais, recibos anteriores e a lista de hashes locais isolada não comprovam conclusão. Para a PhysioNet, confira a lista oficial. Para Stanford e Kaggle, confira também se o leitor encontra as imagens de todos os casos previstos. A integridade dos arquivos não comprova autorização de uso ou validade clínica.
