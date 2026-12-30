# Datasheet — Colorectal-Liver-Metastases (TC portal pré-operatória, MSKCC)

> Escrito à mão a partir do artigo de dados, da página da coleção no TCIA, dos arquivos baixados
> para o cache local (`/root/medai-cache/datasets/crlm/`, fora do git) e do código que os consome
> (`scripts/predict_ct_crlm.py`). Nenhum pixel nem máscara é versionado. O que não pôde ser
> conferido está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** da segmentação de lesões hepáticas do
`totalseg-liver-lesions` (item `totalseg-liver-lesions@crlm`, desfecho `segmentation`, Dice médio
por paciente contra a união dos tumores segmentados). O item foi escrito em 30/12/2026, antes de
qualquer inferência nos 197 casos.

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
