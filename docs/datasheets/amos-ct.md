# Datasheet — AMOS 2022, TC (abdome, dois hospitais de Shenzhen)

> Escrito à mão a partir do registro do Zenodo, do `dataset.json` dentro do zip, do artigo e de um
> controle de qualidade só da referência (nenhum modelo carregado). O que não pôde ser conferido
> está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** do volume esplênico do `ct-biomarkers` (sobre o mapa `total`
do `totalseg-total-3mm`): item `ct-biomarkers@amos-ct#splenomegaly`, desfecho `agreement`, ICC(2,1)
entre o volume medido pelo produto e o volume da máscara de referência. Escrito em 01/01/2027,
antes de qualquer predição no AMOS.

## Ressalvas principais

- **Referência semiautomática.** Pré-rotulação por redes 3D, revisão caso a caso por cinco
  radiologistas juniores e validação final por três seniores, em várias iterações. Uma referência
  que partiu de rede pode favorecer modelos parecidos com ela.
- **Licença conflitante.** O Zenodo declara CC BY 4.0; o `dataset.json` declara CC-BY-SA 4.0. Vale a
  mais restritiva (compartilhamento pela mesma licença; uso comercial permitido).
- **Sem fase de contraste, kVp nem kernel nos metadados.** O volume esplênico não depende de fase;
  as medidas de atenuação do `ct-biomarkers` não são avaliadas aqui.
- **Coorte hospitalar.** Pacientes com tumor ou outra anormalidade abdominal, não população de
  rastreamento.
- **Linhagem a conferir.** O TotalSegmentator v3 é multi-institucional e já mostrou
  correspondências com TC públicas (KiTS23). A conferência por imagem vem antes da medida.

## Fonte e licença

- Ji et al., "AMOS: A Large-Scale Abdominal Multi-Organ Benchmark for Versatile Medical Image
  Segmentation", NeurIPS 2022 Datasets and Benchmarks, arXiv:2206.08023.
- Zenodo 7262581: `amos22.zip` (24.234.336.519 bytes, md5 `67717b2a483ac0744c89c3016b7aaef7`) e
  `labeled_data_meta_0000_0599.csv` (metadados por caso: idade, sexo, aparelho, data, hospital).
- O zip é lido por Range HTTP: só o diretório central, os 300 rótulos de TC e, na predição, uma TC
  por vez (CRC-32 do membro conferido pelo `zipfile`; sha256 do arquivo extraído gravado na linha
  do caso; a TC é apagada depois).
- Hospitais: Longgang District Central Hospital e Longgang District People's Hospital (Shenzhen),
  2018-2021. Aparelhos Toshiba, Siemens, GE e Philips.

## Quem anotou

Quinze órgãos por TC (baço = rótulo 1). Cinquenta TC foram anotadas à mão; as demais partiram de
pré-rotulação automática, revisada por cinco radiologistas juniores e validada por três seniores com
mais de 10 anos de experiência. Teto interleitor do baço **não conferido**.

## Seleção e regras do item

- 300 TC rotuladas (`labelsTr` 200 e `labelsVa` 100; ids < 500). A pasta `imagesTs` não tem rótulo
  público e fica fora; uma TC dela serve só de teste de fumaça do pipeline.
- Elegível: baço de referência não vazio e sem encostar na primeira ou na última fatia de nenhum
  eixo (a mesma regra `touches_border` que o produto aplica à máscara prevista).
- `y_true` = voxels do rótulo 1 x volume do voxel; `y_pred` = `spleen_volume_ml` do produto.
  Abstenção, erro ou recusa ficam no denominador e reprovam (o protocolo 2026-11-v1 não tolera
  abstenção).
- Secundária descritiva: concordância da decisão no limiar do manifesto (314,47 mL).

## Controle de qualidade (só referência, 01/01/2027)

- 300 rótulos extraídos, CRC-32 conferido.
- 290 elegíveis, 2 com baço vazio e 8 com baço encostando no limite do exame.
- Entre os elegíveis, 38 com volume de referência >= 314,47 mL e 252 abaixo.
- Espessura de corte: 221 TC com 5 mm, 67 com 2 mm e as demais entre 1,2 e 2,5 mm.

## Linhagem

O `totalseg-total-3mm` declara treino no conjunto do TotalSegmentator (Dataset297, 1559 sujeitos).
A conferência usa as 1939 TC do TotalSegmentator v3 (Zenodo 22688904), versão pública do conjunto;
que ela contenha todo o treino do Dataset297 é **suposição não conferida**. Critério do PleThora e do
KiTS23: projeções coronal e sagital em passa-alta, min(NCC) >= 0,6, controle positivo por caso.
Qualquer correspondência torna o vazamento do item conhecido (teto C).

## Emenda de 02/01/2027: volume hepático (antes de qualquer predição)

- Segundo item: `ct-biomarkers@amos-ct#hepatomegaly`, concordância (ICC) do `liver_volume_ml` do
  produto contra o volume do rótulo 6 (fígado). Mesma regra de população do baço.
- Contagem só pela referência: 277 elegíveis, 0 com fígado vazio e 23 com fígado encostando no
  limite do exame. 274 casos são elegíveis para os dois órgãos e 3 só para o fígado. A predição
  roda uma vez na união (293 TC) e grava as duas medidas.
- Medida pura: `liver_volume_ml` já é emitido pelo `ct-biomarkers`; o manifesto não tem rótulo
  nem ponto de operação de hepatomegalia (REQ-134 exige ponto com fonte) e nenhum limiar é usado.
- A linhagem confere a união e conta as correspondências por população; a regra de vazamento de
  cada item olha só a sua população.
- O diâmetro da aorta abdominal ficou fora: o produto delimita a região abdominal pelas vértebras
  T12/L1 do próprio modelo, e o AMOS não rotula vértebras, então a referência não seria
  independente.
