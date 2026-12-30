# Datasheet — LIDC-IDRI, radiografias (CR/DX)

> Só as radiografias da coleção, sem as TC. Nenhum pixel, identificador ou metadado por paciente é
> versionado.

## Uso no projeto

Conferência técnica das tags DICOM de RX (REQ-043, REQ-207). **Não** é avaliação de desempenho: as
radiografias não têm rótulo usado aqui.

## Obtenção

| Campo | Valor |
|---|---|
| Fonte | The Cancer Imaging Archive (TCIA), API NBIA pública |
| Citação | Armato SG III et al. *Data From LIDC-IDRI*. DOI 10.7937/K9/TCIA.2015.LO9QL9SX |
| Licença | CC BY 3.0 |
| Baixado em | 2026-12-30 |
| Conteúdo | 290 séries, 569 imagens (513 DX, 56 CR) |
| Hash | `files_sha256` em `reports/verification/req-207-lidc-idri.json`: sha256 da lista ordenada dos sha256 |

## O que as tags trazem

| Tag | Situação nas 569 imagens |
|---|---|
| `ViewPosition` | ausente ou vazia em 553; `W CHEST PA` em 9 (fora do padrão), `PA` em 5, `LL` em 2 |
| `PatientOrientation` | `L\F` em 330, `P\F` (perfil) em 197, ausente ou vazia em 42 |
| `Laterality`, `ImageLaterality` | nenhuma preenchida com lado; `ImageLaterality` é `U` em 249 |
| `ImageType` | 77 recusadas como `DERIVED\SECONDARY` |

Das 77 derivadas, 74 são GE, pares de osso e tecido mole de dupla energia, e 3 são radiografias
comuns da Siemens, recusadas a mais. Essa separação foi feita por inspeção das miniaturas durante o
desenvolvimento, sem leitura de radiologista.

## Ressalvas

- Coleção de centros dos EUA, com predomínio de GE; não representa o parque brasileiro.
- Não há imagem espelhada nem lado preenchido, então esses casos só têm teste sintético.
- Ao menos uma radiografia está girada 90° com `PatientOrientation` vazia, e o sistema não detecta.

## TC da mesma coleção (2026-12-30)

Conferência das unidades Hounsfield em 17 séries (2.507 cortes), a menor de cada modelo de tomógrafo
(GE, Philips, Siemens e Toshiba). Mesma fonte e licença. Resultado em
`reports/verification/risk-005-ct-mg.json`:

- HU igual à leitura direta dos bytes, sem diferença, e cortes em ordem geométrica em todas.
- Pico do ar entre −1005 e −990 HU em 15 séries. Nas outras duas, com pouco ar na faixa analisada, o
  pico caiu na borda do histograma (−945) e não serve de conferência.
- 4 séries GE preenchem fora do círculo de reconstrução com −3024 HU. O plugin de TC as recusava; o
  limite foi corrigido (REQ-137).
- 1 série é de paciente de 14 anos segundo o cabeçalho, recusada pelo escopo de adultos.
