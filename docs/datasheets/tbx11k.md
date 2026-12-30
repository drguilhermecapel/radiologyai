# Datasheet — TBX11K (Nankai University)

> Escrito em 2026-11-29 a partir do arquivo baixado para o cache local
> (`$MEDAI_CACHE/datasets/tbx11k/`, fora do git), do README e do artigo incluídos nele
> (`TBX11K_CVPR2020.pdf`). Nenhum pixel é versionado. O que não pôde ser conferido está marcado
> **não conferido**.

## Uso no projeto

Conjunto de avaliação externa da sonda de tuberculose: item `xr-probe-tb@tbx11k` de
`evidence/measured/plan.yaml`, pré-especificado em 2026-11-29 como `pending`, antes de qualquer
predição. Script: `scripts/predict_xr_tbx11k.py`
(`extract`/`overlap`/`select`/`predict`/`evidence`/`plan`/`ids`). Desfecho: TB × não TB, com
"doente sem TB" entre os negativos (mais difícil que o normal × TB de Shenzhen/Montgomery).

Linhagem (`radiologyai.evidence.leakage`): chave `tbx11k`, sem derivação. Vazamento pela tabela
com o treino (`tb-shenzhen` + corpus do RAD-DINO) e a seleção do codificador
(`tb-shenzhen`, `tb-montgomery`, `fracatlas`, `grazpedwri-dx-sample`): `none`. Diferente do nível
A retratado (ver HONEST_STATUS, "Nível A retratado"): o TBX11K não entrou na escolha do
codificador nem no ajuste da sonda, e o modelo medido (`xr-probe-tb`) é o distribuído.

## Fonte e licença

| Campo | Valor |
|---|---|
| Fonte | Google Drive `1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR` (`TBX11K.zip`, 3.306.757.175 bytes, SHA-256 `890d309b7ecaead989f527ff6eb756194cd89200cbe71c7287d1895ef0b2beab` confirmado no download oficial em 2 de dezembro de 2026; zip apagado após extração) |
| Licença | CC BY 4.0 — página https://mmcheng.net/tb/ (consultada em 2026-11-29): "This dataset belongs to the Media Computing Lab at Nankai University and is licensed under a Creative Commons Attribution" (link para `creativecommons.org/licenses/by/4.0/legalcode`); o README do arquivo não traz licença |
| Citação | Liu Y, Wu Y-H, Ban Y, Wang H, Cheng M-M. *Rethinking Computer-aided Tuberculosis Diagnosis*. CVPR 2020, p. 2646-2655 |

## Conteúdo (README e artigo do arquivo)

- 11.200 RX, todos 512x512 no arquivo (originais "about 3000 × 3000"; o XML guarda o tamanho
  original, ex. 1761x2022 — o redimensionamento **não mantém a proporção**). PNG RGB.
- Classes: saudável 5000, doente sem TB 5000, TB 1200 (924 ativa, 212 latente, 54 ativa+latente,
  10 incerta). Divisão train/val/test 6600/1800/2800; o teste tem rótulo oculto (competição).
- "Each X-ray belongs to a unique person" (§3.1.2). Hospitais: "top hospitals" na China, **não
  nomeados**. O artigo diz incluir sexo e idade, mas o arquivo **não** os distribui (conferido:
  listas, anotações XML/JSON).
- Referência (§3.1.3): toda imagem "definitively tested using the golden standard" (microbiologia);
  caixas das áreas de TB por radiologistas. Como o padrão-ouro se aplica às classes saudável e
  doente sem TB **não está detalhado**: declarado `other`.
- `imgs/extra/`: partes de DA (156), DB (150), Montgomery (138) e Shenzhen (662) redimensionadas
  pelos autores (`mc+shenzhen` 400 imagens: 327 CHNCXR, 73 MCUCXR; `da+db` 176). **Excluída da
  avaliação**; as 400 de `mc+shenzhen` servem só de controle positivo da checagem de sobreposição.

## Seleção (pré-especificada) e contagens do padrão de referência

`lists/TBX11K_trainval.txt`: 8400 imagens (train 6600 + val 1800).

- **Duplicatas exatas** (md5 dos pixels decodificados): 126 imagens, todas da classe doente sem TB,
  são cópias de outras com o mesmo rótulo; fica a de menor id (`selection.meta.json`). Isso
  contradiz em parte "unique person".
- **Sobreposição com Shenzhen/Montgomery locais**: 0 imagens (regra: correlação de Pearson entre
  vetores 64x64 padronizados da imagem inteira, `r >= 0,99`). Controle positivo: 400/400 imagens de
  `extra/mc+shenzhen` casam com a imagem local de mesmo id (r mínimo 0,9999); o maior r do trainval
  contra qualquer imagem local é 0,966. Um primeiro limiar (0,95) marcou 88 imagens, todas falsos
  positivos (uma mesma imagem do Shenzhen "casava" com até 9 do TBX11K; o par de maior r é
  visivelmente de outra pessoa); o limiar foi revisado antes de qualquer predição
  (`overlap.r095.json`). O mesmo paciente em outra radiografia não pode ser excluído (hospitais não
  nomeados).

Seleção final: **8274 imagens** — TB 800 (ativa 630, latente 139, ativa+latente 30, sem caixa 1:
`tb1199`, na pasta `tb/` sem objeto no XML, conta como TB pela regra da pasta); não TB 7474
(saudável 3800, doente sem TB 3674). Train 6499, val 1775.

Em 2 de dezembro de 2026, a seleção foi repetida com o arquivo oficial e as fontes NLM. Conferiram as 126 remoções, os 8.274 casos restantes e os 400 controles positivos. A comparação de sobreposição encontrou zero imagens do trainval no limiar de 0,99. As contagens descrevem a referência antes da inferência.

## Recuperação da sonda congelada

Em 2 de dezembro de 2026, a receita de ajuste foi executada em duas máquinas com as 662
imagens oficiais de Shenzhen e o codificador RAD-DINO da revisão registrada. Os hashes do
codificador e do arquivo de origem conferiram. Em ambas as tentativas, os tensores ajustados e
o JSON de metadados divergiram dos dois hashes do manifesto. A sonda original tem origem local
e o manifesto não oferece uma URL pública para esses dois arquivos. O item exige a recuperação
dos bytes originais antes da inferência nas 8.274 imagens selecionadas.

**Terceira tentativa (29 de dezembro de 2026): metadados recuperados, pesos não.**

- O `probe.json` foi reconstruído com o hash exato do manifesto
  ([arquivo](../../reports/reproduction/xr-probe-tb.probe.json)). Isso confirma conjunto de treino,
  receita, semente e regularização. Não confirma os pesos.
- Foram ajustadas 12 variantes: três conjuntos de instruções no codificador (padrão AVX-512, MKL em
  AVX2, tudo em AVX2), dois núcleos do OpenBLAS e 1 ou 4 threads. Nenhuma deu o hash dos tensores.
- Repetir as 12 com o outro par numpy/scipy do lock de novembro (Python 3.12 e 3.13) deu os mesmos
  bytes. A diferença para o original está nos embeddings, não no ajuste.
- Os dois limiares refeitos ficam a no máximo 5e-6 (em logit) dos originais. A receita é a mesma; o
  ambiente numérico original não foi identificado.

Uma sonda refeita **não** recebe o identificador `xr-probe-tb`: proximidade numérica não é
identidade, e o item foi pré-especificado para aqueles bytes. Em 30 de dezembro de 2026 o item passou
a `excluded`, com a pré-especificação mantida no plano. O motivo é a falta dos pesos, não desempenho; o
resultado da `xr-probe-tb-v2` no mesmo conjunto já era conhecido nessa data. O desempenho da sonda
original no TBX11K fica **não medido**, e o da v2 não o substitui.

[Comparação de hashes](../../reports/reproduction/tbx11k-probe.json) · [Manifesto da sonda](../../src/radiologyai/analysis/manifests/xr-probe-tb.yaml)

## Portões de aplicabilidade

O manifesto `xr-probe-tb` exige incidência PA/AP e adulto; o TBX11K não tem nenhum dos dois, e o
portão estático recusaria toda imagem por dado ausente. Pré-especificado: análise primária com todas
as imagens selecionadas, sem portões (como nas medições Shenzhen/Montgomery do mesmo modelo);
decisões estáticas e dos portões de conteúdo (`xrv-view-xinario`, `xrv-ae-ood`) registradas no
parquet de predições; qualquer recusa estática por outro motivo (ex.: tamanho < 224) impede o
`evidence`. Presença de crianças: **não conferida**.
