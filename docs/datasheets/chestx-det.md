# Datasheet — ChestX-Det (Deepwise-AILab)

> Escrito em 2026-11-29 a partir dos arquivos baixados para o cache local
> (`$MEDAI_CACHE/datasets/chestx-det/`, fora do git), do README do repositório e do artigo do
> ChestX-Det10 (arXiv 2006.10550v3). Nenhum pixel é versionado. O que não pôde ser conferido está
> marcado **não conferido**.

## Uso no projeto

Conjunto de avaliação externa dos classificadores TorchXRayVision (54 itens
`xrv-densenet121-res224-*@chestx-det#<rótulo>` de `evidence/measured/plan.yaml`, pré-especificados
em 2026-11-29 como `pending`, antes de qualquer predição). Script:
`scripts/predict_xr_chestxdet.py` (`download`/`select`/`predict`/`evidence`/`plan`/`ids`).

Linhagem (`radiologyai.evidence.leakage`): `chestx-det` deriva de `nih-cxr14`. Vazamento pela
tabela: `none` para `pc` (PadChest), `chex` (CheXpert), `mimic_ch` e `mimic_nb` (MIMIC-CXR);
`known` para `all` e `nih` (treinados no NIH). Nenhum modelo avaliado foi treinado no
ChestX-Det; o `xrv-pspnet-chestxdet` (segmentação anatômica) foi e não entra.

O ledger mantém os 54 agregados como exploratórios. A identidade de paciente precisa
ser recuperada e conferida antes de uma nova divisão e reamostragem por paciente.
Até essa verificação, os resultados ficam fora do cálculo de nível, de refutação e
da seleção de pontos de operação.

## Fonte e licença

| Campo | Valor |
|---|---|
| Anotações | https://github.com/Deepwise-AILab/ChestX-Det-Dataset (`ChestX_Det_train.json`, `ChestX_Det_test.json`) |
| Imagens | https://resource.deepwise.com/ChestX-Det/{train,test}_data.zip (download anônimo) |
| Licença | arquivo `LICENSE` do repositório: Apache License 2.0 (a API do GitHub não identifica licença; o texto foi lido). Termos próprios para as imagens: **não conferido**; as imagens são do NIH ChestX-ray14 (ver `nih-chest-xray14.md`) |
| Citação | Liu J, Lian J, Yu Y. *ChestX-Det10: Chest X-ray Dataset on Detection of Thoracic Abnormalities*. arXiv 2006.10550v3, 2020; artigo do SAR-Net citado no README ("A Structure-Aware Relation Network for Thoracic Diseases Detection and Segmentation"; referência completa **não conferida**) |

## O que o projeto baixou

| Arquivo | Itens | sha256 |
|---|---:|---|
| `ChestX_Det_train.json` | 3025 imagens | `1de7dc214e1436e37868b0f035c1c000da3510ea86dac6621fe412d542eabd3c` |
| `ChestX_Det_test.json` | 553 imagens | `c511a004504a137ba9e31968d5226f7f436ac08a2b6940d5f1b77f78855ba532` |
| `train_data.zip` (apagado após extração) | 3025 PNG | `413f74a03383280e2d63f6215c8eb581aa386cfec323fb4148f0916d2f5f2900` |
| `test_data.zip` (apagado após extração) | 553 PNG | `c52677d1e4043bf425bc997d62db2a780f6260ea1d67ad37c65fe3b2ffdef14f` |

sha256 por PNG em `SHA256SUMS.{train,test}` do cache. PNG 1024x1024, modo `L` (algumas `RGBA`,
convertidas a cinza pelo carregador do produto, como no NIH). Os nomes (`36199.png`) não são os do
NIH: **não há id de paciente nem idade, sexo ou incidência**. A cópia local do NIH tem só o split
oficial de teste (25.596 de 112.120 imagens): recuperar o id do NIH por hash de pixel seria parcial
e não foi feito.

Em 2 de dezembro de 2026, os quatro arquivos foram recuperados da fonte oficial por HTTPS e
conferidos pelos hashes acima. O ZIP de treino foi recuperado em partes depois de respostas 503.
O comando `download` retoma a transferência e verifica o ZIP antes de extrair. Um ZIP completo
já guardado em `zips/` passa pela mesma verificação e pode ser usado sem acesso à origem.

## Padrão de referência

Artigo do ChestX-Det10 (§2): três radiologistas certificados em dois papéis — "comitê" de dois que
anotam cada imagem individualmente, às cegas um do outro, e um "juiz" (o mais experiente) que
escolhe entre as anotações e acrescenta o que faltar; o resultado é chamado "gold standard".
Declarado `radiologist_adjudicated`. Para as 35 imagens e as 3 classes (Cardiomegaly, Diffuse
Nodule, Pleural Thickening) acrescentadas no ChestX-Det o procedimento **não foi conferido** (o
README só diz "three board-certified radiologists").

As imagens foram escolhidas pelos autores "para cobrir a faixa de aparências" (seleção
enriquecida); o artigo do ChestX-Det10 chama de negativas as imagens sem doença anotada. Regra
pré-especificada: negativo para um rótulo = classe ausente de `syms`; as 611 imagens sem anotação
são negativas para todos. Achados fora das 13 classes não são marcados.

## Contagens do padrão de referência (seleção, 3576 imagens)

Duas imagens (`41518`, `41520`) têm pixels idênticos e rótulos diferentes: saem as duas
(`selection.meta.json`). Positivos / negativos / ausentes:

| Rótulo (chave do manifesto) | Classe do ChestX-Det | + | − | ausente |
|---|---|---:|---:|---:|
| `atelectasis` | Atelectasis | 297 | 3279 | 0 |
| `cardiomegaly` | Cardiomegaly | 293 | 3283 | 0 |
| `consolidation` | Consolidation | 1642 | 1934 | 0 |
| `pleural_effusion` | Effusion | 1441 | 2135 | 0 |
| `emphysema` | Emphysema | 174 | 3402 | 0 |
| `fibrosis` | Fibrosis | 498 | 3078 | 0 |
| `fracture` | Fracture | 387 | 3189 | 0 |
| `mass` | Mass | 148 | 3428 | 0 |
| `nodule` | Nodule ("Diffuse Nodule" sem Nodule = ausente) | 391 | 3048 | 137 |
| `pleural_thickening` | Pleural Thickening | 499 | 3077 | 0 |
| `pneumothorax` | Pneumothorax | 189 | 3387 | 0 |
| `lung_lesion` | Nodule ou Mass ("Diffuse Nodule" sem Nodule/Mass = ausente) | 493 | 2954 | 129 |

Calcification (202 imagens nos JSON) não tem par direto em nenhum manifesto e não entra;
`lung_opacity`, `infiltration`, `pneumonia`, `pulmonary_edema`, `hernia` e
`enlarged_cardiomediastinum` não têm classe correspondente.

## Ressalvas

- Imagem = paciente (sem id): imagens do mesmo paciente do NIH podem cair como "pacientes"
  distintos; o IC por bootstrap tende a ficar estreito demais.
- Prevalências fixadas pela seleção dos autores (83% das imagens com algum achado); VPP/VPN não
  generalizam.
- Portões de incidência e OOD não aplicados (como nas medições NIH/Open-i); o NIH tem PA e AP.
- Mesma origem (NIH Clinical Center) das imagens de treino dos modelos `all` e `nih`.
