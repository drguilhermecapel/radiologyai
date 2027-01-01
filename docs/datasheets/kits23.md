# Datasheet — KiTS23 (TC de abdome, massas renais, M Health Fairview)

> Escrito à mão a partir da página e do repositório do desafio, do artigo do KiTS21 e da
> referência pública (segmentações), lida sem baixar as imagens. O que não pôde ser conferido
> está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** da segmentação de cistos renais com o
`totalseg-kidney-cysts` (item `totalseg-kidney-cysts@kits23`, desfecho `segmentation`, Dice médio
por paciente nos pacientes com cisto >= 0,1 mL). Escrito em 30/12/2026, antes de qualquer
inferência.

## Ressalvas principais

- **Coorte de massa renal.** Todo paciente foi operado por massa renal suspeita; tumores císticos
  têm rótulo próprio (tumor), e cisto previsto sobre eles conta como falso positivo na análise
  secundária.
- **Negativos não verificados.** Ausência de rótulo de cisto não é leitura independente de
  ausência, e a exaustividade para cistos pequenos não é documentada. Por isso a detecção não é
  julgada; entra só como análise descritiva.
- **Teto interleitor desconhecido.** Uma delineação por região.
- **Licença não comercial (CC BY-NC-SA 4.0).** Predições por caso ficam fora do git.

## Fonte e licença

- KiTS23 (arXiv:2307.01984 para o KiTS21; página kits-challenge.org/kits23; repositório
  `neheller/kits23`), imagens no Hugging Face `neheller/KiTS-Challenge-Imaging`, 42 GB.
- 489 pacientes do treino público, M Health Fairview / Universidade de Minnesota, 2010-2022.
- TC contrastada pré-operatória, fase corticomedular ou nefrográfica, não informada por caso.
- **Não conferido:** instruções de anotação de cisto do KiTS21 (a página redireciona).

## Quem anotou

Trainees delinearam rim, tumor e cisto, com consulta a especialista em caso de dúvida e revisão
especialista dos casos de baixa concordância com um nnU-Net de base.

## Seleção e regras do item

- Pacientes com volume de cisto (rótulo 3) >= 0,1 mL na referência; uma TC por paciente, da pasta
  `images/`. Pela referência, sem modelo: 241 com cisto >= 0,1 mL, 241 sem cisto e 7 entre 0 e
  0,1 mL.
- Dice por paciente; abstenção, erro, predição vazia ou TC recusada valem 0. Barra: Dice médio
  >= 0,85.
- Análises secundárias fixadas antes: sensibilidade por cisto, componentes previstos fora da
  referência (dentro e fora do rótulo de tumor), Dice por tercil de volume e por bloco de casos.

## Linhagem

O Dataset789 (`kidney_cysts`) foi treinado em 501 TC do próprio conjunto do TotalSegmentator: as
501 formas do `dataset_fingerprint.json` casam exatamente com TC do TotalSegmentator v3 (Zenodo
22688904), e nenhuma com o KiTS23. Antes de o item virar `measure`, cada TC do KiTS23 será
comparada às 1939 TC do TotalSegmentator v3 pelo critério do PleThora (projeções em passa-alta,
NCC >= 0,6 nas duas, controle positivo por caso); qualquer correspondência torna o vazamento
conhecido.

### Resultado da linhagem (01/01/2027, antes de qualquer métrica)

- 489 de 489 TC conferidas, sem erro; 485 controles positivos passaram (os 4 restantes ficaram
  entre 0,54 e 0,60).
- 122 TC casam (NCC >= 0,6 nas duas projeções) com alguma TC do TotalSegmentator v3; NCC máximo
  0,948, nenhuma >= 0,99; mediana da melhor entre as que casam 0,66 e da segunda melhor 0,59.
- As correspondências se concentram: 71 caem numa única imagem de treino e as 122 em 14 imagens
  distintas. Das 27 com NCC >= 0,9, 15 caem numa só imagem, com segunda melhor mediana de 0,91:
  o padrão sugere semelhança de aquisição, não a mesma TC, mas isso não foi demonstrado.
- 43 TC do KiTS23 casam com alguma das 501 TC de treino do Dataset789 (22 com NCC >= 0,9).
- Consequência, pela regra fixada antes: vazamento conhecido. `totalsegmentator-ct` passa a
  derivar de `kits23` em `src/radiologyai/evidence/leakage.py`; o item fica limitado ao nível C e
  uma medição abaixo da barra não o refuta.
