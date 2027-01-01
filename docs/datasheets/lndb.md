# Datasheet — LNDb (TC de tórax, nódulos pulmonares, CHUSJ Porto)

> Escrito à mão a partir do artigo do conjunto, do registro no Zenodo e dos metadados públicos
> (CSV de anotação e cabeçalhos `.mhd`, lidos sem baixar volumes). Nenhuma imagem foi baixada
> até a pré-especificação. O que não pôde ser conferido está marcado **não conferido**.

## Uso no projeto

Avaliação externa **pré-especificada** da detecção de nódulo pulmonar por paciente com o
`totalseg-lung-nodules` (item `totalseg-lung-nodules@lndb`, desfecho `detection`, regra de
volume segmentado >= 0,1 mL do manifesto). Escrito em 30/12/2026, antes de qualquer inferência.

## Ressalvas principais

- **Sem consenso entre leitores.** Cada TC foi lida às cegas por 1 a 3 de 5 radiologistas; a
  concordância de detecção é baixa. O item usa só TC com 2 ou mais leitores e exclui as
  ambíguas, o que gera viés de espectro.
- **Segmentação não é julgada.** O teto de concordância entre leitores publicado fica abaixo da
  barra de Dice do protocolo; o Dice por nódulo entra só como análise descritiva.
- **Vazamento possível (teto C).** O treino do modelo é privado (BlueMind AI), com cerca de 550
  casos de origem não identificada. A conferência por metadados não achou o LNDb, mas não
  exclui recorte ou reamostragem.
- **Licença não comercial e conflitante.** O campo do Zenodo diz CC BY 4.0; a descrição e o
  README dizem CC BY-NC-ND 4.0. Vale a mais restritiva.

## Fonte e licença

- Pedrosa et al. 2019 (arXiv:1911.08434); Zenodo 8348419. 294 TC sem contraste do Centro
  Hospitalar e Universitário de São João (Porto), 2016-2018, cortes de até 1 mm, Siemens.
- Só 236 TC têm anotação pública: as anotações das 58 TC de teste do desafio foram retidas.
- Arquivos `.mhd/.raw` em 6 `.rar` de treino (24,3 GB), lidos em fluxo com md5 e tamanho
  conferidos contra o Zenodo; o sha256 de cada arquivo fica gravado no cache do download
  (data0 `2ae6b7b7…17d7`, data1 `f5b33500…7057`, data2 `a8819b5a…cf0cf`, masks
  `cdc9cfbb…c7980` abreviados; data3 a data5 em andamento).
- Achado na conversão: ao contrário do README, as máscaras trazem uma esfera de cerca de 3 mm
  para nódulos < 3 mm e 1 voxel para não nódulos. A emenda do plano trata essas marcas.

## Quem anotou

Cinco radiologistas do CHUSJ marcaram nódulos >= 3 mm (com segmentação) e < 3 mm (só
centroide), além de não nódulos. Não houve leitura de consenso.

## Seleção e regras do item

- Elegíveis: TC com 2 ou mais leitores. Positiva: ao menos um nódulo marcado por 2 ou mais
  leitores com volume de consenso >= 100 mm³. Negativa: nenhum leitor marcou nódulo >= 100 mm³.
  As demais ficam de fora e são contadas.
- Abstenção, erro ou TC recusada contam como erro nos dois braços.
- Conversão sem perdas de `.mhd` para NIfTI, com a afim conferida por ida e volta.
- Análises secundárias fixadas antes: negativas limpas, sensibilidade por lesão por tamanho,
  textura e concordância, componentes previstos sem correspondência, Dice por nódulo
  (descritivo) e o desfecho só nas TC de 3 leitores.

## Linhagem

O Dataset913 (`lung_nodules`) foi treinado pela BlueMind AI em 1352 TC, todas no treino (fold
all), sem lista pública de casos. O `dataset_fingerprint.json` do pacote de pesos guarda forma e
espaçamento de cada caso: cerca de 800 casam com o LIDC-IDRI e há indício de inclusão do
NSCLC-Radiomics. Nenhuma TC do LNDb casa em forma nativa (4 de 294 com candidato reamostrado,
contra 3 a 9 nos controles). Sem imagens de treino públicas, não há conferência por imagem.
