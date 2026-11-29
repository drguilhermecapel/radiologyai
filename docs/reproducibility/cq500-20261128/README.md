# CQ500 — reprodução Colab e conciliação com o PR #57

## Estado da conciliação

**Uma diferença de decisão binária foi localizada; a causa da diferença de inferência permanece aberta.** As duas execuções reprovaram o mesmo protocolo. Esta auditoria preserva os dois envelopes sem substituir o registro canônico do catálogo.

O PR #57 foi incorporado em `87653e5e940c497eeb9506f02b950f6efd96b5ce`. A execução Colab foi publicada separadamente em `244e9913183119a2b2b01f07c4eed1b44354ed74`. Ambos os registros correspondem à mesma coorte de referência, não a duas validações externas independentes.

## Resultados e fontes

Fontes fixadas: [registro do PR #57](https://github.com/drguilhermecapel/radiologyai/blob/87653e5e940c497eeb9506f02b950f6efd96b5ce/evidence/measured/cq500/totalseg-cerebral-bleed/intracranial_hemorrhage.json) e [registro Colab](https://github.com/drguilhermecapel/radiologyai/blob/244e9913183119a2b2b01f07c4eed1b44354ed74/evidence/measured/cq500/totalseg-cerebral-bleed/intracranial_hemorrhage.json); cópias exatas em [records/pr57.json](records/pr57.json) e [records/colab.json](records/colab.json). Registro canônico neste checkout (= PR #57): `evidence/measured/cq500/totalseg-cerebral-bleed/intracranial_hemorrhage.json`.

| Execução | Sensibilidade (IC95%) | Especificidade (IC95%) | VPP (IC95%) | VPN (IC95%) |
|---|---:|---:|---:|---:|
| PR #57, canônico em main | 70,0% (55,0–82,5%) | 97,5% (92,5–100,0%) | 96,55% (89,29–100,0%) | 76,47% (68,42–85,11%) |
| Reprodução Colab | 67,5% (52,5–80,0%) | 97,5% (92,5–100,0%) | 96,43% (88,89–100,0%) | 75,0% (67,78–83,33%) |

| Contagem / desfecho | PR #57 | Reprodução Colab |
|---|---:|---:|
| Exames / positivos / negativos | 80 / 40 / 40 | 80 / 40 / 40 |
| Verdadeiros positivos / falsos negativos | 28 / 12 | 27 / 13 |
| Verdadeiros negativos / falsos positivos | 39 / 1 | 39 / 1 |
| Resultado no protocolo | Reprovado | Reprovado |

A regra fixa foi volume segmentado ≥ 0,1 mL; a abstenção conta como não detecção. O protocolo `2026-11-v1` exige limites inferiores dos IC95% de sensibilidade e especificidade ≥ 0,80. Nenhuma execução atingiu o critério de sensibilidade. Os ICs registrados usam bootstrap percentílico por paciente, estratificado, 2.000 reamostragens e semente `20261124`.

## O que foi conferido

O plano tem bytes idênticos nas duas linhas de execução. A implementação de inferência CQ500, a leitura das predições e a canonização também são idênticas nos commits de medição. Coincidem os seis hashes dos artefatos do modelo: dois checkpoints e quatro arquivos de configuração. O [comparison.json](comparison.json) preserva os 20 campos terminais que diferem entre os envelopes.

| Identidade | PR #57 | Colab |
|---|---|---|
| Commit da medição | `bb306f87430ad5344f101990a57ceaf4d92c97d2` | `bd2efc9c5c46f6b6a76c68b41ce006d6ccdd89ad` |
| SHA256 do registro | `83d424932939ad0e35bb97984f0ed0234d31bc86364f6fa68d4ebdcc0f703f48` | `0b3f044384f7a33fbf6c6f4ee58b89ba8d337da9a97d2a8e2e49253567bab59d` |
| Hash canônico das predições | `be72481d9d94b8a4abf8907fa221638d19a5e8cfd34d045362f94b6e4d855cd3` | `3c98048fcda5d38a12896a6d7c793685d64eaedde9b3fb3daf3584e6a2adf31a` |

O hash canônico comum da referência é `001f18df3c87daa4074e42766e6d9c87a541ab7fb99e2b65339620681bd142e8`.

Esse hash cobre `image_id`, `patient_id` e `y_true` nesta exportação. O hash de predições acrescenta a decisão binária `y_score`. Eles não cobrem pixels DICOM, série escolhida, volumes brutos, detalhes de abstenção, ambiente ou hardware. A ordem física das linhas e a codificação do parquet não explicam a diferença de hashes, pois a [canonização ordena e normaliza a tabela](https://github.com/drguilhermecapel/radiologyai/blob/bd2efc9c5c46f6b6a76c68b41ce006d6ccdd89ad/src/radiologyai/evaluation/dataset.py); ver também a [leitura das predições](https://github.com/drguilhermecapel/radiologyai/blob/bd2efc9c5c46f6b6a76c68b41ce006d6ccdd89ad/src/radiologyai/evidence/predictions.py).

## Localização verificável da decisão

1. A tabela Colab foi reconstruída dos 79 resultados preservados, do resultado final recuperado e do CSV de seleção.
2. Antes de procurar qualquer diferença, essa tabela reproduziu exatamente o hash da referência e o hash das predições do registro Colab.
3. Cada um dos 13 falsos negativos foi testado individualmente, alterando somente sua decisão de 0 para 1 em uma cópia em memória.
4. Uma única candidata reproduziu exatamente o hash de predições publicado no registro do PR #57.

Essa correspondência identifica uma única diferença na tabela canônica declarada. O caso já estava nos 57 resultados da primeira sessão T4; não é o caso recuperado ao final na L4. A identificação por exame e os dados individuais ficam no recibo privado do Drive. Não foi executada nova inferência, nenhum resultado medido foi alterado e nenhum parquet da execução anterior foi recriado.

## Limite e próximo passo

O parquet original e o resultado individual correspondente à execução do PR #57 não estavam disponíveis nesta auditoria. O hash coincidente não informa o volume bruto dessa execução nem a causa da diferença.

Para encerrar a causa, é necessário recuperar o JSON individual da execução anterior e comparar `input_sha256`, série DICOM, número de cortes, espaçamento, volume e aplicabilidade; depois, conferir versões e hardware. Não se pode atribuir a diferença à GPU, à precisão numérica ou ao pré-processamento sem esses artefatos.

O pacote privado de auditoria guarda o script executado, a fonte da canonização, a tabela reconstruída, os dois envelopes e o recibo da correspondência. O arquivo `comparison.json` registra o hash desse recibo sem publicar identificadores individuais.

## Tratamento no catálogo

O registro canônico, o ledger e `levels.json` permanecem como no PR #57. As cópias desta pasta estão fora de `evidence/measured/` e de `evidence/published/`; não são carregadas como entradas adicionais, não duplicam a coorte e não promovem o nível de evidência.

Ambas as execuções são retrospectivas de algoritmo isolado. O modelo segmenta hemorragia intracerebral, enquanto a referência inclui hemorragia intracraniana de outros tipos. A prevalência de 50% foi fixada pela seleção; os valores preditivos dependem dessa amostra.
