---
doc_id: REG-11
title: Cibersegurança e Proteção de Dados (LGPD / DPIA)
status: RASCUNHO — v0.4
date: 2026-11
author: Dr. Guilherme Capel Pasqua (CRM-SP 175873)
depends_on: [REG-01, REG-04, REG-07]
---

# Cibersegurança e Proteção de Dados

> Software de pesquisa; não é dispositivo médico. Base normativa: RDC 848/2024 Art. 53 (nível
> adequado de cibersegurança para dispositivos com software), IEC 81001-5-1:2021 (segurança no
> ciclo de vida), LGPD (Lei 13.709/2018), DICOM PS3.15 Annex E. Nada aqui é parecer jurídico; os
> pontos marcados "a confirmar" precisam de leitura por profissional habilitado.

## 1. Ativos

| Ativo | Por que importa |
|---|---|
| Imagens e metadados de exames | dado pessoal sensível quando identificável ou pseudonimizado (LGPD Art. 5 II; Art. 13 §4) |
| Chave de pseudonimização (HMAC) | permite reidentificar; quem a tem transforma dado pseudonimizado em identificado |
| Resultados, laudos preliminares, assinaturas | integridade é controle de risco clínico (RISK-018) |
| Trilha de auditoria | prova de quem fez o quê; precisa ser à prova de adulteração (REQ-070) |
| Pesos de modelos | integridade (RISK-004) e licença (RISK-014) |
| Segredos de configuração | credenciais de banco, chaves de sessão |
| Registros de evidência e `levels.json` | adulterar um registro altera o nível exibido |

## 2. Modelo de ameaças (STRIDE resumido)

| Ameaça | Exemplo | Controle | Estado |
|---|---|---|---|
| Falsificação de identidade | uso de credencial de outro médico para assinar | autenticação por usuário (argon2id, sessão opaca revogável — REQ-150); RBAC por rota (REQ-151); assinatura vinculada a usuário e hash (REQ-156) | código presente; verificação em andamento |
| Adulteração | alterar resultado ou registro de evidência | auditoria encadeada por hash (REQ-070; no banco, REQ-155); `levels.json` gerado e reproduzível (REQ-116); sha256 de pesos; artefatos endereçados por conteúdo (REQ-107) | implementado no núcleo; plataforma em verificação |
| Repúdio | médico nega ter assinado | trilha com usuário, hash do conteúdo e carimbo de tempo | parcial |
| Divulgação de informação | PHI em log, em erro, em texto gravado no pixel, em backup | des-identificação na ingestão; logs sem identificador nem nome de arquivo; limpeza de pixel em US/eco (pendente) | parcial |
| Negação de serviço | upload gigante, volume malformado | limites medidos no fluxo da ingestão (REQ-152); decodificação que recusa em vez de adivinhar (`UnsupportedInputError`) | parcial |
| Elevação de privilégio | pesquisador acessa função de administrador | RBAC por papel imposto rota a rota; testes de autorização (REQ-151) | código presente; verificação em andamento |
| Cadeia de suprimentos | dependência com vulnerabilidade; pesos trocados no servidor de origem | `uv.lock`; lista SOUP gerada; pip-audit; SBOM CycloneDX; sha256 fixado por manifesto; sem rede na inferência | implementado (pip-audit bloqueia o build; exceções justificadas no workflow — ver §5) |
| Vazamento de segredo pelo código | credencial em commit ou configuração | gitleaks no histórico completo e bandit no CI (`security.yml`); segredos só por variável de ambiente (`.env.example`); contêiner sem segredo embutido | implementado; histórico do legado ainda contém segredos (§5) |
| Superfície de execução | processo comprometido com privilégio | contêiner `Dockerfile` com usuário não-root e `--workers 1`; validação estrita de entrada por pydantic | implementado |

Superfície por fronteira (da v0.1 deste documento em `main`): pesos e artefatos
(`src/radiologyai/models/`, REQ-020, REQ-030); dependências SOUP ([`08-soup-list.md`](08-soup-list.md));
código e segredos (`.github/workflows/security.yml`); API `/api/v1/*` (`src/radiologyai/api/`,
gate de escopo REQ-031); trilha de auditoria (`src/radiologyai/audit/`, REQ-070, REQ-071; no banco,
REQ-155).

## 3. Des-identificação (DICOM PS3.15 Annex E)

Implementação atual (`io/deident.py`): subconjunto do perfil básico com pseudo-ID determinístico
por HMAC-SHA256 (REQ-010) e cobertura de tags verificada (REQ-011). O perfil completo e as opções
são os da edição corrente do PS3.15.

Configuração recomendada para a fábrica de evidência e para dados de parceiros:

| Opção PS3.15 | Uso |
|---|---|
| Basic Application Level Confidentiality Profile | sempre |
| Clean Pixel Data | **obrigatória** em ultrassom, ecocardiografia, captura secundária e radiografia digitalizada — o próprio padrão observa que US rotineiramente tem anotação gravada no pixel |
| Clean Descriptors | sempre |
| Retain Patient Characteristics | idade e sexo, para análise de subgrupo |
| Retain Device Identity | fabricante e modelo, para análise de mudança de equipamento |
| Retain Longitudinal Temporal Information with Modified Dates | quando o seguimento importa |
| Clean Recognizable Visual Features | considerar para TC/RM de crânio antes de qualquer compartilhamento externo (reconstrução facial) |

O perfil e as opções usados são registrados no datasheet de cada dataset.

Minimização no repositório: o CI bloqueia qualquer pixel médico versionado (`.dcm`, `.nii`,
`.nii.gz`, `.mhd`, `.raw`, `.nrrd`); só manifests com hash são commitados.

## 4. LGPD — esboço de DPIA (Relatório de Impacto à Proteção de Dados)

| Item | Conteúdo |
|---|---|
| Finalidade | pesquisa em avaliação de modelos de IA sobre imagens médicas |
| Natureza dos dados | dado de saúde (sensível, Art. 5 II); imagem e metadados |
| Base legal | para dado hospitalar: Art. 11 II c (estudos por **órgão de pesquisa**), que exige pessoa jurídica de pesquisa (Art. 5 XVIII) — portanto o tratamento ocorre **sob a instituição parceira**, não sob a pessoa física do autor; para datasets públicos: os termos de cada dataset |
| Controlador | a instituição parceira (hospital/universidade) para dados hospitalares — a confirmar contratualmente |
| Minimização | des-identificação na origem pelo controlador; só os campos necessários (idade, sexo, equipamento) |
| Anonimização vs. pseudonimização | dado com chave de reidentificação é pseudonimizado e continua dado pessoal (Art. 12, Art. 13 §4); a chave fica separada, com o controlador |
| Transferência | nenhuma transferência a terceiro (Art. 13 §2 para estudos de saúde pública); nenhum envio de imagem a API ou nuvem de terceiro; modelos rodam localmente |
| Retenção | pelo prazo do protocolo CEP; registros de validação de SaMD *in house* teriam de ser guardados por 10 anos (RDC 657/2022 Art. 5 §3) — a confirmar se aplicável |
| Direitos do titular | exercidos perante o controlador |
| Incidentes | procedimento de comunicação a definir com o encarregado do controlador |
| Ética | protocolo CEP; Res. CNS 738/2024 para bancos de dados |
| Riscos residuais | reidentificação por características visuais (crânio), por texto no pixel (US), por combinação de metadados retidos |

## 4a. Governança para operação futura (antes de G4)

Antes de qualquer implantação com dados reais de pacientes em ambiente hospitalar ou ambulatorial:

1. Controlador, operador e encarregado (DPO) definidos formalmente — no parceiro institucional e,
   a partir de G5, na pessoa jurídica do fabricante.
2. Base legal documentada (LGPD Art. 11) e política de retenção e descarte seguro compatível com a
   guarda da trilha de auditoria.
3. Criptografia em trânsito (TLS 1.3) e em repouso; RBAC (REQ-151) revisado; teste de intrusão
   (*pentest*) antes da produção.

## 4b. Sessões — comportamento implementado

| Regra | Valor atual | Onde |
|---|---|---|
| Duração | 12 h a partir do login, sem renovação por uso; configurável até 30 dias | `session_ttl_hours` em `src/radiologyai/persistence/config.py` |
| Inatividade | 30 min sem pedido ao servidor; configurável de 5 min a 24 h | REQ-203, `session_idle_minutes` |
| Token | 256 bits, entregue uma vez; o banco guarda só o sha256 | REQ-150 |
| Revogação | logout; troca da própria senha (as demais sessões); redefinição por administrador, mudança de papel, desativação e bloqueio na reautenticação (todas) | REQ-150, REQ-177, `src/radiologyai/persistence/users.py` |
| Rotação | cada login emite token novo; não há *refresh token* | `issue_session` |

O padrão de 12 h e 30 min é o do AAL2 da NIST SP 800-63B (revisão 3). A assinatura do laudo ainda
pede a senha outra vez. Confirmar o tempo de inatividade com o parceiro antes de G4.

## 4c. Tratamento de vulnerabilidades — proposta (IEC 81001-5-1)

**Proposta não aprovada.** Prazos e canal são compromissos do responsável pelo produto e só valem
depois de aprovados por ele. Hoje o projeto é mantido por uma pessoa, sem plantão.

| Etapa | Regra proposta |
|---|---|
| Recebimento externo | relato privado de vulnerabilidade do GitHub. **Desativado no repositório** (conferido pela API em 2026-12-29); enquanto não for ativado não existe canal privado, e nada deve ser relatado em issue pública |
| Recebimento interno | `security.yml` em todo push e às segundas-feiras: segredos, bandit e pip-audit/OSV do conjunto travado |
| Triagem | (1) o item está no `uv.lock`? (2) o código vulnerável é alcançável por entrada da plataforma? (3) qual `RISK-NNN` é afetado? Severidade pela escala do [REG-03](03-risk-management-plan.md), não só pelo CVSS |
| Correção | atualizar a dependência **e** o `uv.lock` no mesmo PR, regenerar o [REG-08](08-soup-list.md); o CI recusa um sem o outro |
| Exceção | só com identificador, versão, motivo de não ser alcançável e condição de revisão, escritos no `security.yml`; nunca `|| true` |
| Divulgação | aviso de segurança do GitHub com versões afetadas; a quem opera uma cópia, aviso direto |

| Severidade (após triagem) | Triagem | Correção ou mitigação |
|---|---|---|
| Alcançável, com dado pessoal ou resultado clínico em risco | 2 dias úteis | 7 dias; antes disso, desligar a função afetada |
| Alcançável, sem esses efeitos | 5 dias úteis | 30 dias |
| Não alcançável | 5 dias úteis | próxima atualização de dependências, com exceção registrada |

Exceções abertas em 2026-12-29:

| Identificador | Item | Por que não é alcançável | Rever quando |
|---|---|---|---|
| PYSEC-2025-224/225/226 | vtk 9.3.1 | só `vtkGLTFDocumentLoader`; a plataforma não lê GLTF | `fury` aceitar vtk ≥ 9.5.1 |
| CVE-2026-137940 | pillow 13.0.0 | só `PIL.ImageMath`; sem uso em `src/`, `scripts/` e `tests/` | houver versão corrigida |

## 5. Pendências conhecidas

1. **`medai_security.db` no histórico git.** O arquivo SQLite do legado foi removido da árvore,
   mas continua no histórico (commits `3f5ae26`, `c80c22e`, `0b89c95`). Ação: expurgo com
   `git filter-repo`, *force-push* coordenado, invalidação de forks/caches conhecidos e rotação de
   qualquer credencial que ele possa ter guardado. Até lá, tratar o conteúdo como exposto.
   O mesmo vale para segredos do legado (`medai_config.json`, senhas padrão do
   `docker-compose.yml`) presentes no histórico.
2. ~~`pip-audit` roda com `|| true`~~ — resolvido (2026-11-28): o workflow audita o conjunto
   travado (`uv export` do `uv.lock`) e **bloqueia** o build — estrito no conjunto do CI; em todos
   os extras, sem `--strict` só porque torch/torchvision `+cpu` não são auditáveis pelo PyPI.
   Exceções explícitas e justificadas no próprio workflow e listadas na §4c.
3. Limpeza de texto gravado no pixel ainda não implementada; a ingestão avisa em US, captura
   secundária e PNG/JPEG (REQ-205).
4. RBAC, autenticação e sessão da plataforma: escritos (REQ-150, REQ-151); sessão descrita na §4b, com expiração por inatividade (REQ-203); falta revisão de segurança independente.
5. SBOM do produto gerada do `uv.lock` (todos os extras, menos `dev`) e exigida em cada liberação
   (REQ-206). Até 2026-12-30 a SBOM do CI descrevia o ambiente de testes e as ferramentas de
   auditoria, sem FastAPI, SQLAlchemy nem torch: as anteriores não servem como SBOM do produto.
6. Plano de tratamento de vulnerabilidades proposto na §4c; faltam a aprovação dos prazos e a
   ativação do relato privado no GitHub.

---

## Histórico de revisões

| Versão | Data | Alteração |
|---|---|---|
| v0.1 | 2026-11 | Criação |
| v0.2 | 2026-11-25 | Estado dos controles da plataforma ligado aos requisitos REQ-150…REQ-155 |
| v0.3 | 2026-11-27 | Consolidação com `11-cybersecurity-and-lgpd-dpia.md` de `main` (removido): superfície por fronteira, segredos, contêiner não-root, bloqueio de pixel no git, governança para operação futura |
| v0.4 | 2026-12-29 | §4b sessões como implementadas, com inatividade (REQ-203); §4c proposta de tratamento de vulnerabilidades; exceções abertas |
| v0.5 | 2026-12-30 | SBOM corrigida para descrever o produto; aviso de texto gravado ampliado (REQ-205) |
