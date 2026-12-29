---
doc_id: REG-08
title: Lista SOUP (Software of Unknown Provenance)
status: GERADO AUTOMATICAMENTE — não editar à mão
generated_by: scripts/soup.py
source_commit: a526ee0
---

# Lista SOUP

IEC 62304 §5.3.3 e §8.1.2. **Documento gerado** — regenere com
`python scripts/soup.py --write` e verifique no CI com `--check`.

SOUP é todo software de terceiros incorporado ao produto cuja qualificação
não foi feita por nós. Para cada item a norma exige identificação, versão,
fabricante, propósito no sistema e lista de anomalias publicadas.

**Relevante para a segurança** marca os itens cuja falha pode contribuir
para uma situação perigosa (ISO 14971). Esses exigem monitoramento ativo de
anomalias publicadas (CVE/OSV) e avaliação de impacto a cada atualização.

## Conjunto congelado

As versões abaixo são as do `uv.lock` deste commit, com SHA-256 (fim de linha LF):

`980518019512f735ce9e98ee6d9520975a02189a71248d6a73208a63bcc2395e`

O `--check` do CI compara a tabela inteira e este hash. Os workflows instalam com
`uv sync --locked`, que falha se o lock não corresponder ao `pyproject.toml`.

## Itens

| Item | Especificação | Versão travada | Extra | Segurança | Propósito no sistema |
|---|---|---|---|---|---|
| `fastapi` | `fastapi>=0.110,<1` | 0.165.0 | api | não | Camada de API REST |
| `python-multipart` | `python-multipart>=0.0.9` | 0.0.34 | api | não | Upload de arquivos na API |
| `uvicorn` | `uvicorn[standard]>=0.29` | 0.54.0 | api | não | Servidor ASGI |
| `numpy` | `numpy>=2.0,<2.5` | 2.4.6 | core | **sim** | Aritmética de arrays em todo o pipeline de imagem e métricas |
| `pydantic` | `pydantic>=2.7,<3` | 2.14.4 | core | **sim** | Validação de contratos de dados (model cards, metadados, resultados) |
| `pydantic-settings` | `pydantic-settings>=2.3,<3` | 2.16.3 | core | não | Carga de configuração a partir do ambiente |
| `pydicom` | `pydicom>=3.0.1,<4` | 3.0.2 | core | **sim** | Parsing de DICOM, acesso a tags e des-identificação |
| `pyyaml` | `PyYAML>=6.0,<7` | 6.0.4 | core | não | Leitura de model cards em YAML |
| `typer` | `typer>=0.12,<1` | 0.29.2 | core | não | Interface de linha de comando |
| `pandas` | `pandas>=2.2,<4` | 3.1.1 | eval | não | Tabelas de rótulos e manifestos de datasets de avaliação |
| `pyarrow` | `pyarrow>=17` | 26.0.1 | eval | não | Leitura de splits oficiais em Parquet (avaliação) |
| `scikit-learn` | `scikit-learn>=1.4,<2` | 1.9.1 | eval | não | Métricas de referência e utilidades de avaliação |
| `scipy` | `scipy>=1.11,<2` | 1.17.1 / 1.18.1 | eval | não | Estatística usada nos intervalos de confiança |
| `huggingface-hub` | `huggingface-hub>=0.26` | 2.4.0 | foundation | não | Download de pesos publicados no Hugging Face (verificados por sha256) |
| `open-clip-torch` | `open-clip-torch>=2.29` | 4.2.2 | foundation | **sim** | Modelos CLIP biomédicos (BiomedCLIP) para escores exploratórios |
| `safetensors` | `safetensors>=0.4.5` | 0.8.0 | foundation | **sim** | Carga segura (sem pickle) de pesos de modelos |
| `transformers` | `transformers>=5.25.0` | 5.25.0 | foundation | **sim** | Codificadores de fundação e modelos visão-linguagem pré-treinados |
| `nibabel` | `nibabel>=5.2,<6` | 5.5.0 | imaging | **sim** | Leitura e escrita de volumes NIfTI (TC/RM, máscaras de segmentação) |
| `pillow` | `Pillow>=10.0` | 13.0.0 | imaging | não | Decodificação de imagem não-DICOM |
| `pyjpegls` | `pyjpegls>=1.4,<2` | 1.5.1 | imaging | **sim** | Decodificação JPEG-LS de PixelData DICOM |
| `pylibjpeg` | `pylibjpeg>=2.0,<3` | 2.1.0 | imaging | **sim** | Interface de decodificação de PixelData comprimido para o pydicom |
| `pylibjpeg-openjpeg` | `pylibjpeg-openjpeg>=2.4,<3` | 2.6.0 | imaging | **sim** | Decodificação JPEG 2000 de PixelData DICOM |
| `pylibjpeg-rle` | `pylibjpeg-rle>=2.0,<3` | 2.2.0 | imaging | **sim** | Decodificação RLE Lossless de PixelData DICOM |
| `python-gdcm` | `python-gdcm>=3.0.24,<4` | 3.2.6 | imaging | **sim** | Decodificação JPEG Lossless (processo 14) de PixelData DICOM |
| `simpleitk` | `SimpleITK>=2.3,<3` | 2.5.8 | imaging | **sim** | Leitura de séries e reamostragem volumétrica (TC/RM) |
| `opencv-python-headless` | `opencv-python-headless>=4.10,<5` | 4.14.0.94 | mammography | **sim** | Pré-processamento bit-exato dos modelos de mamografia publicados |
| `monai` | `monai>=1.4,<2` | 1.6.2 | ml | **sim** | Transformações e arquiteturas de imagem médica (2D e 3D) |
| `onnxruntime` | `onnxruntime>=1.18` | 1.32.0 | ml | **sim** | Runtime de inferência para implantação em CPU |
| `timm` | `timm>=1.0` | 1.0.31 | ml | **sim** | Arquiteturas de backbone pré-treinadas |
| `torch` | `torch>=2.8,<3` | 2.15.0 / 2.15.0+cpu | ml | **sim** | Runtime de inferência de rede neural |
| `torchvision` | `torchvision>=0.23` | 0.29.2 / 0.29.2+cpu | ml | não | Transformações de imagem para modelos torch |
| `torchxrayvision` | `torchxrayvision>=1.5.7` | 1.5.7 | ml | **sim** | Modelos de radiografia de tórax pré-treinados e publicados |
| `alembic` | `alembic>=1.14,<2` | 1.20.1 | platform | não | Migrações versionadas do esquema do banco |
| `argon2-cffi` | `argon2-cffi>=23.1` | 25.1.0 | platform | não | Hash de senhas dos usuários da plataforma |
| `dicomweb-client` | `dicomweb-client>=0.60,<1` | 0.61.2 | platform | não | Consulta e recuperação de estudos via DICOMweb (QIDO/WADO/STOW) |
| `highdicom` | `highdicom>=0.25,<1` | 0.29.0 | platform | **sim** | Codificação de DICOM SR e DICOM SEG dos resultados |
| `httpx` | `httpx>=0.27,<1` | 0.28.1 | platform | não | Cliente HTTP para download de pesos e integração DICOMweb |
| `prometheus-client` | `prometheus-client>=0.21,<1` | 0.26.0 | platform | não | Métricas operacionais da API |
| `reportlab` | `reportlab>=4.1,<6` | 5.1.0 | platform | não | Geração do laudo de pesquisa em PDF |
| `sqlalchemy` | `sqlalchemy>=2.0.36,<3` | 2.1.9 | platform | não | Persistência de estudos, análises e trilha de auditoria |
| `totalsegmentator` | `TotalSegmentator>=2.10,<3` | 2.18.0 | volumetric | **sim** | Segmentação anatômica e de patologias em TC/RM (nnU-Net pré-treinado) |

## Fabricante e anomalias publicadas

Fabricante como declarado pelo pacote no PyPI. A coluna OSV lista as vulnerabilidades
publicadas; o repositório recebe as demais anomalias.

| Item | Fabricante | Repositório | OSV |
|---|---|---|---|
| `fastapi` | Sebastián Ramírez | <https://github.com/fastapi/fastapi> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=fastapi) |
| `python-multipart` | Andrew Dunham | <https://github.com/Kludex/python-multipart> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=python-multipart) |
| `uvicorn` | Tom Christie | <https://github.com/Kludex/uvicorn> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=uvicorn) |
| `numpy` | NumPy Developers | <https://github.com/numpy/numpy> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=numpy) |
| `pydantic` | Samuel Colvin e outros | <https://github.com/pydantic/pydantic> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pydantic) |
| `pydantic-settings` | Samuel Colvin e outros | <https://github.com/pydantic/pydantic-settings> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pydantic-settings) |
| `pydicom` | Darcy Mason e colaboradores | <https://github.com/pydicom/pydicom> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pydicom) |
| `pyyaml` | Kirill Simonov | <https://github.com/yaml/pyyaml> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pyyaml) |
| `typer` | Sebastián Ramírez | <https://github.com/fastapi/typer> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=typer) |
| `pandas` | The Pandas Development Team | <https://github.com/pandas-dev/pandas> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pandas) |
| `pyarrow` | Apache Arrow Developers | <https://github.com/apache/arrow> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pyarrow) |
| `scikit-learn` | scikit-learn developers | <https://github.com/scikit-learn/scikit-learn> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=scikit-learn) |
| `scipy` | SciPy Developers | <https://github.com/scipy/scipy> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=scipy) |
| `huggingface-hub` | Hugging Face, Inc. | <https://github.com/huggingface/huggingface_hub> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=huggingface-hub) |
| `open-clip-torch` | Ross Wightman e outros | <https://github.com/mlfoundations/open_clip> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=open-clip-torch) |
| `safetensors` | Hugging Face (Nicolas Patry e outros) | <https://github.com/huggingface/safetensors> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=safetensors) |
| `transformers` | Hugging Face | <https://github.com/huggingface/transformers> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=transformers) |
| `nibabel` | NiBabel developers | <https://github.com/nipy/nibabel> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=nibabel) |
| `pillow` | Jeffrey A. Clark | <https://github.com/python-pillow/Pillow> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pillow) |
| `pyjpegls` | pydicom contributors | <https://github.com/pydicom/pyjpegls> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pyjpegls) |
| `pylibjpeg` | pylibjpeg contributors | <https://github.com/pydicom/pylibjpeg> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pylibjpeg) |
| `pylibjpeg-openjpeg` | pylibjpeg-openjpeg contributors | <https://github.com/pydicom/pylibjpeg-openjpeg> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pylibjpeg-openjpeg) |
| `pylibjpeg-rle` | pylibjpeg-rle contributors | <https://github.com/pydicom/pylibjpeg-rle> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=pylibjpeg-rle) |
| `python-gdcm` | Thiago Franco de Moraes | <https://github.com/tfmoraes/python-gdcm> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=python-gdcm) |
| `simpleitk` | Insight Software Consortium | <https://github.com/SimpleITK/SimpleITK> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=simpleitk) |
| `opencv-python-headless` | OpenCV Team | <https://github.com/opencv/opencv-python> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=opencv-python-headless) |
| `monai` | MONAI Consortium | <https://github.com/Project-MONAI/MONAI> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=monai) |
| `onnxruntime` | Microsoft Corporation | <https://github.com/microsoft/onnxruntime> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=onnxruntime) |
| `timm` | Ross Wightman | <https://github.com/huggingface/pytorch-image-models> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=timm) |
| `torch` | PyTorch Team | <https://github.com/pytorch/pytorch> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=torch) |
| `torchvision` | PyTorch Core Team | <https://github.com/pytorch/vision> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=torchvision) |
| `torchxrayvision` | Joseph Paul Cohen | <https://github.com/mlmed/torchxrayvision> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=torchxrayvision) |
| `alembic` | Mike Bayer | <https://github.com/sqlalchemy/alembic> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=alembic) |
| `argon2-cffi` | Hynek Schlawack | <https://github.com/hynek/argon2-cffi> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=argon2-cffi) |
| `dicomweb-client` | Markus D. Herrmann | <https://github.com/ImagingDataCommons/dicomweb-client> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=dicomweb-client) |
| `highdicom` | Markus D. Herrmann, Christopher P. Bridge | <https://github.com/ImagingDataCommons/highdicom> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=highdicom) |
| `httpx` | Tom Christie | <https://github.com/encode/httpx> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=httpx) |
| `prometheus-client` | The Prometheus Authors | <https://github.com/prometheus/client_python> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=prometheus-client) |
| `reportlab` | ReportLab | <https://pypi.org/project/reportlab/> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=reportlab) |
| `sqlalchemy` | Mike Bayer | <https://github.com/sqlalchemy/sqlalchemy> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=sqlalchemy) |
| `totalsegmentator` | Jakob Wasserthal | <https://github.com/wasserth/TotalSegmentator> | [consultar](https://osv.dev/list?ecosystem=PyPI&q=totalsegmentator) |

## Avaliação de impacto — preliminar

**Rascunho de engenharia, não aprovado.** Para cada item relevante à segurança: o efeito
de uma falha do item, os riscos do REG-04 a que ela pode contribuir e os requisitos que a
contêm. A aprovação cabe ao responsável pelo gerenciamento de risco (ISO 14971).

| Item | Efeito de uma falha | Riscos | Requisitos |
|---|---|---|---|
| `numpy` | Erro aritmético ou de conversão de tipo altera pixel, escore ou medida | RISK-005, RISK-007 | REQ-005, REQ-118, REQ-120 |
| `pydantic` | Metadado, manifesto ou resultado inválido é aceito e segue adiante | RISK-004, RISK-017 | REQ-105, REQ-164 |
| `pydicom` | Cabeçalho lido errado: contraste, lateralidade, geometria ou dado pessoal remanescente | RISK-005, RISK-006, RISK-009 | REQ-005, REQ-006, REQ-043, REQ-175 |
| `open-clip-torch` | Escore exploratório alterado; não decide, mas pode ser lido como achado | RISK-012 | REQ-126, REQ-157 |
| `safetensors` | Tensor lido errado, ou arquivo adulterado aceito, muda o modelo em silêncio | RISK-004, RISK-020 | REQ-020, REQ-127 |
| `transformers` | Peso carregado ou grafo executado de forma diferente da medida altera o escore | RISK-001, RISK-004, RISK-007 | REQ-020, REQ-100, REQ-103 |
| `nibabel` | Afim ou espaçamento lido errado muda volume em mL e posição da máscara | RISK-005, RISK-011 | REQ-131, REQ-136 |
| `pyjpegls` | Pixel decodificado com valor, faixa ou geometria errados chega ao modelo | RISK-005 | REQ-005, REQ-106, REQ-163 |
| `pylibjpeg` | Pixel decodificado com valor, faixa ou geometria errados chega ao modelo | RISK-005 | REQ-005, REQ-106, REQ-163 |
| `pylibjpeg-openjpeg` | Pixel decodificado com valor, faixa ou geometria errados chega ao modelo | RISK-005 | REQ-005, REQ-106, REQ-163 |
| `pylibjpeg-rle` | Pixel decodificado com valor, faixa ou geometria errados chega ao modelo | RISK-005 | REQ-005, REQ-106, REQ-163 |
| `python-gdcm` | Pixel decodificado com valor, faixa ou geometria errados chega ao modelo | RISK-005 | REQ-005, REQ-106, REQ-163 |
| `simpleitk` | Série montada, reamostrada ou orientada errado desloca achado e muda volume | RISK-005, RISK-011 | REQ-106, REQ-131 |
| `opencv-python-headless` | Pré-processamento de mamografia difere do original e altera o escore | RISK-005, RISK-007 | REQ-140, REQ-142 |
| `monai` | Peso carregado ou grafo executado de forma diferente da medida altera o escore | RISK-001, RISK-004, RISK-007 | REQ-020, REQ-100, REQ-103 |
| `onnxruntime` | Peso carregado ou grafo executado de forma diferente da medida altera o escore | RISK-001, RISK-004, RISK-007 | REQ-020, REQ-100, REQ-103 |
| `timm` | Peso carregado ou grafo executado de forma diferente da medida altera o escore | RISK-001, RISK-004, RISK-007 | REQ-020, REQ-100, REQ-103 |
| `torch` | Peso carregado ou grafo executado de forma diferente da medida altera o escore | RISK-001, RISK-004, RISK-007 | REQ-020, REQ-100, REQ-103 |
| `torchxrayvision` | Ordem de rótulos, cabeça não treinada ou normalização trocada produz achado falso | RISK-001, RISK-004 | REQ-021, REQ-121 |
| `highdicom` | SR ou SEG com referência, lateralidade ou estado de verificação errados | RISK-006, RISK-012 | REQ-159, REQ-169 |
| `totalsegmentator` | Máscara errada gera volume ou biomarcador errado | RISK-011, RISK-013 | REQ-130, REQ-132, REQ-136 |

## Monitoramento de anomalias

O workflow `.github/workflows/security.yml` executa `pip-audit` contra a
base OSV a cada push e semanalmente, sobre o conjunto travado do `uv.lock`, e
falha o build em vulnerabilidade não justificada (exceções com justificativa
no próprio workflow). Uma vulnerabilidade em item marcado
como relevante para a segurança abre avaliação de impacto obrigatória
antes da próxima liberação (IEC 62304 §7.4).

## Pendências

- [ ] Revisar e aprovar a avaliação de impacto preliminar (responsável pelo risco)
- [ ] Assinar o hash do conjunto congelado no registro de cada liberação
