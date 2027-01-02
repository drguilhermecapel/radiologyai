"""Tabela explícita de vazamento entre dados de treino e dataset de avaliação.

O executor de 2026-09 decidia vazamento por **substring** do nome do dataset
contra o texto livre ``trained_on`` do model card — ``"NIH"`` em
``"NIH ChestX-ray14"`` funcionava; ``"SIIM-ACR"`` (anotações de imagens do NIH)
passaria como externo. Aqui o vazamento sai de uma tabela de linhagem com
**chaves** de dataset: chave desconhecida é erro, nunca "externo" por omissão.

Regras (``docs/protocolo-evidencia.md`` §8):

* ``known`` — a linhagem do dataset de avaliação (ele mesmo e tudo de que deriva)
  intersecta a linhagem de algum dataset de treino do modelo, **ou** de algum
  dataset usado para SELECIONAR o modelo (codificador, hiperparâmetro,
  pré-processamento escolhidos comparando desempenho nele);
* ``possible`` — o modelo não declara dados de treino, ou o par (linhagem do
  treino, linhagem da avaliação) está na tabela :data:`POSSIBLE_OVERLAP`
  (sobreposição plausível, não demonstrada);
* ``none`` — nenhum dos casos acima.

Reuso na seleção é vazamento: escolher o codificador pela AUROC externa num
conjunto e depois reportar a AUROC desse mesmo conjunto como validação externa
torna a estimativa otimista (o conjunto deixou de ser independente da escolha).
O vazamento só por seleção fica separado (:func:`selection_overlap`) porque ele
só pode **inflar** a estimativa: impede a promoção a A, mas não livra o modelo de
uma refutação (ver :func:`radiologyai.catalog.schema.compute_level`).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from radiologyai.catalog.schema import Leakage
from radiologyai.errors import EvidenceError


@dataclass(frozen=True)
class DatasetInfo:
    """Uma entrada da tabela de linhagem."""

    key: str
    derived_from: tuple[str, ...] = ()
    note: str = ""
    catalog_limit: str | None = None


DATASETS: dict[str, DatasetInfo] = {
    d.key: d
    for d in (
        # --- radiografia de tórax
        DatasetInfo("nih-cxr14", note="NIH ChestX-ray14 (NIH Clinical Center)"),
        DatasetInfo(
            "nih-cxr14-google",
            ("nih-cxr14",),
            "rótulos adjudicados do Google sobre imagens do NIH (Majkowska 2020)",
        ),
        DatasetInfo(
            "siim-acr-pneumothorax",
            ("nih-cxr14",),
            "anotações de imagens do NIH (Filice 2020, DOI 10.1007/s10278-019-00299-9)",
        ),
        DatasetInfo(
            "rsna-pneumonia",
            ("nih-cxr14",),
            "anotações de imagens do NIH (Shih 2019, DOI 10.1148/ryai.2019180041)",
        ),
        DatasetInfo("padchest", note="PadChest (Hospital San Juan, Alicante)"),
        DatasetInfo("chexpert", note="CheXpert (Stanford)"),
        DatasetInfo("chexpert-valid", ("chexpert",), "validação oficial do CheXpert"),
        DatasetInfo(
            "chexpert-test",
            ("chexpert",),
            "teste oficial do CheXpert (500 estudos, 5 radiologistas)",
        ),
        DatasetInfo("mimic-cxr", note="MIMIC-CXR (BIDMC)"),
        DatasetInfo(
            "mimic-cxr-test-radiologist",
            ("mimic-cxr",),
            "teste do MIMIC-CXR-JPG com laudos anotados por um radiologista",
        ),
        DatasetInfo("openi", note="Open-i / Indiana University"),
        DatasetInfo("vindr-cxr"),
        DatasetInfo("brax", note="BRAX (Hospital Israelita Albert Einstein, São Paulo)"),
        DatasetInfo("tb-shenzhen"),
        DatasetInfo("tb-montgomery"),
        DatasetInfo("kaggle-pneumonia-pediatric", note="Guangzhou pediátrico (Kermany 2018)"),
        DatasetInfo(
            "chestx-det",
            ("nih-cxr14",),
            "ChestX-Det (Deepwise): 3578 imagens do NIH ChestX-ray14 renomeadas, caixas e "
            "polígonos de 13 achados por 3 radiologistas "
            "(github Deepwise-AILab/ChestX-Det-Dataset)",
            catalog_limit=(
                "identificação de paciente indisponível; divisão e bootstrap por imagem"
            ),
        ),
        DatasetInfo(
            "tbx11k",
            note=(
                "TBX11K (Liu et al., CVPR 2020; CC BY 4.0): 11.200 RX de hospitais chineses não "
                "nomeados, 512x512; só train+val têm rótulo. Pasta extra/ (outros datasets "
                "públicos) fora. Sobreposição com tb-shenzhen/tb-montgomery: ver "
                "docs/datasheets/tbx11k.md"
            ),
        ),
        DatasetInfo(
            "mendeley-heart",
            note=(
                "Heart Dataset (Jalal et al., Mendeley Data 10.17632/czmn5ypdz5.2; CC BY 4.0): "
                "114 RX PA em NIfTI 512x512, pulmões e coração segmentados por 3 radiologistas; "
                "hospital não declarado (Salahaddin University-Hawler)"
            ),
            catalog_limit=(
                "identificação de paciente indisponível; unidade e bootstrap por imagem; "
                "procedência e aprovação ética não declaradas"
            ),
        ),
        # --- musculoesquelético
        DatasetInfo("fracatlas"),
        DatasetInfo("grazpedwri-dx"),
        DatasetInfo(
            "grazpedwri-dx-sample",
            ("grazpedwri-dx",),
            "amostra local de 400 pacientes (numpy default_rng(0) sobre os 1500 pacientes "
            "do images_part3.zip; DATASET.json do cache)",
        ),
        DatasetInfo(
            "grazpedwri-dx-sample-test30",
            ("grazpedwri-dx-sample",),
            "30% dos pacientes da amostra (ordem sha256 do id), hold-out das sondas GRAZPEDWRI",
        ),
        DatasetInfo("mura"),
        # --- TC / RM
        DatasetInfo("cq500"),
        DatasetInfo(
            "rusche-2023-ich-inhouse",
            note="treino do ICB do TotalSegmentator (Rusche 2023, doi:10.3390/jcm12072631)",
        ),
        DatasetInfo("rsna-ich"),
        # Declarado derivado do KiTS23 pela regra de linhagem pré-registrada no item
        # totalseg-kidney-cysts@kits23: 122 das 489 TC do KiTS23 casam com alguma das 1939
        # TC do TotalSegmentator v3 (NCC em passa-alta >= 0,6). As correspondências se
        # concentram (71 numa única imagem de treino), nenhuma chega a 0,99 e a segunda
        # melhor fica perto da primeira: boa parte é inespecífica. As regras, fixadas
        # antes, prevalecem.
        DatasetInfo(
            "totalsegmentator-ct",
            ("kits23",),
            "TotalSegmentator, TC do Hospital Universitário de Basileia (v3: Zenodo 22688904)",
        ),
        DatasetInfo(
            "usb-thorax-effusion",
            note=(
                "treino do Dataset315 (TotalSegmentator pleural_pericard_effusion): 600 TC "
                "publicadas sem origem por caso (Zenodo 20272295); Sexauer 2022 "
                "(doi:10.1097/RLI.0000000000000869) descreve TC do Hospital Universitário "
                "de Basileia e usa o PleThora só como teste externo"
            ),
        ),
        DatasetInfo(
            "nsclc-radiomics",
            note="TCIA NSCLC-Radiomics (Maastro), TC de planejamento de radioterapia",
        ),
        DatasetInfo(
            "plethora",
            ("nsclc-radiomics",),
            "máscaras de derrame e cavidade torácica (Kiser 2020) sobre TC do NSCLC-Radiomics",
        ),
        # Declarado derivado do CRLM e do MSD Task08 pelas regras de linhagem
        # pré-registradas no item totalseg-liver-lesions@crlm: 22 das 197 TC do CRLM e
        # 21 das 443 do MSD Task08 casam (NCC em passa-alta >= 0,6). As correspondências
        # se concentram em poucas imagens de treino (5 e 7; uma casa com 13 pacientes),
        # com a segunda melhor quase igual à primeira: boa parte é inespecífica. As
        # regras, fixadas antes, prevalecem.
        DatasetInfo(
            "totalseg-liver-lesions-842",
            ("crlm", "msd-task08-hepaticvessel"),
            (
                "treino do Dataset591 (TotalSegmentator liver_lesions): 842 TC publicadas sem "
                "origem por caso (Zenodo 20272572, Hospital Universitário de Basileia); Nicoli "
                "2025 (doi:10.1007/s10278-025-01716-y) descreve outro modelo, MR+TC"
            ),
        ),
        # Treino do liver_lesions_mr: só exames internos de Basileia pelo artigo (Nicoli
        # 2025, Métodos, "Lesion Detection Cohort": laudos do data warehouse clínico,
        # 905 estudos, 750 de treino). Nenhuma base pública declarada.
        DatasetInfo(
            "totalseg-liver-lesions-ct-mr-750",
            note=(
                "treino do Dataset589 (TotalSegmentator liver_lesions_mr): 750 estudos (429 TC, "
                "321 RM) do data warehouse clínico do Hospital Universitário de Basileia "
                "(Nicoli 2025, doi:10.1007/s10278-025-01716-y); conjunto de treino indicado no "
                "README como Zenodo 20272347"
            ),
        ),
        DatasetInfo(
            "openswisshcc",
            note=(
                "OpenSwissHCC (Sci Data 2026, doi:10.1038/s41597-026-08506-3; Zenodo 21992461, "
                "CC BY 4.0): 132 RM multiparamétricas de hepatopatas crônicos do CHUV, Lausanne "
                "(2011-2020), 63 com CHC e lesões segmentadas por fase"
            ),
        ),
        DatasetInfo(
            "mskcc-crlm-2003-2007",
            note=(
                "série de 198 ressecções de metástase hepática de câncer colorretal no MSKCC, "
                "2003-2007 (Simpson 2017, doi:10.1245/s10434-017-5896-1)"
            ),
        ),
        DatasetInfo(
            "crlm",
            ("mskcc-crlm-2003-2007",),
            (
                "TCIA Colorectal-Liver-Metastases (MSKCC; Simpson 2024, "
                "doi:10.1038/s41597-024-02981-2: 'the same data used in' Simpson 2017)"
            ),
        ),
        DatasetInfo(
            "msd-task08-hepaticvessel",
            ("mskcc-crlm-2003-2007",),
            (
                "Medical Segmentation Decathlon Task08 (443 TC portais do MSKCC; Simpson 2019, "
                "arXiv:1902.09063, cita Simpson 2017 entre as fontes; Antonelli 2022, "
                "doi:10.1038/s41467-022-30695-9)"
            ),
        ),
        DatasetInfo(
            "totalseg-kidney-cyst-501",
            ("totalsegmentator-ct",),
            (
                "treino do Dataset789 (TotalSegmentator kidney_cysts, sem asterisco no README): "
                "as 501 formas do dataset_fingerprint.json casam exatamente com TC do "
                "TotalSegmentator v3 (Zenodo 22688904); nenhuma do KiTS23"
            ),
        ),
        DatasetInfo(
            "amos-ct",
            note=(
                "AMOS 2022, 300 TC rotuladas (Longgang District Central Hospital e Longgang "
                "District People's Hospital, Shenzhen, 2018-2021; Zenodo 7262581; licença "
                "conflitante CC BY 4.0 no Zenodo e CC-BY-SA 4.0 no dataset.json)"
            ),
        ),
        DatasetInfo(
            "kits23",
            note=(
                "KiTS23, treino público (M Health Fairview, Universidade de Minnesota, "
                "2010-2022; arXiv:2307.01984), CC BY-NC-SA 4.0"
            ),
        ),
        DatasetInfo("totalsegmentator-mr"),
        DatasetInfo("lidc-idri"),
        DatasetInfo(
            "bluemind-1353",
            ("lidc-idri",),
            (
                "treino do Dataset913 (TotalSegmentator lung_nodules), cedido pela BLUEMIND AI: "
                "1352 casos sem lista pública, 'partly from LIDC-IDRI' segundo o README; o "
                "dataset_fingerprint.json casa ~800 casos com TC do LIDC-IDRI"
            ),
        ),
        DatasetInfo(
            "lndb",
            note=(
                "LNDb (CHUSJ, Porto; Pedrosa 2019, arXiv:1911.08434; Zenodo 8348419), "
                "CC BY-NC-ND 4.0"
            ),
        ),
        DatasetInfo("brats"),
        DatasetInfo(
            "brats-2018",
            ("brats",),
            (
                "treino do bundle MONAI brats_mri_segmentation: os 285 casos rotulados do "
                "treino do BraTS 2018 (split próprio 200/42/43, docs/README.md do bundle); "
                "dados de 19 instituições (Bakas 2018, arXiv:1811.02629, agradecimentos: "
                "CBICA/UPenn, UAB, Heidelberg, Berna, Debrecen, MD Anderson, Washington "
                "University, Tata Memorial e as coleções TCGA-GBM/LGG do TCIA)"
            ),
        ),
        DatasetInfo(
            "waw-glioma",
            note=(
                "WAW-Glioma (Bartnik et al., Medical University of Warsaw; Zenodo 22205631 v3, "
                "CC BY 4.0): 192 adultos com glioma difuso (OMS CNS5 2-4), 152 exames "
                "pré-operatórios co-registrados com máscara; instituição fora das 19 "
                "contribuintes do BraTS 2018; não deriva de outro dataset"
            ),
        ),
        DatasetInfo(
            "lst-ai-inhouse-491",
            note=(
                "treino do LST-AI: 491 pares T1w + FLAIR de pacientes com EM/CIS de um único "
                "centro (TUM, Philips Achieva 3 T; Wiltgen 2024, doi:10.1016/j.nicl.2024.103611); "
                "não público, sem lista de casos"
            ),
        ),
        DatasetInfo(
            "mslesseg",
            note=(
                "MSLesSeg, 75 pacientes de EM e 115 exames (Hospital Garibaldi, Catânia; "
                "figshare 27919209, CC BY 4.0; Guarnera 2025, doi:10.1038/s41597-025-05250-y); "
                "não deriva de outro dataset"
            ),
        ),
        # --- mamografia
        DatasetInfo("cbis-ddsm", ("ddsm",), "subconjunto curado do DDSM"),
        DatasetInfo("ddsm"),
        DatasetInfo("cmmd"),
        DatasetInfo(
            "cdd-cesm",
            note=(
                "CDD-CESM (TCIA, doi:10.7937/29kw-ae92, CC BY 4.0): CESM do National Cancer "
                "Institute, Universidade do Cairo (Egito), jan/2019-fev/2021, 326 pacientes; "
                "imagens de baixa energia (DM) e subtraídas em JPEG; não deriva de outro dataset"
            ),
        ),
        DatasetInfo("vindr-mammo"),
        DatasetInfo("rsna-screening-mammo"),
        DatasetInfo("inbreast"),
        DatasetInfo(
            "mayo-clinic-breast-density",
            note=(
                "treino do bundle MONAI breast_density_classification: PACS da Mayo Clinic "
                "(Flórida), jun-set/2021, FFDM + C-View/I-View + projeções de tomossíntese, "
                "26.411 pacientes (Gupta et al., arXiv:2202.08238 §2; docs/README.md do bundle: "
                "'fine tuned using the Mayo Clinic Data'); não público; nenhum dataset público "
                "citado como dado de treino"
            ),
        ),
        # --- ultrassom / eco
        DatasetInfo("busi"),
        DatasetInfo("bus-bra"),
        DatasetInfo("breast-lesions-usg"),
        DatasetInfo("byra-fatty-liver"),
        DatasetInfo("camus"),
        DatasetInfo("echonet-dynamic"),
        DatasetInfo(
            "liver-lesion-us-7272660",
            note="Annotated Ultrasound Liver images (Xu et al., Zenodo 7272660)",
        ),
        # --- corpora de pré-treino de codificadores e de modelos de fundação
        DatasetInfo(
            "pmc-15m",
            note="PMC-15M: 15 milhões de pares figura-legenda do PubMed Central (BiomedCLIP)",
        ),
        DatasetInfo(
            "medsam2-training-corpus",
            note="bases públicas de US/vídeo do MedSAM2 (Tabela Suplementar 1 não conferida)",
        ),
    )
}

# Datasets cujo termo de uso proíbe ou restringe uso comercial. Um modelo treinado
# em algum deles declara ``license.commercial_use: 'no'`` no manifesto (REQ-188).
NONCOMMERCIAL_TERMS: dict[str, str] = {
    "chexpert": "Stanford Research Use Agreement (não comercial)",
    "camus": "CC BY-NC-SA 4.0",
    "mimic-cxr": "PhysioNet Credentialed Health Data License (uso sob o DUA)",
    "lndb": "CC BY-NC-ND 4.0 (a mais restritiva entre as licenças declaradas no Zenodo)",
    "kits23": "CC BY-NC-SA 4.0",
}

POSSIBLE_OVERLAP: frozenset[frozenset[str]] = frozenset(
    {
        # O dataset_fingerprint.json do Dataset913 tem uma cadeia ordenada de formas e
        # espaçamentos que casa 45 das 78 TC LUNG1 do cache (controles com <= 21):
        # inclusão provável, não demonstrada por imagem.
        frozenset({"bluemind-1353", "nsclc-radiomics"}),
        # O treino do Dataset913 é privado (BlueMind AI, 1352 TC sem lista de casos) e
        # ~550 casos não têm origem identificada; o LNDb é coleção pública de nódulos. A
        # conferência por metadados não achou inclusão, mas não exclui recorte ou
        # reamostragem não isotrópica.
        frozenset({"bluemind-1353", "lndb"}),
        # BUSI não tem id de paciente e tem duplicatas (Pawłowska 2023,
        # DOI 10.1016/j.dib.2023.109247); sua origem (Baheya, Cairo) não exclui
        # sobreposição com outras coleções egípcias públicas.
        frozenset({"busi", "breast-lesions-usg"}),
        # PMC-15M (pré-treino do BiomedCLIP) reúne figuras de artigos de acesso aberto
        # do PubMed Central; artigos que descrevem ou usam estes datasets públicos de US
        # trazem imagens de exemplo com legenda. Sobreposição plausível, não demonstrada.
        *(
            frozenset({"pmc-15m", key})
            for key in (
                "busi",
                "breast-lesions-usg",
                "bus-bra",
                "byra-fatty-liver",
                "liver-lesion-us-7272660",
            )
        ),
        # O artigo do MedSAM2 (arXiv 2504.03600) avalia no CAMUS e chama de hold-out, mas
        # a lista de bases de treino (Tabela Suplementar 1) não foi conferida: não se
        # sabe se pacientes do CAMUS entraram no checkpoint MedSAM2_US_Heart.pt.
        frozenset({"medsam2-training-corpus", "camus"}),
    }
)


def _require(key: str) -> DatasetInfo:
    try:
        return DATASETS[key]
    except KeyError:
        raise EvidenceError(
            f"chave de dataset desconhecida: {key!r}. Registre-a em "
            "radiologyai.evidence.leakage.DATASETS com a sua linhagem — vazamento "
            "nunca é presumido ausente para um dataset sem linhagem declarada."
        ) from None


def catalog_limit(key: str | None) -> str | None:
    """Limitação da coorte que impede usar seus resultados no catálogo."""
    dataset = DATASETS.get(key) if key is not None else None
    return dataset.catalog_limit if dataset is not None else None


def lineage(key: str) -> frozenset[str]:
    """O dataset e tudo de que ele deriva (fecho transitivo)."""
    seen: set[str] = set()
    stack = [key]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        stack.extend(_require(current).derived_from)
    return frozenset(seen)


def selection_overlap(dataset_key: str, selection_data: Iterable[str]) -> tuple[str, ...]:
    """Chaves de seleção cuja linhagem intersecta a do dataset de avaliação (ordenadas).

    Raises:
        EvidenceError: alguma chave fora da tabela.
    """
    evaluated = lineage(dataset_key)
    return tuple(sorted({s for s in selection_data if evaluated & lineage(s)}))


def _training_leakage(evaluated: frozenset[str], train: tuple[str, ...]) -> tuple[Leakage, str]:
    if not train:
        return "possible", "o modelo não declara dados de treino; vazamento não pode ser excluído"
    hits: list[str] = []
    for t in train:
        common = sorted(evaluated & lineage(t))
        if common:
            hits.append(f"{t} (linhagem comum: {', '.join(common)})")
    if hits:
        return "known", "dataset de avaliação compartilha linhagem com o treino: " + "; ".join(hits)
    # O par é procurado na linhagem dos DOIS lados: um treino derivado (ex.: uma cópia
    # limpa de um dataset da tabela) herda a sobreposição plausível da sua origem.
    possible = [
        t
        for t in train
        for tl in lineage(t)
        for e in evaluated
        if frozenset({tl, e}) in POSSIBLE_OVERLAP
    ]
    if possible:
        return "possible", "sobreposição plausível declarada na tabela: " + ", ".join(
            sorted(set(possible))
        )
    return "none", "nenhuma linhagem comum entre avaliação e treino (" + ", ".join(train) + ")"


def assess_training_leakage(dataset_key: str, training_data: Iterable[str]) -> tuple[Leakage, str]:
    """Vazamento só pela linhagem dos dados de TREINO (sem a seleção de modelo).

    Raises:
        EvidenceError: alguma chave (avaliação ou treino) fora da tabela.
    """
    return _training_leakage(lineage(dataset_key), tuple(training_data))


def assess_leakage(
    dataset_key: str,
    training_data: Iterable[str],
    selection_data: Iterable[str] = (),
) -> tuple[Leakage, str]:
    """``(leakage, nota)`` para um dataset de avaliação, o treino e a seleção do modelo.

    ``selection_data`` são as chaves dos datasets em que o modelo (ou o seu
    codificador, hiperparâmetros, pré-processamento) foi **escolhido** comparando
    desempenho. Se a linhagem da avaliação as encontra, o vazamento é ``known``.

    Raises:
        EvidenceError: alguma chave (avaliação, treino ou seleção) fora da tabela.
    """
    evaluated = lineage(dataset_key)
    leakage, note = _training_leakage(evaluated, tuple(training_data))
    reused = selection_overlap(dataset_key, selection_data)
    if not reused:
        return leakage, note
    selection_note = (
        "dataset de avaliação reutilizado na seleção do modelo/codificador "
        f"({', '.join(reused)}): a estimativa é otimista e não é validação externa"
    )
    if leakage == "known":
        return "known", f"{note}; {selection_note}"
    return "known", f"{selection_note}; treino: {note}"
