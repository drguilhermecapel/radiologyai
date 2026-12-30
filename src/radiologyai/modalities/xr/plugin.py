"""Plugin de radiografia (CR/DX).

Escopo declarado em REG-01 §2 (v1): tórax, incidência frontal (PA/AP), adultos.
Perfil, incidências especiais e população pediátrica estão FORA do escopo e são
recusados por :meth:`XRPlugin.validate`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from radiologyai.errors import UnsupportedInputError
from radiologyai.io.metadata import PROJECTION_ISSUE_TEXT, chest_projection_issue
from radiologyai.modalities.base import Dimensionality, ModalityPlugin, ValidationReport

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from radiologyai.io.metadata import StudyMetadata

ACCEPTED_VIEWS: frozenset[str] = frozenset({"PA", "AP"})
MIN_AGE_YEARS: float = 18.0
MIN_DIMENSION: int = 224
VALID_LATERALITY: frozenset[str] = frozenset({"L", "R"})
VALID_IMAGE_LATERALITY: frozenset[str] = frozenset({"L", "R", "U", "B"})


class XRPlugin(ModalityPlugin):
    """Radiografia computadorizada/digital."""

    code: ClassVar[str] = "XR"
    accepted_modalities: ClassVar[frozenset[str]] = frozenset({"CR", "DX"})
    dimensionality: ClassVar[Dimensionality] = "2d"
    implemented: ClassVar[bool] = True

    def validate(self, metadata: StudyMetadata) -> ValidationReport:
        """Gate de escopo — controle de risco para o perigo H-03.

        Recusa, em vez de degradar, quando a entrada está fora do uso pretendido.
        Idade ausente **não** é motivo de recusa (é comum em DICOM anonimizado);
        idade presente e abaixo de 18 anos é.
        """
        reasons: list[str] = []

        if metadata.modality.upper() not in self.accepted_modalities:
            reasons.append(f"modalidade {metadata.modality!r} não é CR nem DX")

        view = (metadata.view_position or "").upper()
        if view and view not in ACCEPTED_VIEWS:
            reasons.append(f"incidência {view!r} fora do escopo; aceitas: {sorted(ACCEPTED_VIEWS)}")

        # REQ-207: sem ViewPosition, um perfil ou uma imagem subtraída passaria despercebido.
        issue = chest_projection_issue(metadata)
        if issue is not None:
            reasons.append(PROJECTION_ISSUE_TEXT[issue])

        age = metadata.patient_age_years
        if age is not None and age < MIN_AGE_YEARS:
            reasons.append(f"paciente com {age:.1f} anos; população pediátrica está fora do escopo")

        if metadata.rows is not None and metadata.rows < MIN_DIMENSION:
            reasons.append(f"altura {metadata.rows}px abaixo do mínimo {MIN_DIMENSION}px")
        if metadata.columns is not None and metadata.columns < MIN_DIMENSION:
            reasons.append(f"largura {metadata.columns}px abaixo do mínimo {MIN_DIMENSION}px")

        if metadata.is_multiframe:
            reasons.append("imagem multiframe não é esperada em radiografia")
        lat = metadata.laterality
        if lat is not None and lat not in VALID_LATERALITY:
            reasons.append(f"lateralidade DICOM inválida: {lat!r}")

        img_lat = metadata.image_laterality
        if img_lat is not None and img_lat not in VALID_IMAGE_LATERALITY:
            reasons.append(f"lateralidade de imagem DICOM inválida: {img_lat!r}")

        if lat in VALID_LATERALITY and img_lat in VALID_IMAGE_LATERALITY and lat != img_lat:
            reasons.append(f"conflito de lateralidade DICOM: {lat!r} vs {img_lat!r}")

        return ValidationReport(accepted=not reasons, modality=self.code, reasons=tuple(reasons))

    def preprocess(
        self,
        array: npt.NDArray[np.floating[Any]],
        metadata: StudyMetadata,
    ) -> npt.NDArray[np.float32]:
        """Normaliza para [0, 1] pela faixa do formato, como na avaliação dos modelos (REQ-209).

        Nunca pelo mínimo e máximo da imagem: esticar o contraste por exame muda a
        entrada em relação à medição de onde vêm os limiares.

        Não quantiza para uint8 em momento algum — esse era o defeito do legado.
        O redimensionamento para a resolução do modelo é responsabilidade do
        backend, que conhece a ``input_shape`` declarada no model card.
        """
        import numpy as np

        arr = np.asarray(array, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"radiografia deve ser 2D, recebido shape {arr.shape}")

        if metadata.value_range is None:
            raise UnsupportedInputError(
                "faixa de valores do formato desconhecida (BitsStored ausente ou inválido)"
            )
        lo, hi = metadata.value_range
        if not np.isfinite(arr).all():
            raise UnsupportedInputError("imagem com pixels não finitos")
        tolerance = 1e-3 * (hi - lo)
        if float(arr.min()) < lo - tolerance or float(arr.max()) > hi + tolerance:
            raise UnsupportedInputError(
                f"pixels fora da faixa do formato [{lo:g}, {hi:g}]; nada é recortado em silêncio"
            )
        return np.asarray(np.clip((arr - lo) / (hi - lo), 0.0, 1.0), dtype=np.float32)
