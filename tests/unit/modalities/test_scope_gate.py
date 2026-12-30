"""Gate de escopo — o controle de risco para o perigo H-03.

Este é o teste que o sistema legado reprovaria: lá, uma incidência lateral ou
um exame pediátrico caíam em `_analyze_image_fallback()` e recebiam um escore
de patologia calculado por heurística de OpenCV.
"""

from __future__ import annotations

import pytest

from radiologyai.errors import OutOfScopeError
from radiologyai.io.metadata import extract_metadata
from radiologyai.modalities import available_modalities, resolve
from radiologyai.modalities.xr import XRPlugin


@pytest.mark.requirement("REQ-042")
class TestXRScopeGate:
    def test_frontal_adult_accepted(self, cr_dataset):
        report = XRPlugin().validate(extract_metadata(cr_dataset))
        assert report.accepted, report.reasons

    def test_lateral_view_rejected(self, lateral_dataset):
        report = XRPlugin().validate(extract_metadata(lateral_dataset))
        assert not report.accepted
        assert any("incidência" in r for r in report.reasons)

    def test_pediatric_rejected(self, pediatric_dataset):
        report = XRPlugin().validate(extract_metadata(pediatric_dataset))
        assert not report.accepted
        assert any("pediátrica" in r for r in report.reasons)

    def test_wrong_modality_rejected(self, ct_dataset):
        report = XRPlugin().validate(extract_metadata(ct_dataset))
        assert not report.accepted

    def test_rejection_raises_not_degrades(self, lateral_dataset):
        """Recusa é exceção, nunca uma predição degradada."""
        report = XRPlugin().validate(extract_metadata(lateral_dataset))
        with pytest.raises(OutOfScopeError, match="fora do uso pretendido"):
            report.raise_if_rejected()

    def test_accepted_report_does_not_raise(self, cr_dataset):
        XRPlugin().validate(extract_metadata(cr_dataset)).raise_if_rejected()

    def test_missing_age_is_not_a_rejection(self, cr_dataset):
        """Idade ausente é comum em DICOM anonimizado e não deve recusar."""
        del cr_dataset.PatientAge
        report = XRPlugin().validate(extract_metadata(cr_dataset))
        assert report.accepted, report.reasons

    def test_too_small_image_rejected(self, cr_dataset):
        cr_dataset.Rows = 64
        cr_dataset.Columns = 64
        report = XRPlugin().validate(extract_metadata(cr_dataset))
        assert not report.accepted
        assert any("mínimo" in r for r in report.reasons)


class TestRegistry:
    def test_all_four_modalities_registered(self):
        codes = {p.code for p in available_modalities().values()}
        assert codes == {"XR", "CT", "MR", "US", "MG"}

    def test_resolve_by_dicom_modality(self):
        assert resolve("CR").code == "XR"
        assert resolve("DX").code == "XR"
        assert resolve("CT").code == "CT"

    def test_resolve_is_case_insensitive(self):
        assert resolve("cr").code == "XR"

    def test_unknown_modality_raises(self):
        with pytest.raises(OutOfScopeError, match="não suportada"):
            resolve("XA")

    def test_every_registered_modality_is_implemented(self):
        """Plugin registrado sem implementação real não pode existir (regra de ouro)."""
        for plugin in available_modalities().values():
            assert plugin.implemented is True, plugin.code

    def test_3d_modalities_declare_dimensionality(self):
        """O caminho 3D existe no sistema de tipos desde a Fase 1."""
        by_code = {p.code: p for p in available_modalities().values()}
        assert by_code["CT"].dimensionality == "3d"
        assert by_code["MR"].dimensionality == "3d"
        assert by_code["US"].dimensionality == "cine"
        assert by_code["XR"].dimensionality == "2d"


class TestImplementedCT:
    def test_ct_validate_does_not_report_unimplemented(self, ct_dataset):
        report = resolve("CT").validate(extract_metadata(ct_dataset))
        assert not any("não implementada" in r for r in report.reasons)


@pytest.mark.requirement("REQ-043")
class TestXRLaterality:
    def test_laterality_propagated_from_dicom(self, cr_dataset):
        cr_dataset.Laterality = "R"
        cr_dataset.ImageLaterality = "R"
        meta = extract_metadata(cr_dataset)
        assert meta.laterality == "R"
        assert meta.image_laterality == "R"
        report = XRPlugin().validate(meta)
        assert report.accepted, report.reasons

    def test_conflicting_laterality_rejected(self, cr_dataset):
        cr_dataset.Laterality = "L"
        cr_dataset.ImageLaterality = "R"
        report = XRPlugin().validate(extract_metadata(cr_dataset))
        assert not report.accepted
        assert any("conflito de lateralidade" in r for r in report.reasons)

    def test_invalid_laterality_rejected(self, cr_dataset):
        cr_dataset.ImageLaterality = "X"
        report = XRPlugin().validate(extract_metadata(cr_dataset))
        assert not report.accepted
        assert any("lateralidade" in r for r in report.reasons)

    def test_preprocess_preserves_horizontal_orientation(self, cr_dataset):
        import numpy as np

        img = np.zeros((256, 256), dtype=np.float32)
        img[:, :128] = 100.0
        out = XRPlugin().preprocess(img, extract_metadata(cr_dataset))
        assert float(out[:, :128].mean()) > float(out[:, 128:].mean())


@pytest.mark.requirement("REQ-209")
class TestSameScaleAsEvaluation:
    """A rota /analyze entrega ao modelo a mesma escala com que os limiares foram medidos."""

    @pytest.mark.parametrize("photometric", ["MONOCHROME1", "MONOCHROME2"])
    def test_preprocess_matches_analysis_path(self, cr_dataset, tmp_path, photometric):
        import numpy as np

        from radiologyai.analysis.adapters.xr_common import xrv_normalize
        from radiologyai.analysis.imaging import load_dicom
        from radiologyai.io.reader import read_dicom, to_pixel_array

        cr_dataset.PhotometricInterpretation = photometric
        pixels = np.linspace(500, 2500, 512 * 512).reshape(512, 512).astype(np.uint16)
        cr_dataset.PixelData = pixels.tobytes()
        path = tmp_path / "rx.dcm"
        cr_dataset.save_as(path, enforce_file_format=True)
        ds = read_dicom(path)
        out = XRPlugin().preprocess(to_pixel_array(ds), extract_metadata(ds))
        assert np.allclose(out * 2048 - 1024, xrv_normalize(load_dicom(path)), atol=1e-2)
        assert float(out.min()) > 0.05
        assert float(out.max()) < 0.95

    def test_unknown_or_exceeded_range_is_refused(self, cr_dataset):
        import numpy as np

        from radiologyai.errors import UnsupportedInputError

        meta = extract_metadata(cr_dataset)
        with pytest.raises(UnsupportedInputError, match="fora da faixa"):
            XRPlugin().preprocess(np.full((256, 256), 1e6), meta)
        with pytest.raises(UnsupportedInputError, match="desconhecida"):
            XRPlugin().preprocess(
                np.zeros((256, 256)), meta.model_copy(update={"value_range": None})
            )

    @pytest.mark.parametrize("photometric", ["MONOCHROME1", "MONOCHROME2"])
    def test_modality_lut_sequence_reaches_the_model(self, cr_dataset, tmp_path, photometric):
        import numpy as np
        from pydicom.dataset import Dataset
        from pydicom.sequence import Sequence

        from radiologyai.analysis.adapters.xr_common import xrv_normalize
        from radiologyai.analysis.imaging import load_dicom
        from radiologyai.io.reader import read_dicom, to_pixel_array

        for tag in ("RescaleSlope", "RescaleIntercept", "RescaleType"):
            if tag in cr_dataset:
                delattr(cr_dataset, tag)
        item = Dataset()
        item.LUTDescriptor = [4096, 0, 16]
        curve = np.linspace(0, 60000, 4096) ** 2 / 60000
        item.LUTData = curve.astype(np.uint16).tobytes()
        item.ModalityLUTType = "US"
        cr_dataset.ModalityLUTSequence = Sequence([item])
        cr_dataset.PhotometricInterpretation = photometric
        path = tmp_path / "lut.dcm"
        cr_dataset.save_as(path, enforce_file_format=True)
        ds = read_dicom(path)
        out = XRPlugin().preprocess(to_pixel_array(ds), extract_metadata(ds))
        assert np.allclose(out * 2048 - 1024, xrv_normalize(load_dicom(path)), atol=1e-2)

    def test_empty_rescale_is_refused_not_guessed(self, cr_dataset):
        from radiologyai.errors import InvalidDICOMError
        from radiologyai.io.reader import to_pixel_array

        cr_dataset.RescaleSlope = None
        cr_dataset.RescaleIntercept = None
        assert extract_metadata(cr_dataset).value_range is None
        with pytest.raises(InvalidDICOMError, match="Modality LUT"):
            to_pixel_array(cr_dataset)
