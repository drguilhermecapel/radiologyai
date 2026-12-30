"""Prepara o que o teste ponta a ponta usa no CI: pesos reais e um RX público em DICOM.

O RX é o ``CHNCXR_0001_0`` do conjunto de Shenzhen, baixado da NLM e conferido por sha256. Os
termos do conjunto pedem para não redistribuir: o arquivo, o DICOM e as capturas de tela não
entram no repositório, em cache nem em artefato. O cabeçalho DICOM é sintético.

Uso: ``python tests/e2e/prepare_assets.py DIR`` cria ``DIR/weights`` e ``DIR/cxr.dcm``.
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

URL = (
    "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
    "Shenzhen-Hospital-CXR-Set/CXR_png/CHNCXR_0001_0.png"
)
SHA256 = "e464a828425fe77ecebfcae955db4f9b9f1cf608a3fcb69a30e33a99eabd9459"
#: O modelo analisado e os dois portões de que ele depende (incidência e fora de distribuição).
MODELS = ("xrv-densenet121-res224-pc", "xrv-view-xinario", "xrv-ae-ood")


def download() -> bytes:
    import httpx

    transport = httpx.HTTPTransport(retries=3)
    with httpx.Client(transport=transport, timeout=60, follow_redirects=True) as client:
        data = client.get(URL).raise_for_status().content
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"sha256 do RX divergente: {digest}")
    return data


def write_dicom(png: bytes, target: Path) -> None:
    import numpy as np
    from PIL import Image
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import (
        DigitalXRayImageStorageForPresentation,
        ExplicitVRLittleEndian,
        generate_uid,
    )

    image = Image.open(io.BytesIO(png)).convert("L")
    image.thumbnail((1500, 1500))
    pixels = np.asarray(image)
    ds = Dataset()
    ds.SOPClassUID = DigitalXRayImageStorageForPresentation
    ds.SOPInstanceUID, ds.SeriesInstanceUID, ds.StudyInstanceUID = (
        generate_uid() for _ in range(3)
    )
    ds.PatientID, ds.PatientName = "E2E", "TESTE^SINTETICO"
    ds.Modality, ds.BodyPartExamined, ds.ViewPosition = "DX", "CHEST", "PA"
    ds.PresentationIntentType = "FOR PRESENTATION"
    ds.PhotometricInterpretation, ds.SamplesPerPixel = "MONOCHROME2", 1
    ds.Rows, ds.Columns = pixels.shape
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = pixels.tobytes() + b"\0" * (pixels.size % 2)
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.save_as(target, enforce_file_format=True)


def main() -> int:
    from radiologyai.analysis.registry import Registry

    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_dicom(download(), out / "cxr.dcm")
    registry = Registry(weights_dir=out / "weights")
    for model in MODELS:
        registry.pull(model)
        print(f"pesos conferidos: {model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
