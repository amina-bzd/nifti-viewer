"""Builders for small synthetic DICOM and NIfTI files used in the tests."""

from __future__ import annotations

import io

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


def dicom_slice(
    k: int,
    series_uid: str,
    rows: int = 4,
    cols: int = 6,
    pixel_spacing=(0.5, 0.7),
    dz: float = 2.0,
    marker: bool = False,
) -> bytes:
    """One axial CT slice. Stored values = HU + 1024; slice k has HU = 10·k everywhere.

    With ``marker`` the pixel at row 0, column 0 is set to 3000 HU. For a standard
    axial slice that pixel is the patient's most right and most anterior point.
    """
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = series_uid
    ds.Modality = "CT"
    ds.SeriesDescription = "synthetic head"
    ds.PatientName = "Test^Patient"
    ds.PatientID = "SECRET-123"
    ds.Rows, ds.Columns = rows, cols
    ds.PixelSpacing = list(pixel_spacing)
    ds.SliceThickness = dz
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0.0, 0.0, k * dz]
    ds.InstanceNumber = k + 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.RescaleSlope = 1
    ds.RescaleIntercept = -1024

    arr = np.full((rows, cols), 1024 + 10 * k, dtype=np.int16)
    if marker:
        arr[0, 0] = 1024 + 3000
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def dicom_series(n: int = 5, series_uid: str | None = None, **kw) -> list[tuple[str, bytes]]:
    """A series of ``n`` slices, returned in reverse order to test sorting. Marker on the top slice."""
    uid = series_uid or generate_uid()
    files = [(f"IM{k:04d}.dcm", dicom_slice(k, uid, marker=(k == n - 1), **kw)) for k in range(n)]
    return files[::-1]


def nifti_bytes(data: np.ndarray, affine: np.ndarray, gz: bool = False, labels: bool = False) -> bytes:
    import gzip

    dtype = np.int16 if labels else np.float32
    raw = nib.Nifti1Image(data.astype(dtype), affine).to_bytes()
    return gzip.compress(raw) if gz else raw
