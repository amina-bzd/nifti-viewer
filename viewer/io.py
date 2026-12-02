"""Loading NIfTI files and DICOM series from uploaded bytes."""

from __future__ import annotations

import gzip
import io
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import nibabel as nib
import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

from .volume import Volume, from_nifti_image

# ---------------------------------------------------------------- NIfTI


def load_nifti(data: bytes, name: str = "image.nii.gz", as_labels: bool = False) -> Volume:
    """Read a .nii or .nii.gz file from bytes and reorient it to RAS+."""
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    image = None
    for cls in (nib.Nifti1Image, nib.Nifti2Image):
        try:
            image = cls.from_bytes(raw)
            break
        except Exception:  # noqa: BLE001 - try the next format
            continue
    if image is None:
        raise ValueError(f"{name} is not a readable NIfTI file")
    info = {"File": name, "Data type": str(image.get_data_dtype())}
    vol = from_nifti_image(image, source="NIfTI", info=info, as_labels=as_labels)
    if vol.n_frames > 1:
        vol.info["Time points"] = str(vol.n_frames)
    return vol


def check_mask_fits(mask: Volume, image: Volume, tol_mm: float = 1.0) -> list[str]:
    """Problems that stop a mask from being overlaid on an image (empty list = fine)."""
    if mask.shape3d != image.shape3d:
        return [f"Mask grid {mask.shape3d} differs from image grid {image.shape3d}."]
    warnings = []
    if not np.allclose(mask.affine, image.affine, atol=tol_mm):
        warnings.append("Mask and image have the same grid size but different positions in space.")
    return warnings


# ---------------------------------------------------------------- DICOM

# Technical tags only: patient identifiers are never read into the app's display.
_DICOM_INFO_TAGS = (
    ("Modality", "Modality"),
    ("Series", "SeriesDescription"),
    ("Manufacturer", "Manufacturer"),
    ("Model", "ManufacturerModelName"),
    ("Slice thickness (mm)", "SliceThickness"),
    ("Field strength (T)", "MagneticFieldStrength"),
    ("kVp", "KVP"),
)


@dataclass
class DicomSeries:
    uid: str
    description: str
    datasets: list[pydicom.Dataset]

    @property
    def label(self) -> str:
        modality = getattr(self.datasets[0], "Modality", "?")
        return f"{modality} · {self.description or 'no description'} · {len(self.datasets)} file(s)"


def _expand(files: Iterable[tuple[str, bytes]]) -> Iterable[tuple[str, bytes]]:
    """Yield (name, bytes) pairs, unpacking any zip archive."""
    for name, data in files:
        if name.lower().endswith(".zip") or data[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for member in zf.infolist():
                    if not member.is_dir() and not member.filename.startswith("__MACOSX"):
                        yield member.filename, zf.read(member)
        else:
            yield name, data


def read_dicom_series(files: Iterable[tuple[str, bytes]]) -> list[DicomSeries]:
    """Group uploaded DICOM files (or zips of them) by series. Non-image files are skipped."""
    groups: dict[str, list[pydicom.Dataset]] = defaultdict(list)
    for _, data in _expand(files):
        try:
            ds = pydicom.dcmread(io.BytesIO(data), force=True)
        except (InvalidDicomError, EOFError, ValueError, TypeError, AttributeError):
            continue
        if "PixelData" not in ds:
            continue
        groups[str(getattr(ds, "SeriesInstanceUID", "unknown"))].append(ds)
    series = [
        DicomSeries(uid, str(getattr(dss[0], "SeriesDescription", "")), dss) for uid, dss in groups.items()
    ]
    return sorted(series, key=lambda s: -len(s.datasets))


def _to_float(ds: pydicom.Dataset) -> np.ndarray:
    """Pixel data in real units (e.g. Hounsfield units), RGB converted to grey."""
    arr = ds.pixel_array.astype(np.float32)
    if int(getattr(ds, "SamplesPerPixel", 1)) == 3:
        arr = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    return arr * slope + intercept


def series_to_volume(series: DicomSeries) -> Volume:
    """Stack a DICOM series into a volume with a correct affine, reoriented to RAS+."""
    datasets = series.datasets
    first = datasets[0]
    notes: dict[str, str] = {}

    frames = int(getattr(first, "NumberOfFrames", 1) or 1)
    if len(datasets) == 1 and frames > 1:
        # Multi-frame object: frames become slices; geometry may be approximate.
        stack = _to_float(first)  # frames × rows × cols
        positions = None
        notes["Note"] = "Multi-frame file: slice geometry is approximate"
    else:
        datasets = _sort_slices(datasets)
        stack = np.stack([_to_float(ds) for ds in datasets])
        positions = [getattr(ds, "ImagePositionPatient", None) for ds in datasets]
        if any(p is None for p in positions):
            positions = None

    iop = np.array(getattr(first, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0]), dtype=float)
    row_cos, col_cos = iop[:3], iop[3:]
    normal = np.cross(row_cos, col_cos)
    pixel_spacing = [float(v) for v in getattr(first, "PixelSpacing", [1.0, 1.0])]
    row_step, col_step = pixel_spacing  # between rows, between columns (mm)

    n = stack.shape[0]
    if positions is not None and n > 1:
        p = np.array(positions, dtype=float)
        slice_vec = (p[-1] - p[0]) / (n - 1)
        gaps = np.diff(p @ normal)
        if np.ptp(gaps) > 0.01 * max(abs(np.median(gaps)), 1e-6):
            notes["Warning"] = "Uneven slice spacing: distances along the slice axis are approximate"
        origin = p[0]
    else:
        thickness = float(
            getattr(first, "SpacingBetweenSlices", 0) or getattr(first, "SliceThickness", 1) or 1
        )
        slice_vec = normal * thickness
        origin = np.array(getattr(first, "ImagePositionPatient", [0, 0, 0]), dtype=float)

    affine_lps = np.eye(4)
    affine_lps[:3, 0] = row_cos * col_step  # voxel index i runs along a row (column index)
    affine_lps[:3, 1] = col_cos * row_step  # voxel index j runs down a column (row index)
    affine_lps[:3, 2] = slice_vec
    affine_lps[:3, 3] = origin
    affine_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_lps

    # stack is (slice, row, col) → voxel order (col, row, slice) to match the affine.
    volume = np.ascontiguousarray(stack.transpose(2, 1, 0))
    image = nib.Nifti1Image(volume, affine_ras)

    info = {label: str(getattr(first, tag)) for label, tag in _DICOM_INFO_TAGS if tag in first}
    info["Files in series"] = str(len(series.datasets))
    info.update(notes)
    return from_nifti_image(image, source="DICOM", info=info)


def _sort_slices(datasets: list[pydicom.Dataset]) -> list[pydicom.Dataset]:
    """Order slices along the scan direction (position on the slice normal, else InstanceNumber)."""
    first = datasets[0]
    if all("ImagePositionPatient" in ds for ds in datasets) and "ImageOrientationPatient" in first:
        iop = np.array(first.ImageOrientationPatient, dtype=float)
        normal = np.cross(iop[:3], iop[3:])
        return sorted(
            datasets, key=lambda ds: float(np.dot(np.array(ds.ImagePositionPatient, float), normal))
        )
    return sorted(datasets, key=lambda ds: int(getattr(ds, "InstanceNumber", 0) or 0))
