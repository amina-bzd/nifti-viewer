import io
import zipfile

import numpy as np
import pytest

from viewer.io import check_mask_fits, load_nifti, read_dicom_series, series_to_volume

from .helpers import dicom_series, nifti_bytes

LPS_AFFINE = np.diag([-1.0, -2.0, 3.0, 1.0])  # stored as Left-Posterior-Superior


@pytest.mark.parametrize("gz", [False, True])
def test_nifti_is_reoriented_to_ras(gz):
    data = np.zeros((4, 5, 6))
    data[0, 0, 0] = 1.0  # first stored voxel = most Right, most Anterior, most Inferior
    vol = load_nifti(nifti_bytes(data, LPS_AFFINE, gz=gz), "t.nii.gz")
    assert vol.original_orientation == "LPS"
    assert vol.shape3d == (4, 5, 6)
    assert vol.spacing == pytest.approx((1.0, 2.0, 3.0))
    assert np.unravel_index(vol.data.argmax(), vol.data.shape) == (3, 4, 0)


def test_nifti_4d_has_frames():
    data = np.zeros((4, 5, 6, 3))
    data[..., 2] = 7
    vol = load_nifti(nifti_bytes(data, np.eye(4)))
    assert vol.n_frames == 3
    assert vol.frame(2).shape == (4, 5, 6)
    assert vol.frame(2).max() == 7
    assert vol.info["Time points"] == "3"


def test_nifti_labels_are_integers():
    data = np.zeros((4, 4, 4))
    data[1, 1, 1] = 3
    vol = load_nifti(nifti_bytes(data, np.eye(4), labels=True), as_labels=True)
    assert vol.data.dtype == np.int32
    assert set(np.unique(vol.data)) == {0, 3}


def test_garbage_is_rejected():
    with pytest.raises(ValueError, match="not a readable NIfTI"):
        load_nifti(b"definitely not nifti", "bad.nii")


def test_mask_must_match_grid():
    img = load_nifti(nifti_bytes(np.zeros((4, 5, 6)), np.eye(4)))
    good = load_nifti(nifti_bytes(np.zeros((4, 5, 6)), np.eye(4), labels=True), as_labels=True)
    bad = load_nifti(nifti_bytes(np.zeros((4, 5, 7)), np.eye(4), labels=True), as_labels=True)
    shifted_affine = np.eye(4)
    shifted_affine[0, 3] = 20
    shifted = load_nifti(nifti_bytes(np.zeros((4, 5, 6)), shifted_affine, labels=True), as_labels=True)
    assert check_mask_fits(good, img) == []
    assert "differs" in check_mask_fits(bad, img)[0]
    assert "positions" in check_mask_fits(shifted, img)[0]


def test_dicom_series_geometry_values_and_orientation():
    series = read_dicom_series(dicom_series(n=5))
    assert len(series) == 1
    vol = series_to_volume(series[0])
    # stored (rows=4, cols=6, 5 slices) → RAS grid (cols, rows, slices)
    assert vol.shape3d == (6, 4, 5)
    assert vol.spacing == pytest.approx((0.7, 0.5, 2.0))
    assert vol.original_orientation == "LPS"
    # rescale applied: slice k is 10·k HU; slices sorted inferior → superior
    assert vol.data[2, 2, :].tolist() == pytest.approx([0, 10, 20, 30, 40])
    # marker = right, anterior, superior corner → highest index on every RAS axis
    assert np.unravel_index(vol.data.argmax(), vol.data.shape) == (5, 3, 4)


def test_dicom_info_never_shows_patient_identifiers():
    vol = series_to_volume(read_dicom_series(dicom_series(n=3))[0])
    shown = " ".join(f"{k} {v}" for k, v in vol.info.items())
    assert "SECRET-123" not in shown and "Test^Patient" not in shown
    assert vol.info["Modality"] == "CT"


def test_dicom_zip_and_junk_files():
    files = dicom_series(n=4)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files:
            zf.writestr(f"study/{name}", data)
        zf.writestr("study/README.txt", "not an image")
    series = read_dicom_series([("study.zip", buf.getvalue()), ("notes.txt", b"hello")])
    assert len(series) == 1
    assert len(series[0].datasets) == 4


def test_dicom_series_are_grouped():
    files = dicom_series(n=3, series_uid="1.2.3") + dicom_series(n=5, series_uid="1.2.4")
    series = read_dicom_series(files)
    assert [len(s.datasets) for s in series] == [5, 3]  # largest first
    assert "5 file(s)" in series[0].label


def test_single_slice_dicom():
    vol = series_to_volume(read_dicom_series(dicom_series(n=1))[0])
    assert vol.shape3d == (6, 4, 1)
    assert vol.spacing[2] == pytest.approx(2.0)  # from SliceThickness


def test_compressed_dicom_is_decoded():
    import pydicom
    from pydicom.uid import RLELossless

    files = []
    for name, data in dicom_series(n=3):
        ds = pydicom.dcmread(io.BytesIO(data))
        ds.compress(RLELossless)
        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        files.append((name, buf.getvalue()))
    vol = series_to_volume(read_dicom_series(files)[0])
    assert vol.data[2, 2, :].tolist() == pytest.approx([0, 10, 20])
    assert vol.data.max() == 3000
