# NIfTI & DICOM viewer

[![CI](https://github.com/amina-bzd/nifti-viewer/actions/workflows/ci.yml/badge.svg)](https://github.com/amina-bzd/nifti-viewer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A browser viewer for 3D medical images: upload a NIfTI file or a DICOM series and see it in axial, coronal and sagittal views. It has window/level controls and a colour-coded label overlay.

**Live demo:** _add your Streamlit Community Cloud link here after deploying (see below)._

![The viewer showing a synthetic head phantom in three orthogonal views with a lesion overlay](docs/screenshot.png)

## Features

- **NIfTI** (`.nii`, `.nii.gz`, 3D or 4D with a time slider) and **DICOM** series (separate files or one `.zip`, several series per upload, compressed DICOM included).
- **Correct orientation**: every image is reoriented to RAS, so axial, coronal and sagittal mean what they say, whatever order the file stores its voxels in. Anatomical letters (A/P, S/I, R/L) sit on every edge, and there is a radiological / neurological switch.
- **To scale**: anisotropic voxels (for example 0.5 × 0.5 × 3 mm) are drawn with their real proportions.
- **Window/level** with CT presets (brain, subdural, soft tissue, lung, bone) or an automatic 1st–99th percentile window for MRI.
- **Label overlay** from a segmentation mask: filled or outline, adjustable opacity, a pick-list of labels, and a table of voxel counts and volumes in mL.
- **Linked crosshair** across the three views, with the intensity and label under it.
- **Built-in example**: a synthetic head phantom, so the app works without any upload or patient data.
- **Privacy**: patient name, ID and birth date are never shown, only technical tags (modality, series, scanner, spacing).

**Orientation check:** the phantom's lesion sits in the right frontal lobe. In radiological convention it should appear top-left in the axial view, and anterior (left) in the sagittal view. The test suite checks the same property voxel by voxel.

## Run it locally

```bash
git clone https://github.com/amina-bzd/nifti-viewer.git
cd nifti-viewer
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. For real data to try, the MNI152 template or any public dataset from OpenNeuro or TCIA works.

## Deploy for free (Streamlit Community Cloud)

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app**.
3. Pick this repo, branch `main`, main file `app.py`, then deploy.
4. Paste the app URL in the **Live demo** line above and in the repo's *About* box.

Free apps go to sleep after a period without visitors and wake up on the next visit. Upload size is capped at 500 MB in `.streamlit/config.toml`.

> Do not upload identifiable patient data to a public deployment. Files are kept in memory for the session only, but a public app runs on shared infrastructure.

## How it works

| Step | Where | What happens |
|---|---|---|
| Read | `viewer/io.py` | NIfTI read from memory with nibabel. DICOM slices grouped by series, sorted by position along the slice normal, rescaled to real units (e.g. HU), and given an affine built from `ImagePositionPatient`, `ImageOrientationPatient` and `PixelSpacing`. |
| Reorient | `viewer/volume.py` | `nibabel.as_closest_canonical` puts every image in RAS order. Voxel size is taken from the affine. |
| Display | `viewer/display.py` | Each view is a slice plus flips chosen so anterior/superior is up and right/left follows the selected convention. Pixel aspect = row spacing / column spacing. |
| UI | `app.py` | Streamlit sidebar for inputs and display settings; matplotlib renders each view. |

## Tests

```bash
pip install -r requirements-dev.txt
pytest          # 37 tests: orientation, DICOM geometry, windowing, overlay, and a headless run of the app
ruff check .
```

The DICOM tests build small synthetic series in code (written in reverse order, with a marker in one corner). They check slice sorting, spacing, rescaling and that the marker lands in the right anatomical corner.

## Limitations

- Oblique scans are shown along their nearest anatomical axes, not resliced.
- A mask must be on the same voxel grid as the image (the app says so if it is not).
- Multi-frame (enhanced) DICOM loads, but its slice geometry is approximate.

## Project layout

```text
app.py              Streamlit interface
viewer/
  io.py             NIfTI and DICOM loading
  volume.py         Volume container and RAS reorientation
  display.py        view extraction, orientation letters, windowing, overlays
  phantom.py        synthetic example
tests/              unit tests + headless app test
.streamlit/         app config (upload limit, theme)
```

## License

MIT © 2026 Amina Bouzid
