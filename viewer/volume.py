"""The in-memory volume every loader returns."""

from __future__ import annotations

from dataclasses import dataclass, field

import nibabel as nib
import numpy as np


@dataclass
class Volume:
    """An image in RAS+ voxel order: axis 0 → patient Right, 1 → Anterior, 2 → Superior.

    ``data`` is 3D (X, Y, Z) or 4D (X, Y, Z, T). ``spacing`` is the voxel size in mm
    along X, Y and Z.
    """

    data: np.ndarray
    affine: np.ndarray
    spacing: tuple[float, float, float]
    source: str
    original_orientation: str
    info: dict[str, str] = field(default_factory=dict)

    @property
    def shape3d(self) -> tuple[int, int, int]:
        return tuple(int(n) for n in self.data.shape[:3])

    @property
    def n_frames(self) -> int:
        return 1 if self.data.ndim == 3 else int(self.data.shape[3])

    def frame(self, t: int = 0) -> np.ndarray:
        """The 3D array at time point ``t`` (always 0 for 3D images)."""
        return self.data if self.data.ndim == 3 else self.data[..., t]


def from_nifti_image(
    image: nib.spatialimages.SpatialImage, source: str, info=None, as_labels=False
) -> Volume:
    """Reorient any nibabel image to RAS+ and wrap it as a Volume."""
    original = "".join(nib.aff2axcodes(image.affine))
    canonical = nib.as_closest_canonical(image)
    if as_labels:
        data = np.rint(np.asanyarray(canonical.dataobj)).astype(np.int32)
    else:
        data = canonical.get_fdata(dtype=np.float32)
    while data.ndim > 4:  # e.g. 5D NIfTI with a singleton dimension
        data = data[..., 0]
    if data.ndim == 2:
        data = data[:, :, np.newaxis]
    # Voxel size = length of each affine column (exact for oblique scans too).
    zooms = np.sqrt((canonical.affine[:3, :3] ** 2).sum(axis=0))
    spacing = tuple(float(s) if s > 0 else 1.0 for s in zooms)
    return Volume(
        data=data,
        affine=canonical.affine,
        spacing=spacing,
        source=source,
        original_orientation=original,
        info=dict(info or {}),
    )
