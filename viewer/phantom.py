"""A synthetic head phantom, so the app works with no upload and no patient data."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .volume import Volume

PHANTOM_LABELS = {1: "brain", 2: "ventricles", 3: "lesion"}


def _ellipsoid(shape, centre, radii):
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radii, strict=True)) <= 1.0


def make_phantom(shape=(96, 112, 80), spacing=(1.0, 1.0, 1.5), seed=0) -> tuple[Volume, Volume]:
    """MRI-like head phantom and its label mask, both in RAS+ order.

    The lesion sits in the right frontal lobe (high X, high Y), which makes the
    orientation easy to check: with radiological convention it appears on the
    left of the axial view, near the top.
    """
    rng = np.random.default_rng(seed)
    cx, cy, cz = (n / 2 for n in shape)
    head = _ellipsoid(shape, (cx, cy, cz), (40, 50, 34))
    brain = _ellipsoid(shape, (cx, cy, cz + 1), (35, 45, 29))
    ventricles = _ellipsoid(shape, (cx - 6, cy, cz + 2), (3, 14, 7)) | _ellipsoid(
        shape, (cx + 6, cy, cz + 2), (3, 14, 7)
    )
    lesion = _ellipsoid(shape, (cx + 17, cy + 22, cz + 8), (6, 6, 5))

    image = np.zeros(shape, np.float32)
    image[head] = 900  # scalp and skull
    image[brain] = 600  # brain tissue
    image[ventricles] = 200  # cerebrospinal fluid
    image[lesion & brain] = 1100  # bright lesion
    image = ndimage.gaussian_filter(image, 0.8) + rng.normal(0, 25, shape).astype(np.float32)

    mask = np.zeros(shape, np.int32)
    mask[brain] = 1
    mask[ventricles] = 2
    mask[lesion & brain] = 3

    affine = np.diag([*spacing, 1.0])
    info = {"Description": "Synthetic head phantom (no patient data)"}
    vol = Volume(image, affine, tuple(spacing), "Example", "RAS", info)
    seg = Volume(mask, affine, tuple(spacing), "Example", "RAS", {"Labels": str(PHANTOM_LABELS)})
    return vol, seg
