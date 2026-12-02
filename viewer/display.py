"""Turning a RAS+ volume into correctly oriented 2D views.

Screen conventions (the same as ITK-SNAP and most PACS viewers):
- axial:    anterior at the top, viewed from the feet
- coronal:  superior at the top, viewed from the front
- sagittal: superior at the top, anterior on the left
Radiological convention puts the patient's right on the screen's left in the axial
and coronal views; neurological convention mirrors them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VIEWS = ("axial", "coronal", "sagittal")
_PLUS = ("R", "A", "S")  # letter at the + end of each RAS axis
_MINUS = ("L", "P", "I")


@dataclass(frozen=True)
class ViewSpec:
    slice_axis: int  # axis the slider moves along
    row_axis: int  # volume axis shown top → bottom
    row_flip: bool
    col_axis: int  # volume axis shown left → right
    col_flip: bool


def view_spec(view: str, radiological: bool = True) -> ViewSpec:
    if view == "axial":
        return ViewSpec(2, 1, True, 0, radiological)
    if view == "coronal":
        return ViewSpec(1, 2, True, 0, radiological)
    if view == "sagittal":
        return ViewSpec(0, 2, True, 1, True)
    raise ValueError(f"Unknown view {view!r}; choose from {VIEWS}")


def extract_slice(data: np.ndarray, view: str, index: int, radiological: bool = True) -> np.ndarray:
    """2D array for one slice, already oriented for display (row 0 = top of the screen)."""
    spec = view_spec(view, radiological)
    plane = np.take(data, index, axis=spec.slice_axis)
    remaining = [a for a in range(3) if a != spec.slice_axis]
    if remaining[0] != spec.row_axis:
        plane = plane.T
    if spec.row_flip:
        plane = plane[::-1, :]
    if spec.col_flip:
        plane = plane[:, ::-1]
    return plane


def screen_position(
    view: str, ijk: tuple[int, int, int], shape: tuple[int, int, int], radiological: bool = True
) -> tuple[int, int]:
    """(column, row) on screen where voxel ``ijk`` appears in this view."""
    spec = view_spec(view, radiological)
    row = ijk[spec.row_axis]
    col = ijk[spec.col_axis]
    if spec.row_flip:
        row = shape[spec.row_axis] - 1 - row
    if spec.col_flip:
        col = shape[spec.col_axis] - 1 - col
    return col, row


def pixel_aspect(view: str, spacing: tuple[float, float, float]) -> float:
    """Height/width of one screen pixel, so anisotropic voxels are drawn to scale."""
    spec = view_spec(view)
    return spacing[spec.row_axis] / spacing[spec.col_axis]


def edge_labels(view: str, radiological: bool = True) -> dict[str, str]:
    """Anatomical direction at each screen edge, e.g. {'top': 'A', 'left': 'R', ...}."""
    spec = view_spec(view, radiological)
    top = _PLUS[spec.row_axis] if spec.row_flip else _MINUS[spec.row_axis]
    bottom = _MINUS[spec.row_axis] if spec.row_flip else _PLUS[spec.row_axis]
    left = _PLUS[spec.col_axis] if spec.col_flip else _MINUS[spec.col_axis]
    right = _MINUS[spec.col_axis] if spec.col_flip else _PLUS[spec.col_axis]
    return {"top": top, "bottom": bottom, "left": left, "right": right}


def visible_views(shape: tuple[int, int, int]) -> list[str]:
    """Views whose plane has more than one pixel in both directions."""
    out = []
    for v in VIEWS:
        spec = view_spec(v)
        if shape[spec.row_axis] > 1 and shape[spec.col_axis] > 1:
            out.append(v)
    return out


# ---------------------------------------------------------------- intensity window

# (level, width). CT presets are in Hounsfield units.
WINDOW_PRESETS: dict[str, tuple[float, float] | None] = {
    "Auto (1st–99th percentile)": None,
    "CT brain": (40.0, 80.0),
    "CT subdural": (75.0, 215.0),
    "CT soft tissue": (40.0, 400.0),
    "CT lung": (-600.0, 1500.0),
    "CT bone": (400.0, 1800.0),
}


def auto_window(data: np.ndarray, low: float = 1.0, high: float = 99.0) -> tuple[float, float]:
    """(level, width) covering the given intensity percentiles (sampled for speed)."""
    flat = data.ravel()
    if flat.size > 2_000_000:
        flat = flat[:: flat.size // 2_000_000]
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, [low, high])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    width = max(float(hi - lo), 1e-6)
    return float(lo + width / 2), width


def window_bounds(level: float, width: float) -> tuple[float, float]:
    """Display range (vmin, vmax) for a window level and width."""
    width = max(width, 1e-6)
    return level - width / 2, level + width / 2


# ---------------------------------------------------------------- label overlay

# Colour-blind-checked categorical palette; labels past 8 fall back to tab20.
LABEL_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)


def label_color(label: int, order: int) -> str:
    """Hex colour for a label, by its position in the sorted label list."""
    if order < len(LABEL_COLORS):
        return LABEL_COLORS[order]
    import matplotlib

    rgba = matplotlib.colormaps["tab20"](label % 20)
    return "#{:02x}{:02x}{:02x}".format(*(int(c * 255) for c in rgba[:3]))


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) / 255 for i in (0, 2, 4))


def outline(mask2d: np.ndarray) -> np.ndarray:
    """Pixels of each label that touch a different label (4-neighbourhood)."""
    m = mask2d
    edge = np.zeros(m.shape, bool)
    edge[1:, :] |= m[1:, :] != m[:-1, :]
    edge[:-1, :] |= m[:-1, :] != m[1:, :]
    edge[:, 1:] |= m[:, 1:] != m[:, :-1]
    edge[:, :-1] |= m[:, :-1] != m[:, 1:]
    return edge & (m != 0)


def overlay_rgba(
    mask2d: np.ndarray, colors: dict[int, str], opacity: float = 0.4, outline_only: bool = False
) -> np.ndarray:
    """RGBA image of the labels in ``colors``; other labels stay transparent."""
    rgba = np.zeros((*mask2d.shape, 4), dtype=np.float32)
    shown = outline(mask2d) if outline_only else (mask2d != 0)
    alpha = 1.0 if outline_only else opacity
    for label, color in colors.items():
        sel = shown & (mask2d == label)
        if sel.any():
            rgba[sel, :3] = _hex_to_rgb(color)
            rgba[sel, 3] = alpha
    return rgba


def label_stats(mask: np.ndarray, spacing: tuple[float, float, float]) -> list[dict]:
    """Voxel count and volume (mL) for each non-zero label."""
    labels, counts = np.unique(mask[mask != 0], return_counts=True)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    return [
        {"label": int(lab), "voxels": int(n), "volume_ml": round(n * voxel_ml, 3)}
        for lab, n in zip(labels, counts, strict=True)
    ]
