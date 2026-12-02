"""NIfTI & DICOM viewer — Streamlit app.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from viewer import display as d  # noqa: E402
from viewer.io import check_mask_fits, load_nifti, read_dicom_series, series_to_volume  # noqa: E402
from viewer.phantom import PHANTOM_LABELS, make_phantom  # noqa: E402

CROSSHAIR = "#f2a600"
VIEW_TITLES = {"axial": "Axial", "coronal": "Coronal", "sagittal": "Sagittal"}

st.set_page_config(page_title="NIfTI & DICOM viewer", page_icon="🧠", layout="wide")


@st.cache_resource
def example_phantom():
    vol, mask = make_phantom()
    lesion_centre = tuple(int(round(c)) for c in np.argwhere(mask.data == 3).mean(axis=0))
    return vol, mask, lesion_centre


def session_cached(slot: str, key, loader):
    """Run ``loader`` once per uploaded file and keep the result for this session."""
    store = st.session_state.setdefault(f"_cache_{slot}", {})
    if store.get("key") != key:
        store["value"] = loader()
        store["key"] = key
    return store["value"]


# ---------------------------------------------------------------- sidebar: inputs

st.sidebar.title("NIfTI & DICOM viewer")
source = st.sidebar.radio("Image source", ["Example phantom", "NIfTI file", "DICOM series"])

vol = mask = None
label_names: dict[int, str] = {}
focus = None  # voxel the crosshair starts on (default: the centre)
default_labels = None  # labels overlaid at start (default: all)
try:
    if source == "Example phantom":
        vol, mask, focus = example_phantom()
        label_names = PHANTOM_LABELS
        default_labels = [2, 3]  # ventricles and lesion; the brain fill would hide the anatomy
    elif source == "NIfTI file":
        up = st.sidebar.file_uploader("NIfTI image (.nii or .nii.gz)", type=["nii", "gz"])
        if up is not None:
            vol = session_cached("image", up.file_id, lambda: load_nifti(up.getvalue(), up.name))
    else:
        ups = st.sidebar.file_uploader(
            "DICOM files, or a .zip of a series", accept_multiple_files=True, key="dicom"
        )
        if ups:
            files_key = tuple(u.file_id for u in ups)
            series = session_cached(
                "series", files_key, lambda: read_dicom_series((u.name, u.getvalue()) for u in ups)
            )
            if not series:
                st.sidebar.error("No DICOM images found in these files.")
            else:
                choice = 0
                if len(series) > 1:
                    choice = st.sidebar.selectbox(
                        "Series", range(len(series)), format_func=lambda i: series[i].label
                    )
                chosen = series[choice]
                vol = session_cached("image", (files_key, chosen.uid), lambda: series_to_volume(chosen))

    if vol is not None and source != "Example phantom":
        mup = st.sidebar.file_uploader("Label mask, optional (.nii or .nii.gz)", type=["nii", "gz"])
        if mup is not None:
            candidate = session_cached(
                "mask", mup.file_id, lambda: load_nifti(mup.getvalue(), mup.name, as_labels=True)
            )
            problems = check_mask_fits(candidate, vol)
            if problems and candidate.shape3d != vol.shape3d:
                st.sidebar.error(problems[0])
            else:
                for p in problems:
                    st.sidebar.warning(p)
                mask = candidate
except Exception as exc:  # noqa: BLE001 - show any reading error to the user
    st.sidebar.error(f"Could not read the file: {exc}")
    vol = mask = None

st.sidebar.caption(
    "Files stay in memory for your session only. Do not upload identifiable patient data "
    "to a public deployment."
)

if vol is None:
    st.title("NIfTI & DICOM viewer")
    st.info("Upload a NIfTI file or a DICOM series in the sidebar, or choose **Example phantom**.")
    st.stop()

vol_key = f"{source}-{id(vol)}"

# ---------------------------------------------------------------- sidebar: display

st.sidebar.header("Display")
t = 0
if vol.n_frames > 1:
    t = st.sidebar.slider("Time point", 0, vol.n_frames - 1, 0, key=f"t-{vol_key}")
data = vol.frame(t)


@st.cache_data(show_spinner=False)
def intensity_stats(key: str, _data: np.ndarray):
    finite = _data[np.isfinite(_data)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    return lo, hi, d.auto_window(_data)


dmin, dmax, auto_lw = intensity_stats(f"{vol_key}-{t}", data)
if dmax - dmin < 1e-6:  # constant image: sliders need a non-empty range
    dmax = dmin + 1.0
span = dmax - dmin

preset = st.sidebar.selectbox("Window preset", list(d.WINDOW_PRESETS))
level0, width0 = d.WINDOW_PRESETS[preset] or auto_lw
level = st.sidebar.slider(
    "Level (window centre)",
    dmin,
    dmax,
    float(np.clip(level0, dmin, dmax)),
    step=span / 500,
    key=f"level-{preset}-{vol_key}",
)
width = st.sidebar.slider(
    "Width",
    span / 1000,
    max(span * 2, width0),
    float(np.clip(width0, span / 1000, max(span * 2, width0))),
    step=span / 500,
    key=f"width-{preset}-{vol_key}",
)
vmin, vmax = d.window_bounds(level, width)

cmap = st.sidebar.selectbox("Colour map", ["gray", "bone", "magma", "viridis"])
radiological = st.sidebar.toggle(
    "Radiological convention", True, help="Patient's right on the screen's left in axial and coronal views."
)
show_cross = st.sidebar.toggle("Crosshair", True)

colors: dict[int, str] = {}
opacity, outline_only, stats = 0.4, False, []
mask_data = None
if mask is not None:
    st.sidebar.header("Labels")
    mask_data = mask.frame(0)
    stats = d.label_stats(mask_data, vol.spacing)
    all_labels = [s["label"] for s in stats]
    all_colors = {lab: d.label_color(lab, i) for i, lab in enumerate(all_labels)}
    shown = st.sidebar.multiselect(
        "Labels shown",
        all_labels,
        default=[lab for lab in (default_labels or all_labels) if lab in all_labels],
        format_func=lambda lab: f"{lab} · {label_names[lab]}" if lab in label_names else str(lab),
    )
    colors = {lab: all_colors[lab] for lab in shown}
    opacity = st.sidebar.slider("Opacity", 0.0, 1.0, 0.4, 0.05)
    outline_only = st.sidebar.toggle("Outline only", False)

# ---------------------------------------------------------------- main area

shape = vol.shape3d
views = d.visible_views(shape)
spacing_txt = " × ".join(f"{s:.2f}" for s in vol.spacing)
title = vol.info.get("File") or vol.info.get("Series") or vol.info.get("Description") or vol.source
st.markdown(f"### {title}")
st.caption(
    f"{vol.source} · {' × '.join(map(str, shape))} voxels · {spacing_txt} mm · "
    f"stored as {vol.original_orientation}, shown in RAS"
)

# Slice positions come from the sliders' stored values, so every view can draw the
# other views' crosshair lines before those sliders are rendered.
start = focus or tuple(n // 2 for n in shape)
ijk = [0, 0, 0]
for v in d.VIEWS:
    axis = d.view_spec(v).slice_axis
    ijk[axis] = int(st.session_state.get(f"idx-{v}-{vol_key}", start[axis] + 1)) - 1  # sliders are 1-based


def draw_view(view: str) -> plt.Figure:
    spec = d.view_spec(view, radiological)
    img = d.extract_slice(data, view, ijk[spec.slice_axis], radiological)
    height_mm = img.shape[0] * vol.spacing[spec.row_axis]
    width_mm = img.shape[1] * vol.spacing[spec.col_axis]
    fig = plt.figure(figsize=(5, 5 * height_mm / width_mm), facecolor="black")
    ax = fig.add_axes((0, 0, 1, 1))
    aspect = d.pixel_aspect(view, vol.spacing)
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect=aspect)
    if mask_data is not None and colors:
        m2d = d.extract_slice(mask_data, view, ijk[spec.slice_axis], radiological)
        ax.imshow(d.overlay_rgba(m2d, colors, opacity, outline_only), interpolation="nearest", aspect=aspect)
    if show_cross:
        col, row = d.screen_position(view, tuple(ijk), shape, radiological)
        ax.axvline(col, color=CROSSHAIR, lw=0.8, alpha=0.8)
        ax.axhline(row, color=CROSSHAIR, lw=0.8, alpha=0.8)
    outline_fx = [pe.withStroke(linewidth=2.5, foreground="black")]
    places = {"top": (0.5, 0.97, "center", "top"), "bottom": (0.5, 0.03, "center", "bottom"),
              "left": (0.02, 0.5, "left", "center"), "right": (0.98, 0.5, "right", "center")}  # fmt: skip
    for edge, letter in d.edge_labels(view, radiological).items():
        x, y, ha, va = places[edge]
        ax.text(x, y, letter, transform=ax.transAxes, ha=ha, va=va, color="white",
                fontsize=12, fontweight="bold", path_effects=outline_fx)  # fmt: skip
    ax.set_axis_off()
    return fig


cols = st.columns(len(views))
for col, view in zip(cols, views, strict=True):
    axis = d.view_spec(view).slice_axis
    with col:
        st.markdown(f"**{VIEW_TITLES[view]}** · slice {ijk[axis] + 1} / {shape[axis]}")
        # Sliders sit above the images so they line up even when the views differ in height.
        if shape[axis] > 1:
            st.slider(
                f"{VIEW_TITLES[view]} slice",
                1,
                shape[axis],
                start[axis] + 1,
                key=f"idx-{view}-{vol_key}",
                label_visibility="collapsed",
            )
        else:
            st.caption("Single-slice image")
        fig = draw_view(view)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

value = float(data[tuple(ijk)])
cross_txt = f"Crosshair at voxel ({ijk[0]}, {ijk[1]}, {ijk[2]}) · intensity {value:.4g}"
if mask_data is not None:
    lab = int(mask_data[tuple(ijk)])
    cross_txt += f" · label {lab}" + (f" ({label_names[lab]})" if lab in label_names else "")
st.caption(cross_txt)

# ---------------------------------------------------------------- details

left, right = st.columns(2)
with left:
    st.markdown("**Image**")
    rows = {
        "Grid (voxels)": " × ".join(map(str, shape)),
        "Voxel size (mm)": spacing_txt,
        "Stored orientation": vol.original_orientation,
        "Intensity range": f"{dmin:.4g} to {dmax:.4g}",
        "Window": f"level {level:.4g}, width {width:.4g}",
        **vol.info,
    }
    st.dataframe([{"Property": k, "Value": str(v)} for k, v in rows.items()], hide_index=True)
with right:
    if stats:
        st.markdown("**Labels**")
        table = [
            {
                "Colour": d.label_color(s["label"], i),
                "Label": s["label"],
                "Name": label_names.get(s["label"], ""),
                "Voxels": s["voxels"],
                "Volume (mL)": s["volume_ml"],
            }
            for i, s in enumerate(stats)
        ]
        swatches = " ".join(
            f"<span style='color:{r['Colour']};font-size:1.3em'>■</span> {r['Label']} {r['Name']}"
            for r in table
        )
        st.markdown(swatches, unsafe_allow_html=True)
        st.dataframe(table, hide_index=True, column_order=["Label", "Name", "Voxels", "Volume (mL)"])
