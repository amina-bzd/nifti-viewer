import numpy as np
import pytest

from viewer import display as d
from viewer.phantom import make_phantom

SHAPE = (7, 8, 9)
RAS_CORNER = (6, 7, 8)  # most Right, Anterior, Superior voxel


def marked(ijk, shape=SHAPE):
    a = np.zeros(shape)
    a[ijk] = 1
    return a


def peak(img):
    row, col = np.unravel_index(img.argmax(), img.shape)
    return int(col), int(row)


@pytest.mark.parametrize(
    ("view", "radiological", "expected"),
    [
        ("axial", True, (0, 0)),  # anterior on top, patient's right on screen left
        ("axial", False, (7 - 1, 0)),  # neurological: right on screen right (X has 7 voxels)
        ("coronal", True, (0, 0)),  # superior on top, right on left
        ("sagittal", True, (0, 0)),  # superior on top, anterior on left
        ("sagittal", False, (0, 0)),  # sagittal ignores the convention
    ],
)
def test_right_anterior_superior_corner_lands_where_expected(view, radiological, expected):
    data = marked(RAS_CORNER)
    axis = d.view_spec(view).slice_axis
    img = d.extract_slice(data, view, RAS_CORNER[axis], radiological)
    assert peak(img) == expected


@pytest.mark.parametrize("view", d.VIEWS)
@pytest.mark.parametrize("radiological", [True, False])
def test_screen_position_matches_extracted_slice(view, radiological):
    rng = np.random.default_rng(0)
    for _ in range(10):
        ijk = tuple(int(rng.integers(0, n)) for n in SHAPE)
        img = d.extract_slice(marked(ijk), view, ijk[d.view_spec(view).slice_axis], radiological)
        assert peak(img) == d.screen_position(view, ijk, SHAPE, radiological)


def test_slice_shapes():
    data = np.zeros(SHAPE)
    assert d.extract_slice(data, "axial", 0).shape == (8, 7)  # rows = Y, cols = X
    assert d.extract_slice(data, "coronal", 0).shape == (9, 7)  # rows = Z, cols = X
    assert d.extract_slice(data, "sagittal", 0).shape == (9, 8)  # rows = Z, cols = Y


def test_edge_labels():
    assert d.edge_labels("axial", True) == {"top": "A", "bottom": "P", "left": "R", "right": "L"}
    assert d.edge_labels("axial", False)["left"] == "L"
    assert d.edge_labels("coronal", True) == {"top": "S", "bottom": "I", "left": "R", "right": "L"}
    assert d.edge_labels("sagittal", True) == {"top": "S", "bottom": "I", "left": "A", "right": "P"}


def test_pixel_aspect_follows_spacing():
    spacing = (1.0, 2.0, 3.0)
    assert d.pixel_aspect("axial", spacing) == 2.0
    assert d.pixel_aspect("coronal", spacing) == 3.0
    assert d.pixel_aspect("sagittal", spacing) == 1.5


def test_single_slice_shows_only_axial():
    assert d.visible_views((10, 12, 1)) == ["axial"]
    assert d.visible_views((10, 12, 5)) == list(d.VIEWS)


def test_unknown_view_raises():
    with pytest.raises(ValueError):
        d.view_spec("oblique")


def test_windowing():
    assert d.window_bounds(40, 80) == (0, 80)
    data = np.linspace(0, 100, 10_001)
    level, width = d.auto_window(data)
    assert level == pytest.approx(50)
    assert width == pytest.approx(98)
    assert d.auto_window(np.full((3, 3), 5.0))[1] > 0  # constant image still gets a width
    assert d.WINDOW_PRESETS["CT lung"] == (-600.0, 1500.0)


def test_overlay_only_colours_requested_labels():
    m = np.array([[0, 1, 1], [0, 2, 2], [0, 0, 0]])
    rgba = d.overlay_rgba(m, {1: "#ff0000"}, opacity=0.5)
    assert rgba[0, 1].tolist() == pytest.approx([1, 0, 0, 0.5])
    assert rgba[1, 1, 3] == 0  # label 2 not requested
    assert rgba[0, 0, 3] == 0  # background


def test_outline_mode_keeps_only_borders():
    m = np.zeros((7, 7), int)
    m[1:6, 1:6] = 1
    rgba = d.overlay_rgba(m, {1: "#00ff00"}, outline_only=True)
    assert rgba[3, 3, 3] == 0  # interior transparent
    assert rgba[1, 3, 3] == 1  # border opaque
    assert (rgba[..., 3] > 0).sum() == 16  # perimeter of a 5×5 square


def test_label_stats():
    m = np.zeros((10, 10, 10), int)
    m[:2, :2, :2] = 1
    m[5:, 5:, 5:] = 4
    stats = d.label_stats(m, spacing=(1.0, 1.0, 2.0))
    assert stats == [
        {"label": 1, "voxels": 8, "volume_ml": 0.016},
        {"label": 4, "voxels": 125, "volume_ml": 0.25},
    ]


def test_label_colours_are_distinct_and_valid():
    colours = [d.label_color(lab, i) for i, lab in enumerate(range(1, 13))]
    assert len(set(colours)) == 12
    assert all(c.startswith("#") and len(c) == 7 for c in colours)


def test_phantom_lesion_is_right_frontal():
    vol, seg = make_phantom()
    lesion = np.argwhere(seg.data == 3).mean(axis=0)
    centre = np.array(vol.shape3d) / 2
    assert lesion[0] > centre[0]  # right
    assert lesion[1] > centre[1]  # anterior
    assert set(np.unique(seg.data)) == {0, 1, 2, 3}
