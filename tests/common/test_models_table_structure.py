import numpy as np
import pytest

from doctr.models.table_structure.lynxtsr import base as lynxtsr_base
from doctr.models.table_structure.tablecenternet import TableCenterNetPostProcessor, _TableCenterNet
from doctr.models.table_structure.tablecenternet.base import (
    _build_table_target,
    _cluster_lines,
    _index_lines,
    _logic_from_geometry,
    _suppress_overlapping_cells,
)


def _grid_target(rows: int, cols: int, use_polygons: bool) -> dict[str, np.ndarray]:
    """A relative-coordinate `{"cells", "logic"}` target for a `rows x cols` grid."""
    xs, ys = np.linspace(0.1, 0.9, cols + 1), np.linspace(0.1, 0.9, rows + 1)
    cells, logic = [], []
    for r in range(rows):
        for c in range(cols):
            cells.append([[xs[c], ys[r]], [xs[c + 1], ys[r]], [xs[c + 1], ys[r + 1]], [xs[c], ys[r + 1]]])
            logic.append([c, c, r, r])

    cell_array = np.asarray(cells, dtype=np.float32).reshape(-1, 4, 2)
    if not use_polygons:
        cell_array = np.concatenate([cell_array.min(axis=1), cell_array.max(axis=1)], axis=1)
    return {"cells": cell_array, "logic": np.asarray(logic, dtype=np.int64).reshape(-1, 4)}


@pytest.mark.parametrize("assume_straight_pages", [True, False])
def test_tablecenternet_postprocessor(assume_straight_pages):
    postprocessor = TableCenterNetPostProcessor(
        center_thresh=0.0,
        assume_straight_pages=assume_straight_pages,
    )
    kc, kn, feat = 12, 16, 64
    decoded = {
        "center_polygons": (np.random.rand(1, kc, 8) * feat).astype(np.float32),
        "center_scores": np.random.rand(1, kc).astype(np.float32),
        "center_spans": np.random.randint(1, 3, (1, kc, 2)).astype(np.float32),
        "corner_polygons": (np.random.rand(1, kn, 8) * feat).astype(np.float32),
        "corner_scores": np.random.rand(1, kn).astype(np.float32),
        "corner_points": (np.random.rand(1, kn, 2) * feat).astype(np.float32),
        "corner_logics": np.random.rand(1, kn, 2).astype(np.float32),
        "lc": (np.random.rand(1, 2, feat, feat) * 5).astype(np.float32),
        "feat_size": (feat, feat),
    }
    res = postprocessor(decoded)
    assert len(res) == 1
    assert res[0]["polygons"].shape[1:] == ((4,) if assume_straight_pages else (4, 2))
    assert res[0]["logical"].shape[1] == 4
    if res[0]["polygons"].size:
        assert res[0]["polygons"].max() <= 1.0
        assert res[0]["polygons"].min() >= 0.0

    # not_relocate path follows the same geometry contract
    simple_res = TableCenterNetPostProcessor(
        center_thresh=0.0,
        not_relocate=True,
        assume_straight_pages=assume_straight_pages,
    )(decoded)
    assert len(simple_res) == 1
    assert simple_res[0]["polygons"].shape[1:] == ((4,) if assume_straight_pages else (4, 2))


def _rotate(polys: np.ndarray, angle: float) -> np.ndarray:
    rad = np.deg2rad(angle)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float32)
    return (polys - 0.5) @ rot.T + 0.5


@pytest.mark.parametrize("angle", [0.0, 15.0, -30.0])
def test_tablecenternet_logic_from_geometry(angle):
    rows, cols = 4, 3
    target = _grid_target(rows, cols, use_polygons=True)
    gt = target["logic"]
    # jitter the edges, like noisy predictions, then shuffle the cells
    rng = np.random.default_rng(0)
    polys = target["cells"] + rng.uniform(-0.01, 0.01, target["cells"].shape).astype(np.float32)
    perm = rng.permutation(len(polys))
    np.testing.assert_array_equal(_logic_from_geometry(_rotate(polys[perm], angle), gt[perm]), gt[perm])

    # The model drifts on a minority of the cells of a row / column: the cells on the same line share its index
    drifted = gt.copy()
    drifted[[2, 5]] += [0, 0, 1, 1]  # last cell of rows 0 and 1 one row too low
    drifted[[3]] += [1, 1, 0, 0]  # first cell of row 1 one column too far
    np.testing.assert_array_equal(_logic_from_geometry(_rotate(polys, angle), drifted), gt)

    # A row with no detected cell is kept: the cells below keep their index
    no_row_1 = np.flatnonzero(gt[:, 2] != 1)
    np.testing.assert_array_equal(_logic_from_geometry(_rotate(polys[no_row_1], angle), gt[no_row_1]), gt[no_row_1])

    # Edges of a row that do not line up (an extra line inside the first row) do not shift the rows below
    uneven = polys.copy()
    uneven[1, 2:, 1] -= 0.06  # the middle cell of the first row is shorter
    np.testing.assert_array_equal(_logic_from_geometry(_rotate(uneven, angle), gt), gt)

    # A cell spanning the 2 first columns of the first row
    merged = np.concatenate([polys[:1, [0]], polys[1:2, [1, 2]], polys[:1, [3]]], axis=1)
    spanned = np.concatenate([merged, polys[2:]])
    spanned_logic = np.concatenate([[[0, 1, 0, 0]], gt[2:]])
    np.testing.assert_array_equal(_logic_from_geometry(_rotate(spanned, angle), spanned_logic), spanned_logic)
    # its model coordinates missing the span are corrected by the geometry
    np.testing.assert_array_equal(
        _logic_from_geometry(_rotate(spanned, angle), np.concatenate([[[0, 0, 0, 0]], gt[2:]])), spanned_logic
    )


def test_tablecenternet_logic_from_geometry_model_drift():
    target = _grid_target(3, 3, use_polygons=True)
    polys, gt = target["cells"], target["logic"]
    drifted = gt.copy()
    drifted[2] += [0, 0, 1, 1]  # last cell of row 0 one row too low

    # An upside-down table (rows growing upwards): the axes follow the model coordinates
    flipped = polys.copy()
    flipped[..., 1] = 1 - flipped[..., 1]
    np.testing.assert_array_equal(_logic_from_geometry(flipped, drifted), gt)

    # The model counts one more column in the 1st row than in the 2nd one, on a regular grid: the cells of a
    # visual column share their index
    two_rows = _grid_target(2, 3, use_polygons=True)
    split = two_rows["logic"].copy()
    split[:3, :2] += [[0, 1], [1, 1], [1, 1]]
    np.testing.assert_array_equal(_logic_from_geometry(two_rows["cells"], split), two_rows["logic"])

    # The model drifts by one row on half of the columns (e.g. a borderless table): the rows follow the geometry
    grid = _grid_target(3, 4, use_polygons=True)
    drifted = grid["logic"].copy()
    drifted[drifted[:, 0] >= 2] += [0, 0, 1, 1]
    np.testing.assert_array_equal(_logic_from_geometry(grid["cells"], drifted), grid["logic"])


def test_tablecenternet_index_lines():
    def index(lines, cells, size=10.0):
        start, end = (np.array(v) for v in zip(*cells))
        return _index_lines(np.asarray(lines, dtype=float), start, end, size).tolist()

    # A regular grid: one index per line
    assert index([0, 10, 20, 30], [(0, 1), (1, 2), (2, 3)]) == [0, 1, 2, 3]
    # A stray line (a shorter cell) separates no cell from the line after it: both lines share an index
    assert index([0, 7, 10, 20], [(0, 1), (0, 2), (2, 3), (2, 3)]) == [0, 1, 1, 2]
    # A cell spanning 2 rows of the other cells
    assert index([0, 10, 20], [(0, 2), (0, 1), (1, 2)]) == [0, 1, 2]
    # A gap of 2 cell sizes covered by no cell counts as 2 empty indices, a narrow one (between cells that do not
    # touch) as none
    assert index([0, 10, 30, 40], [(0, 1), (2, 3)]) == [0, 1, 3, 4]
    assert index([0, 10, 12, 22], [(0, 1), (2, 3)]) == [0, 1, 1, 2]


def test_tablecenternet_cluster_lines():
    lines = np.array([0.0, 0.5, 1.0, 20.0, 20.5, 21.0])
    # stray edges between 2 lines do not chain them into a single one
    np.testing.assert_allclose(_cluster_lines(np.concatenate([lines, [7.0, 13.0]]), tol=8.0), [0.5, 20.5])
    # an isolated edge close to a line is absorbed by it, a far one makes its own line
    np.testing.assert_allclose(_cluster_lines(np.concatenate([lines, [30.0]]), tol=8.0), [0.5, 20.5])
    np.testing.assert_allclose(_cluster_lines(np.concatenate([lines, [40.0]]), tol=8.0), [0.5, 20.5, 40.0])
    # a single cell: every edge is isolated
    np.testing.assert_allclose(_cluster_lines(np.array([0.0, 10.0]), tol=1.0), [0.0, 10.0])


def test_tablecenternet_suppress_overlapping_cells():
    polys = _grid_target(2, 2, use_polygons=True)["cells"]
    # a duplicate of the 1st cell, spreading over the 3rd one
    duplicate = polys[:1].copy()
    duplicate[0, 2:, 1] = polys[2, 2, 1]
    cells = np.concatenate([polys, duplicate])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32)
    np.testing.assert_array_equal(_suppress_overlapping_cells(cells, scores), [0, 1, 2, 3])
    # the duplicate wins when it has the higher score
    scores[-1] = 0.95
    np.testing.assert_array_equal(_suppress_overlapping_cells(cells, scores), [4, 1, 3])


@pytest.mark.parametrize("use_polygons", [False, True])
def test_tablecenternet_build_target(use_polygons):
    model = _TableCenterNet()
    out_h, out_w = 64, 64
    # Two images of different sizes + one empty image
    target = [
        _grid_target(2, 3, use_polygons),
        _grid_target(1, 2, use_polygons),
        {
            "cells": np.zeros((0, 4, 2) if use_polygons else (0, 4), np.float32),
            "logic": np.zeros((0, 4), np.int64),
        },
    ]

    dense = model.build_target(target, (out_h, out_w))

    # The dense schema matches what compute_loss consumes
    expected_keys = {
        "hm",
        "reg",
        "reg_ind",
        "reg_mask",
        "ct_ind",
        "ct_mask",
        "cn_ind",
        "cn_mask",
        "ct2cn",
        "cn2ct",
        "ct_cn_ind",
        "lc",
        "lc_mask",
        "lc_ind",
        "lc_span",
    }
    assert set(dense) == expected_keys
    # Every entry is batched over the images
    assert all(v.shape[0] == len(target) for v in dense.values())
    # Heat-maps and logical-coordinate maps cover the 2 (center, corner) channels at output resolution
    assert dense["hm"].shape == (len(target), 2, out_h, out_w)
    assert dense["lc"].shape == (len(target), 2, out_h, out_w)
    assert dense["lc_mask"].shape == (len(target), 2, out_h, out_w)
    # Vector-pair / span widths
    assert dense["ct2cn"].shape[-1] == 8
    assert dense["cn2ct"].shape[-1] == 8
    assert dense["lc_span"].shape[-1] == 2
    # The heat-map is a valid Gaussian field in [0, 1]
    assert dense["hm"].min() >= 0.0 and dense["hm"].max() <= 1.0
    # One positive cell-center per ground-truth cell, none for the empty image
    assert dense["ct_mask"][0].sum() == 6  # 2 x 3 grid
    assert dense["ct_mask"][1].sum() == 2  # 1 x 2 grid
    assert dense["ct_mask"][2].sum() == 0  # empty image
    # Index tensors stay int64 (used for gather), map tensors stay float32
    assert dense["ct_ind"].dtype == np.int64
    assert dense["hm"].dtype == np.float32

    # Cells outside the [0, 1] relative range are rejected
    bad = [
        {
            "cells": (
                np.array([[0.0, 0.0, 2.0, 2.0]], np.float32)
                if not use_polygons
                else np.array([[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]], np.float32)
            ),
            "logic": np.array([[0, 0, 0, 0]], np.int64),
        }
    ]
    with pytest.raises(ValueError):
        model.build_target(bad, (out_h, out_w))


def test_tablecenternet_build_target_box_polygon_equivalence():
    model = _TableCenterNet()
    box_dense = model.build_target([_grid_target(2, 3, use_polygons=False)], (64, 64))
    polygon_dense = model.build_target([_grid_target(2, 3, use_polygons=True)], (64, 64))

    assert box_dense.keys() == polygon_dense.keys()
    for key in box_dense:
        np.testing.assert_array_equal(box_dense[key], polygon_dense[key])


def test_tablecenternet_build_target_defaults_fit_dense_tables():
    model = _TableCenterNet()
    # The defaults must leave room for dense (A4) tables and every corner of `max_objects` cells
    assert model.max_objects >= 1000
    assert model.max_corners >= 4 * model.max_objects
    dense = model.build_target([_grid_target(40, 25, use_polygons=False)], (256, 256))  # 1000 cells
    assert dense["ct_mask"][0].sum() == 1000
    assert dense["reg"].shape[1] == model.max_objects + model.max_corners


def test_tablecenternet_build_target_beyond_max_objects():
    rows, cols, out_h, out_w = 10, 10, 128, 128
    target = _grid_target(rows, cols, use_polygons=True)
    cells = target["cells"] * np.array([out_w, out_h], dtype=np.float32)
    max_objects, max_corners = 30, 4 * 30

    dense = _build_table_target(cells, target["logic"], (out_h, out_w), max_objects, max_corners)

    assert dense["ct_mask"].sum() == max_objects
    # every cell center and every corner is still a heat-map positive (not trained as background)
    assert (dense["hm"][0] == 1).sum() == rows * cols
    assert (dense["hm"][1] == 1).sum() == (rows + 1) * (cols + 1)
    # The logical map covers the whole table, not only the first `max_objects` cells (= the first 3 rows).
    # Values are 1-indexed and interpolated at pixel positions, so the last row/column lie in (n, n + 1]
    assert rows < dense["lc"][1].max() <= rows + 1
    assert cols < dense["lc"][0].max() <= cols + 1


def test_tablecenternet_build_target_corner_slots():
    rows, cols, out_h, out_w = 10, 10, 128, 128
    target = _grid_target(rows, cols, use_polygons=True)
    cells = target["cells"] * np.array([out_w, out_h], dtype=np.float32)
    n_corners = (rows + 1) * (cols + 1)

    # More corner slots than 4 * max_objects: the offset arrays are sized to fit both
    dense = _build_table_target(cells, target["logic"], (out_h, out_w), max_objects=10, max_corners=200)
    for key in ("reg", "reg_ind", "reg_mask"):
        assert dense[key].shape[0] == 10 + 200

    # Fewer corner slots than corners: the extra corners keep their heat-map peak
    max_corners = 50
    dense = _build_table_target(cells, target["logic"], (out_h, out_w), max_objects=200, max_corners=max_corners)
    assert dense["cn_mask"].sum() == max_corners
    assert dense["reg_mask"][200:].sum() == max_corners
    assert (dense["hm"][1] == 1).sum() == n_corners
    assert (dense["hm"][0] == 1).sum() == rows * cols


@pytest.mark.parametrize(
    "cells",
    [
        np.zeros((1, 5), dtype=np.float32),
        np.zeros((1, 3, 2), dtype=np.float32),
        np.zeros((4,), dtype=np.float32),
    ],
)
def test_tablecenternet_build_target_rejects_invalid_cell_shape(cells):
    with pytest.raises(ValueError, match="cells are expected to have shape"):
        _TableCenterNet().build_target(
            [{"cells": cells, "logic": np.zeros((len(cells), 4), dtype=np.int64)}],
            (64, 64),
        )


def test_lynxtsr_row_cuts():
    # One cut per run of positive scores, at the run's peak
    assert lynxtsr_base.row_cuts(np.array([-1.0, 2.0, 3.0, -1.0, -1.0, 1.0, -2.0])) == [2, 5]
    assert lynxtsr_base.row_cuts(np.full(10, -1.0)) == []


def _text_picture():
    """A white 60 x 200 picture with two columns of text lines (black bars) at x 20-60 and x 120-160"""
    picture = np.full((60, 200, 3), 255, dtype=np.uint8)
    for y in (10, 26, 42):
        picture[y : y + 6, 20:60] = 0
        picture[y : y + 6, 120:160] = 0
    return picture


def test_lynxtsr_column_cuts():
    # Two separator peaks in the same white gap (x 60-120): the column rule keeps one, in the gap
    scores = np.full(100, -1.0)
    scores[40], scores[48] = 2.0, 1.5
    text = lynxtsr_base.text_map(_text_picture())
    cuts = lynxtsr_base.column_cuts(scores, 100, 3, text)
    assert len(cuts) == 1 and 30 <= cuts[0] < 60
    # A count of one column asks for no cut
    assert lynxtsr_base.column_cuts(scores, 100, 1, text) == []
    # A blank picture has no text to test: one cut per run of positive score
    has_text, lines, height, _ = blank = lynxtsr_base.text_map(np.full((60, 100, 3), 255, dtype=np.uint8))
    assert has_text is None and lines.shape == (0, 100) and height == 8
    assert lynxtsr_base.column_cuts(np.array([-1.0, 1.0, -1.0, 1.0, -1.0] * 7), 35, 3, blank) == [1, 3]


def _columns_picture(columns, ruling=None):
    """4 text lines (8 pixels high) in the given pixel columns of a 120 x 400 white picture, and an optional line
    drawn down the picture at a pixel column"""
    picture = np.full((120, 400, 3), 255, dtype=np.uint8)
    for y in range(10, 110, 25):
        for x0, x1 in columns:
            picture[y : y + 8, x0:x1] = 0
    if ruling is not None:
        picture[:, ruling : ruling + 2] = 0
    return picture


def test_lynxtsr_cuts_into_empty_gaps():
    scores = np.zeros(200)
    scores[85] = 1.0
    # A cut that separates no text (right of the last column) moves into the white gap between the 2 columns, at its
    # best scoring position
    _, lines, height, crop = lynxtsr_base.text_map(_columns_picture([(20, 80), (260, 320)]))
    assert lines.shape == (4, 400) and height == 8
    assert lynxtsr_base._into_empty_gaps(scores, [170], lines, height, crop) == [85]
    # A cut on a line drawn on the page stays
    _, lines, height, crop = lynxtsr_base.text_map(_columns_picture([(20, 80), (260, 320)], ruling=341))
    assert lynxtsr_base._into_empty_gaps(scores, [170], lines, height, crop) == [170]
    # A cut that separates enough text on both sides stays, even with a free gap
    _, lines, height, crop = lynxtsr_base.text_map(_columns_picture([(20, 80), (160, 220), (300, 360)]))
    assert lynxtsr_base._into_empty_gaps(scores, [60], lines, height, crop) == [60]
    # A cut left of the first column moves into the gap, unless the gap lies beyond the scored positions
    _, lines, height, crop = lynxtsr_base.text_map(_columns_picture([(100, 160), (300, 360)]))
    assert lynxtsr_base._into_empty_gaps(np.zeros(200), [20], lines, height, crop) == [80]
    assert lynxtsr_base._into_empty_gaps(np.zeros(60), [20], lines, height, crop) == [20]


def test_lynxtsr_drawn_at():
    plain = np.full((40, 100, 3), 255, dtype=np.uint8)
    ruled, step = plain.copy(), plain.copy()
    ruled[:, 50:52] = 0
    step[:, 50:] = 120
    # A thin line, or the edge between two background colours
    assert lynxtsr_base._drawn_at(ruled, 50) and lynxtsr_base._drawn_at(step, 50)
    assert not lynxtsr_base._drawn_at(plain, 50)
    # Too close to the border of the picture to tell
    ruled[:, :2] = 0
    assert not lynxtsr_base._drawn_at(ruled, 1)


def test_lynxtsr_legalize():
    start, left, up, cross = lynxtsr_base.START, lynxtsr_base.LEFT, lynxtsr_base.UP, lynxtsr_base.CROSS
    # Nothing above the first row, nothing left of the first column
    assert lynxtsr_base.legalize(np.array([[up, cross], [left, start]])).tolist() == [[start, left], [start, start]]
    assert lynxtsr_base.legalize(np.array([[start, start], [cross, start]])).tolist() == [[start, start], [up, start]]
    assert lynxtsr_base.legalize(np.array([[cross, start], [start, start]])).tolist() == [[start] * 2] * 2


def test_lynxtsr_printer():
    start, left, unsure = [9.0, 0.0, 0.0, 0.0], [0.0, 9.0, 0.0, 0.0], [0.0, 1.2, 0.0, 0.0]
    no_row = np.array([-9.0, -9.0])
    # The second column surely joins the first on every row: it merges away
    grid, rows, cols = lynxtsr_base.printer(np.array([[start, left], [start, left]], np.float32), no_row)
    assert grid.tolist() == [[0], [0]] and (rows, cols) == ([0, 1], [0])
    # Not surely enough (below the cell threshold): every place stays its own cell
    grid, _, _ = lynxtsr_base.printer(np.array([[start, unsure], [start, unsure]], np.float32), no_row)
    assert grid.tolist() == [[0, 0], [0, 0]]
    # The row head joins the second row to the first
    grid, rows, _ = lynxtsr_base.printer(np.array([[start, start], [start, start]], np.float32), np.array([-9.0, 9.0]))
    assert grid.tolist() == [[0, 0]] and rows == [0]


@pytest.mark.parametrize("assume_straight_pages", [True, False])
def test_lynxtsr_cells(assume_straight_pages):
    # A 2 x 2 grid whose first column is one cell spanning both rows
    grid = np.array([[0, 0], [2, 0]])
    probs = np.full((2, 2), 0.75, dtype=np.float32)
    post = lynxtsr_base.LynxTSRPostProcessor(assume_straight_pages)
    out = post.cells(grid, [0, 1], [0, 1], [0.0, 244.0, 488.0], [0.0, 122.0, 244.0], probs, (488, 488))
    # start_col, end_col, start_row, end_row
    assert out["logical"].tolist() == [[0, 0, 0, 1], [1, 1, 0, 0], [1, 1, 1, 1]]
    boxes = np.array([[0, 0, 0.5, 0.5], [0.5, 0, 1, 0.25], [0.5, 0.25, 1, 0.5]], dtype=np.float32)
    if not assume_straight_pages:
        boxes = np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [2, 3]], boxes[:, [0, 3]]], 1)
    np.testing.assert_allclose(out["polygons"], boxes, atol=1e-6)
    assert out["scores"].tolist() == [0.75] * 3
    # A grid too large for the merger: every place is its own cell, with a score of 1
    out = post.cells(np.zeros((1, 2), dtype=np.int64), [0], [0, 1], [0.0, 244.0, 488.0], [0.0, 488.0], None, (488, 488))
    assert out["scores"].tolist() == [1.0, 1.0] and len(out["polygons"]) == 2


def _lynxtsr_target(use_polygons):
    """2 rows x 3 columns with white between them; the second row's last cell spans two columns"""
    boxes = np.array(
        [[0.1, 0.1, 0.2, 0.2], [0.3, 0.1, 0.4, 0.2], [0.5, 0.1, 0.6, 0.2], [0.1, 0.3, 0.2, 0.4], [0.3, 0.3, 0.6, 0.4]],
        dtype=np.float32,
    )
    if use_polygons:
        boxes = np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [2, 3]], boxes[:, [0, 3]]], 1)
    logic = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [2, 2, 0, 0], [0, 0, 1, 1], [1, 2, 1, 1]])
    return {"cells": boxes, "logic": logic}


@pytest.mark.parametrize("use_polygons", [False, True])
def test_lynxtsr_build_target(use_polygons):
    t = lynxtsr_base.build_target(_lynxtsr_target(use_polygons), (488.0, 488.0), (488, 488))
    # The white between the rows spans positions 49-72, capped at 16 around the boundary (position 61)
    assert t["zones"] == [(53, 69)]
    assert t["background"].sum() == 244 - 16 and not t["background"][53:69].any()
    # One point between each pair of columns, in the middle of the white
    assert np.flatnonzero(t["col_points"]).tolist() == [61, 109] and t["col_mask"].sum() == 244
    assert t["n_cols"] == 3 and len(t["rows"]) == 2 and len(t["cols"]) == 3
    # The picture's extent covers its cells even when the padding says less (an inverted page)
    small = lynxtsr_base.build_target(_lynxtsr_target(use_polygons), (100.0, 100.0), (488, 488))
    assert small["extent"] == pytest.approx((195.2, 292.8)) and small["background"].sum() == 98 - 16
    # A table without cells has no zone and no point
    empty = lynxtsr_base.build_target(
        {"cells": np.zeros((0, 4)), "logic": np.zeros((0, 4))}, (488.0, 488.0), (488, 488)
    )
    assert empty["zones"] == [] and not empty["col_points"].any() and empty["background"].sum() == 244
    # Rows without white between them: a zone of one position at their boundary
    touching = {
        "cells": np.array([[0.1, 0.1, 0.9, 0.2], [0.1, 0.201, 0.9, 0.3]], dtype=np.float32),
        "logic": np.array([[0, 0, 0, 0], [0, 0, 1, 1]]),
    }
    assert lynxtsr_base.build_target(touching, (488.0, 488.0), (488, 488))["zones"] == [(48, 49)]


def test_lynxtsr_table_bands():
    # The middle row (then column) no cell starts or ends in, inside a cell spanning the 3 of them: it lies between
    # the edges of its neighbours
    boxes = np.array([[0, 0, 10, 30], [10, 0, 20, 10], [10, 20, 20, 30]], dtype=np.float64)
    rows, cols = lynxtsr_base._table_bands(boxes, np.array([[0, 0, 0, 2], [1, 1, 0, 0], [1, 1, 2, 2]]), 3, 2)
    assert rows == [(0, 10), (10, 20), (20, 30)] and cols == [(0, 10), (10, 20)]
    boxes = np.array([[0, 0, 30, 10], [0, 10, 10, 20], [20, 10, 30, 20]], dtype=np.float64)
    rows, cols = lynxtsr_base._table_bands(boxes, np.array([[0, 2, 0, 0], [0, 0, 1, 1], [2, 2, 1, 1]]), 2, 3)
    assert rows == [(0, 10), (10, 20)] and cols == [(0, 10), (10, 20), (20, 30)]


def test_lynxtsr_merger_labels():
    t = lynxtsr_base.build_target(_lynxtsr_target(False), (488.0, 488.0), (488, 488))
    start, left, up, cross = lynxtsr_base.START, lynxtsr_base.LEFT, lynxtsr_base.UP, lynxtsr_base.CROSS
    # The true grid: every cell starts, but the spanning one joins left
    codes, rows = lynxtsr_base.merger_labels([0.0, 122.0, 219.6, 488.0], [0.0, 122.0, 488.0], t)
    assert codes.tolist() == [[start] * 3, [start, start, left]] and rows.tolist() == [-1, 0]
    # A cut too many inside the second row: the extra row joins the row above
    codes, rows = lynxtsr_base.merger_labels([0.0, 122.0, 219.6, 488.0], [0.0, 122.0, 170.0, 488.0], t)
    assert codes[2].tolist() == [up, up, cross] and rows.tolist() == [-1, 0, 1]
    # A missing cut: the first predicted row covers both true rows, and no merge can fix it
    codes, _ = lynxtsr_base.merger_labels([0.0, 122.0, 219.6, 488.0], [40.0, 200.0, 488.0], t)
    assert (codes[0] == -1).all() and (codes[1] >= 0).all()
    # A table without cells labels nothing
    no_cells = {"cells": np.zeros((0, 4)), "logic": np.zeros((0, 4))}
    empty = lynxtsr_base.build_target(no_cells, (488.0, 488.0), (488, 488))
    codes, rows = lynxtsr_base.merger_labels([0.0, 244.0, 488.0], [0.0, 488.0], empty)
    assert codes.tolist() == [[-1, -1]] and rows.tolist() == [-1]
