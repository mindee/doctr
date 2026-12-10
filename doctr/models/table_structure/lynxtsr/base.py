# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

# Credits: ported from LynxTSR (https://github.com/torvexlabs/lynxtsr, Apache 2.0): the glue between its networks,
# unchanged in logic.

from bisect import bisect_left, bisect_right
from typing import Any

import cv2
import numpy as np

__all__ = ["LynxTSRPostProcessor"]

STEP = 2  # the splitter scores one position every 2 canvas pixels along each axis
GAP_GUARD = 0.75  # an empty strip this wide (of the median column) is a real empty column
MOVE_WIDTH = 0.6  # an empty gap that can take a cut is this many text lines' heights wide at least
MOVE_MARGIN = 0.5  # and gives a column this much more text (in lines) than the strip that loses its cut
MOVE_POOR = 0.5  # a strip can lose its cut when at most this share of the lines have text in it
MOVES = 3  # at most this many cuts move
DRAWN_STEP = 16  # grey levels a line drawn on the page stands out by
DRAWN_SHARE = 0.5  # and on at least this share of the picture's rows
ZONE_CAP = 16  # a row zone holds at most this many positions, centred on its boundary
MERGE_FRAC = 0.3  # a predicted row or column covering this share of two true ones is left out of the merger's loss

# A grid is rows x columns of OTSL classes: a cell starts here, this place belongs to the cell on its left, to the cell
# above, or to both (inside a cell that spans rows and columns)
START, LEFT, UP, CROSS = 0, 1, 2, 3


def num_positions(size: int) -> int:
    """The number of positions the splitter scores along an axis of the canvas of this size (in pixels)"""
    return int(size) // STEP


# ---- the splitter's scores -> cuts -----------------------------------------------------------------------------------
def row_cuts(scores: np.ndarray) -> list[int]:
    """One cut per run of positive score, at the run's highest score."""
    pos = np.flatnonzero(scores > 0)
    if len(pos) == 0:
        return []
    brk = np.flatnonzero(np.diff(pos) != 1)
    start = np.concatenate(([pos[0]], pos[brk + 1])).tolist()
    end = np.concatenate((pos[brk], [pos[-1]])).tolist()
    return [int(s + np.argmax(scores[s : e + 1])) for s, e in zip(start, end)]


def text_map(picture: np.ndarray) -> tuple:
    """What the column rule reads from the picture itself (its part of the canvas, BGR): the pixel columns that hold
    text, the text lines and their height."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return (_text_columns(grey), *_text_lines(grey), picture)


def column_cuts(scores: np.ndarray, covered: int, count: int, text: tuple) -> list[int]:
    """The column rule.

    The candidates are the runs of positive score, taken by their peak, then the other local peaks by score (used when
    the runs are fewer than the count asks for). A candidate is kept only if text lies between it and its nearest kept
    neighbour on each side, so two cuts never land in one white gap; an empty strip of at least GAP_GUARD of the median
    column width is a real empty column and keeps its cut. Text is looked for on the canvas: grey, ink = the minority
    side of Otsu's split, pixel rows that are ink over half the width left out (ruling lines, filled bands). A pixel
    column holds text with one ink pixel or more; two cuts have text between them with two such columns or more.

    Args:
        scores: the splitter's column scores
        covered: the number of positions the picture covers
        count: the column-count head's answer
        text: the picture's text map

    Returns:
        the column cuts, as splitter positions
    """
    n = min(covered, len(scores))
    sc = scores[:n]
    peaks = (np.flatnonzero((sc[1:-1] >= sc[:-2]) & (sc[1:-1] > sc[2:])) + 1) if n >= 3 else np.zeros(0, np.int64)
    need = max(min(max(int(count), 1), len(peaks) + 1) - 1, 0)
    if need == 0:
        return []
    # the runs of positive score within positions 1 .. n - 2, strongest peak first
    step = np.diff(np.concatenate(([0], (sc[1 : n - 1] > 0).astype(np.int8), [0])))
    ends = zip((np.flatnonzero(step == 1) + 1).tolist(), np.flatnonzero(step == -1).tolist())
    runs = [(a, e, a + int(np.argmax(sc[a : e + 1]))) for a, e in ends]
    runs.sort(key=lambda x: -sc[x[2]])
    order = peaks[np.argsort(-sc[peaks], kind="stable")].tolist()
    # one cut per run and no text test: gives the column widths, and the answer when there is nothing to test
    used = runs[:need]
    base = [b for _, _, b in used]
    if len(base) < need:
        for q in order:
            if len(base) >= need:
                break
            if q not in base and not any(a <= q <= b for a, b, _ in used):
                base.append(q)
    base = sorted(base)
    has_text, lines, height, crop = text
    cuts = base
    if need > 1 and has_text is not None:
        cuts = _one_cut_per_gap(n, sc, runs, order, base, need, has_text)
    return _into_empty_gaps(sc, cuts, lines, height, crop)


def _one_cut_per_gap(n, sc, runs, order, base, need, has_text) -> list[int]:
    """The candidates in order, each kept only with text between it and its nearest kept neighbours."""
    cum = np.concatenate(([0], np.cumsum(has_text))).tolist()
    wide = GAP_GUARD * _median(np.diff([0] + base + [n]))

    def same_gap(a: int, b: int) -> bool:
        if a > b:
            a, b = b, a
        if b - a >= wide:
            return False
        x0, x1 = (a + 1) * STEP, min(b * STEP, len(has_text))
        return not (x1 > x0 and cum[x1] - cum[x0] >= 2)

    cuts: list[int] = []
    taken: list[tuple[int, int]] = []
    for q, run in [(b, (a, e)) for a, e, b in runs] + [(q, None) for q in order]:
        if len(cuts) >= need:
            break
        if q in cuts:
            continue
        if run is None and any(a <= q <= e for a, e in taken):
            continue
        left = max([c for c in cuts if c < q], default=None)
        right = min([c for c in cuts if c > q], default=None)
        if (left is not None and same_gap(left, q)) or (right is not None and same_gap(q, right)):
            continue
        cuts.append(q)
        if run is not None:
            taken.append(run)
    return sorted(cuts)


def _text_columns(grey: np.ndarray) -> np.ndarray | None:
    """1 for every canvas pixel column that holds text, 0 elsewhere; None when no column does."""
    _, ink = cv2.threshold(grey, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if cv2.countNonZero(ink) * 2 > ink.size:
        ink = 1 - ink
    drop = cv2.reduce(ink, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel() * 2 >= ink.shape[1]
    n_drop = int(drop.sum())
    if n_drop == 0:
        col = cv2.reduce(ink, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
    elif n_drop * 2 <= len(drop):
        col = cv2.reduce(ink, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel() - ink[drop].sum(0, dtype=np.int32)
    else:
        col = ink[~drop].sum(0, dtype=np.int32)
    has = (col >= 1).astype(np.int32)
    return has if int(has.sum()) else None


def _median(v) -> float:
    s = np.sort(v)
    return 0.5 * (float(s[(len(s) - 1) // 2]) + float(s[len(s) // 2]))


def _text_lines(grey: np.ndarray) -> tuple[np.ndarray, float]:
    """The text lines of the picture: lines x width, 1 where the line has text (word spaces filled), and the line height
    in pixels."""
    h, w = grey.shape
    k = len(range(0, w, 3)) // 2
    back = np.partition(grey[:, ::3], k, axis=1)[:, k : k + 1]  # each pixel row's background = its median grey
    diff = cv2.subtract(np.maximum(grey, back), np.minimum(grey, back))
    t, ink = cv2.threshold(diff, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if t < 24:
        ink = cv2.threshold(diff, 24, 1, cv2.THRESH_BINARY)[1]
    if h >= 24:
        rule = cv2.reduce(ink, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel() * 10 >= 7 * h
        if rule.any():
            ink[:, rule] = 0  # ruling lines down
    rows = np.zeros(h + 2, np.uint8)
    rows[1:-1] = ink.max(axis=1)
    st = np.flatnonzero(rows[1:] != rows[:-1])
    a, b = st[::2], st[1::2]
    keep = b - a >= 2
    a, b = a[keep], b[keep]
    if not len(a):
        return np.zeros((0, w), np.uint8), 8
    med = _median(b - a)
    if len(a) == 1 and med > 24:
        med = 8.0
    # touching lines: split evenly
    if int(np.max(b - a)) > 1.8 * med:
        cut = []
        for p, q in zip(a.tolist(), b.tolist()):
            n = max(1, int(round((q - p) / max(med, 4.0)))) if (q - p) > 1.8 * med else 1
            e = np.linspace(p, q, n + 1).astype(int)
            cut += [(int(e[i]), int(e[i + 1])) for i in range(n) if e[i + 1] > e[i]]
        a, b = np.array([c[0] for c in cut]), np.array([c[1] for c in cut])
    occ = np.empty((len(a), w), np.uint8)
    for i, (p, q) in enumerate(zip(a.tolist(), b.tolist())):
        cv2.reduce(ink[p:q], 0, cv2.REDUCE_MAX, dst=occ[i : i + 1])
    hgt = _median(b - a)
    k = max(3, int(round(hgt * 0.8)) | 1)  # fill letter and word spaces
    return cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)), hgt


def _supports(occ, cum, hgt, strips) -> list[float]:
    """How much text lies inside each strip (a, b) of pixel columns: per line the width of its word groups that begin
    and end inside, up to 1.5 line heights = 1. A group cut by an edge of the strip belongs to neither side. `cum` = the
    running sums of `occ` along each line."""
    width = occ.shape[1]
    lo = np.array([a for a, _ in strips])
    hi = np.array([b for _, b in strips])
    x = cum[:, hi] - cum[:, lo]  # lines x strips
    left = occ[:, np.maximum(lo - 1, 0)] & occ[:, np.minimum(lo, width - 1)]
    right = occ[:, np.maximum(hi - 1, 0)] & occ[:, np.minimum(hi, width - 1)]
    left[:, lo <= 0] = 0
    right[:, hi >= width] = 0
    for line, k in zip(*np.nonzero(left)):
        z = occ[line, lo[k] : hi[k]] == 0
        x[line, k] -= z.argmax() if z.any() else hi[k] - lo[k]
    for line, k in zip(*np.nonzero(right)):
        z = occ[line, lo[k] : hi[k]][::-1] == 0
        x[line, k] -= z.argmax() if z.any() else hi[k] - lo[k]
    out = np.minimum(np.maximum(x / (1.5 * hgt), 0), 1).sum(0)
    out[hi - lo < 2] = 0.0
    return out.tolist()


def _into_empty_gaps(scores, cuts, occ, hgt, crop) -> list[int]:
    """A cut that separates almost no text moves into a clean white gap that has none: the gap must give its new column
    clearly more text than the strip that loses the cut. A cut on a line drawn on the page stays. The number of columns
    never changes."""
    n = len(scores)
    cuts = sorted(cuts)
    lines, width = occ.shape
    if not cuts or lines < 2:
        return cuts
    white = np.empty(width + 2, np.int8)
    white[0] = white[-1] = 0
    # one line may cross a gap: a spanning header
    white[1:-1] = occ.sum(axis=0, dtype=np.int32) <= 1
    st = np.flatnonzero(white[1:] != white[:-1]).tolist()  # starts and ends, in turn
    least = MOVE_WIDTH * hgt
    gaps = [(a, b) for a, b in zip(st[::2], st[1::2]) if a != 0 and b != width and b - a >= least]
    if not gaps:
        return cuts
    cum = np.zeros((lines, width + 1), np.int32)
    np.cumsum(occ, axis=1, out=cum[:, 1:])
    known: dict[int, bool] = {}

    def is_drawn(q: int) -> bool:
        if q not in known:
            known[q] = _drawn_at(crop, int(q * STEP + STEP / 2))
        return known[q]

    for _ in range(MOVES):
        px = [0] + [min(int(q * STEP + STEP), width) for q in cuts] + [width]
        inner = px[1:-1]
        free = [(a, b) for a, b in gaps if bisect_left(inner, a - 1) == bisect_right(inner, b + 1)]
        if not free:
            break
        sup = _supports(occ, cum, hgt, list(zip(px[:-1], px[1:])))
        order = sorted((s, i) for i, s in enumerate(sup) if s <= max(1.0, MOVE_POOR * lines))
        if not order:
            break
        at = [bisect_right(px, a) - 1 for a, _ in free]
        new = _supports(
            occ, cum, hgt, [(px[k], a) for k, (a, _) in zip(at, free)] + [(b, px[k + 1]) for k, (_, b) in zip(at, free)]
        )
        best = None
        for f, (a, b) in enumerate(free):
            v = min(new[f], new[f + len(free)])
            if best is None or (v, b - a) > (best[0], best[2] - best[1]):
                best = (v, a, b, at[f])
        assert best is not None  # `free` is not empty
        done = False
        for s, i in order:
            if best[0] < s + MOVE_MARGIN or i == best[3]:
                continue
            give = [c for c in (i - 1, i) if 0 <= c < len(cuts) and not is_drawn(cuts[c])]
            if not give:
                continue
            j = min(give, key=lambda c: scores[cuts[c]])
            qs = [
                q
                for q in range(max(int(np.ceil(best[1] / STEP)), 1), min(int(best[2] // STEP), n - 1))
                if q not in cuts
            ]
            if not qs:
                break
            cuts = sorted(cuts[:j] + cuts[j + 1 :] + [max(qs, key=lambda v: scores[v])])
            done = True
            break
        if not done:
            break
    return cuts


def _drawn_at(crop: np.ndarray, x: int) -> bool:
    """Is there a line drawn on the page at pixel column x of the canvas, or an edge between two background colours? On
    at least half of the rows a thin stripe must be darker or lighter than both its sides, or the colour must step,
    within 3 pixels of x."""
    h, w = crop.shape[:2]
    a, b = max(6, x - 3), min(w - 7, x + 3)
    if b < a:
        return False
    lo, hi = a - 6, b + 7
    p = crop[:, lo:hi].astype(np.int16)
    grey = p.mean(2)
    n = hi - lo
    hit = np.zeros((h, n), bool)
    for s in (2, 4):  # a stripe up to about 4 pixels wide
        c, left, right = grey[:, s : n - s], grey[:, : n - 2 * s], grey[:, 2 * s :]
        hit[:, s : n - s] |= (np.minimum(left, right) - c > DRAWN_STEP) | (c - np.maximum(left, right) > DRAWN_STEP)
    near = hit.copy()
    near[:, 1:] |= hit[:, :-1]
    near[:, :-1] |= hit[:, 1:]
    if near[:, a - lo : b - lo + 1].mean(0).max() >= DRAWN_SHARE:
        return True
    cs = np.concatenate((np.zeros((h, 1, 3)), np.cumsum(p, 1, dtype=np.float64)), 1)
    for x_ in range(a - lo, b - lo + 1):  # a step: the mean of 4 pixels on each side, 1 pixel skipped
        left_ = (cs[:, x_ - 1] - cs[:, x_ - 5]) / 4
        right_ = (cs[:, x_ + 6] - cs[:, x_ + 2]) / 4
        if (np.abs(left_ - right_).max(1) > DRAWN_STEP).mean() >= DRAWN_SHARE:
            return True
    return False


# ---- cuts -> cells -> the printer ------------------------------------------------------------------------------------
def cell_boxes(xe: list[float], ye: list[float]) -> np.ndarray:
    """The cells' boxes (x0, y0, x1, y1) from the column and row edges: rows x columns x 4, float32."""
    xe_, ye_ = np.asarray(xe), np.asarray(ye)
    b = np.empty((len(ye_) - 1, len(xe_) - 1, 4), np.float32)
    b[..., 0] = xe_[:-1][None, :]
    b[..., 1] = ye_[:-1][:, None]
    b[..., 2] = xe_[1:][None, :]
    b[..., 3] = ye_[1:][:, None]
    return b


def legalize(grid: np.ndarray) -> np.ndarray:
    """Make a grid legal, in place. Only a place that is not a cell start can change, and it changes itself only."""
    rs, cs = np.nonzero(grid)
    for r, c in zip(rs.tolist(), cs.tolist()):
        v = grid[r, c]
        if r == 0 and v in (2, 3):
            grid[r, c] = 0 if v == 2 else (1 if c > 0 else 0)
        if c == 0 and grid[r, c] in (1, 3):
            grid[r, c] = 0 if grid[r, c] == 1 else (2 if r > 0 else 0)
        v = grid[r, c]
        if v == 3:
            up_ok = r > 0 and grid[r - 1, c] in (2, 3, 1)
            left_ok = c > 0 and grid[r, c - 1] in (1, 3, 2)
            if not (up_ok and left_ok):
                grid[r, c] = 2 if up_ok else (1 if left_ok else 0)
        elif v == 2 and r > 0 and grid[r - 1, c] == 1:
            grid[r, c] = 0
        elif v == 1 and c > 0 and grid[r, c - 1] == 2:
            grid[r, c] = 0
    return grid


def collapse(grid: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """Drop the rows and columns no cell starts in. Returns the grid and the rows and columns it keeps."""
    rows, cols = np.arange(grid.shape[0]), np.arange(grid.shape[1])
    changed = True
    while changed and grid.shape[0] > 1 and grid.shape[1] > 1:
        changed = False
        kr = ~((grid == UP) | (grid == CROSS)).all(1)
        if kr.sum() < grid.shape[0] and kr.any():
            grid, rows, changed = grid[kr], rows[kr], True
        kc = ~((grid == LEFT) | (grid == CROSS)).all(0)
        if kc.sum() < grid.shape[1] and kc.any():
            grid, cols, changed = grid[:, kc], cols[kc], True
        if changed:
            grid = legalize(grid)
    return grid, rows.tolist(), cols.tolist()


def printer(
    scores: np.ndarray,
    row: np.ndarray,
    cell_threshold: float = 0.6,
    column_guard: float = 0.9,
    row_threshold: float = 0.5,
) -> tuple[np.ndarray, list[int], list[int]]:
    """The merger's cell scores and row scores -> a legal grid, and the splitter's rows and columns it keeps."""
    lg = scores.astype(np.float32)
    join_row = 1.0 / (1.0 + np.exp(-row.astype(np.float32)))
    e = np.exp(lg - lg.max(-1, keepdims=True))
    pr = e / e.sum(-1, keepdims=True)
    join_left = pr[..., 1] + pr[..., 3]
    if cell_threshold > 0:
        weak = join_left < cell_threshold
        lg[..., 1][weak] = -1e9
        lg[..., 3][weak] = -1e9
    p = lg.argmax(-1).astype(np.int64)
    if row_threshold > 0:
        idx = np.flatnonzero(join_row.reshape(-1)[1:] >= row_threshold) + 1  # the rows that join the row above
        if len(idx):
            sub = p[idx]
            p[idx] = np.where((sub == LEFT) | (sub == CROSS), CROSS, UP)
    g = legalize(p)
    if column_guard > 0:
        # a column whose every cell joins left, but not surely enough, keeps its cells
        m = ((g == LEFT) | (g == CROSS)).all(0) & (join_left.min(0).astype(np.float64) < column_guard)
        m[0] = False
        cols = np.flatnonzero(m)
        if len(cols):
            sub = g[:, cols]
            sub[sub == LEFT] = START
            sub[sub == CROSS] = UP
            g[:, cols] = sub
        g = legalize(g)
    return collapse(g)


def grid_cells(grid: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The cells (row, col, end row, end col; ends exclusive), row by row. Every place of the grid belongs to exactly
    one cell: where the grid implies two cells that overlap, a span stops at the other cell, and a place left over is
    its own cell."""
    nr, nc = grid.shape
    taken = np.zeros((nr, nc), bool)
    out = []
    for r in range(nr):
        for c in range(nc):
            if grid[r, c] != START or taken[r, c]:
                continue
            c1 = c + 1
            while c1 < nc and grid[r, c1] == LEFT and not taken[r, c1]:
                c1 += 1
            r1 = r + 1
            while r1 < nr and grid[r1, c] == UP and not (taken[r1, c:c1].any() or (grid[r1, c:c1] == START).any()):
                r1 += 1
            taken[r:r1, c:c1] = True
            out.append((r, c, r1, c1))
    for r, c in zip(*np.nonzero(~taken)):
        out.append((int(r), int(c), int(r) + 1, int(c) + 1))
    return sorted(out)


# ---- training targets ------------------------------------------------------------------------------------------------
def _table_bands(
    boxes: np.ndarray, logic: np.ndarray, nr: int, nc: int
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """The true rows' (top, bottom) and columns' (left, right) on the canvas, from the cells that start and end in them;
    a row or column that no cell starts or ends in takes the edge of its neighbour"""
    tops, bottoms = [[] for _ in range(nr)], [[] for _ in range(nr)]
    lefts, rights = [[] for _ in range(nc)], [[] for _ in range(nc)]
    for (x0, y0, x1, y1), (c0, c1, r0, r1) in zip(boxes.tolist(), logic.tolist()):
        tops[r0].append(y0)
        bottoms[r1].append(y1)
        lefts[c0].append(x0)
        rights[c1].append(x1)
    bands: list[list[tuple[float, float]]] = []
    for lo, hi in ((tops, bottoms), (lefts, rights)):
        arr: list[tuple[float | None, float | None]] = [
            (min(a) if a else None, max(b) if b else None) for a, b in zip(lo, hi)
        ]
        filled: list[tuple[float, float]] = []
        for i, (t, b) in enumerate(arr):
            if t is None:
                # The previous row's filled bottom, as the original fills them in order
                t = filled[i - 1][1] if i > 0 else (b if b is not None else 0.0)
            if b is None:
                nxt = arr[i + 1][0] if i + 1 < len(arr) else None
                b = nxt if nxt is not None else t
            filled.append((t, b))
        bands.append(filled)
    return bands[0], bands[1]


def build_target(target: dict[str, Any], extent: tuple[float, float], canvas_size: tuple[int, int]) -> dict[str, Any]:
    """docTR's labels of one table -> the splitter's targets and what the merger's labels are built from

    Each boundary between two rows is a zone: the positions strictly between the bottom of the upper row's cells and the
    top of the lower row's, at most ZONE_CAP positions centred on the boundary and at least the one that holds it. The
    positions of the picture outside every zone are the background. Each boundary between two columns is a point.

    Args:
        target: {"cells": (N, 4) boxes or (N, 4, 2) corners relative to the canvas, "logic": (N, 4) start_col, end_col,
            start_row, end_row}
        extent: the picture's height and width on the canvas, in pixels
        canvas_size: the canvas' height and width, in pixels

    Returns:
        the row zones and background, the column points and mask, the picture's extent, the number of columns, the true
        rows and columns on the canvas and the cell that holds each place of the true grid
    """
    cells = np.asarray(target["cells"], dtype=np.float32)
    if cells.ndim == 3:
        cells = np.concatenate([cells.min(axis=1), cells.max(axis=1)], axis=1)
    canvas_h, canvas_w = canvas_size
    boxes = cells.reshape(-1, 4) * np.array([canvas_w, canvas_h, canvas_w, canvas_h], np.float32)
    logic = np.asarray(target["logic"], dtype=np.int64).reshape(-1, 4)
    # The picture reaches at least as far as its cells (an inverted page has no black padding to read its edge from)
    height = max(extent[0], float(boxes[:, 3].max()) if len(boxes) else 0.0)
    width = max(extent[1], float(boxes[:, 2].max()) if len(boxes) else 0.0)
    n_rows, n_cols = num_positions(canvas_h), num_positions(canvas_w)
    down = min(n_rows, int(max(1, int(height)) / STEP) + 1)
    across = min(n_cols, int(max(1, int(width)) / STEP) + 1)
    background = np.zeros(n_rows, np.float32)
    col_mask, col_points = np.zeros(n_cols, np.float32), np.zeros(n_cols, np.float32)
    background[:down], col_mask[:across] = 1, 1
    out: dict[str, Any] = {"zones": [], "background": background, "col_points": col_points, "col_mask": col_mask}
    out["extent"] = (min(height, float(canvas_h)), min(width, float(canvas_w)))
    out.update(n_cols=1, rows=[], cols=[], occupancy={})
    if len(boxes) == 0:
        return out
    nr, nc = int(logic[:, 3].max()) + 1, int(logic[:, 1].max()) + 1
    rows, cols = _table_bands(boxes, logic, nr, nc)
    for k in range(nr - 1):
        bottom, top = rows[k][1], rows[k + 1][0]
        jb = int(((bottom + top) / 2 if top > bottom else bottom) / STEP)
        j0, j1 = (int(bottom / STEP) + 1, int(top / STEP)) if top > bottom else (jb, jb + 1)
        if j1 <= j0:
            j0, j1 = jb, jb + 1
        if j1 - j0 > ZONE_CAP:
            j0, j1 = max(j0, jb - ZONE_CAP // 2), min(j1, jb + ZONE_CAP // 2)
        j0, j1 = max(0, j0), min(n_rows, j1)
        if j1 > j0:
            out["zones"].append((j0, j1))
            background[j0:j1] = 0
    for k in range(nc - 1):
        right, left = cols[k][1], cols[k + 1][0]
        j = int(((right + left) / 2 if left > right else right) / STEP)
        if 0 <= j < n_cols:
            col_points[j] = 1
    occupancy = {}
    for idx, (c0, c1, r0, r1) in enumerate(logic.tolist()):
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                occupancy[(r, c)] = idx
    out.update(n_cols=nc, rows=rows, cols=cols, occupancy=occupancy)
    return out


def _assign(edges: list[float], bands: list[tuple[float, float]], frac: float = MERGE_FRAC) -> list[tuple[int, bool]]:
    """Each predicted band [edges[i], edges[i + 1]] -> the true band it overlaps most (else the nearest one), and
    whether it covers `frac` of two true bands (a cut that is missing: no merge can fix it)"""
    out = []
    for p0, p1 in zip(edges[:-1], edges[1:]):
        ph = max(p1 - p0, 1e-6)
        ov = sorted(
            ((max(0.0, min(p1, g1) - max(p0, g0)), g, max(g1 - g0, 1e-6)) for g, (g0, g1) in enumerate(bands)),
            reverse=True,
        )
        if ov[0][0] > 0:
            best = ov[0][1]
        else:
            best = min(range(len(bands)), key=lambda g: abs((bands[g][0] + bands[g][1]) / 2 - (p0 + p1) / 2))
        under = len(ov) > 1 and ov[1][0] >= frac * ph and ov[1][0] >= frac * ov[1][2] and ov[0][0] >= frac * ph
        out.append((best, under))
    return out


def merger_labels(xe: list[float], ye: list[float], target: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The merger's labels on a predicted grid: each predicted cell takes the true cell at its place (its row and column
    matched to the true ones); it starts a cell if that owner differs from both its left and upper neighbours', else it
    joins left, up or both. A place whose row or column covers two true ones is left out (-1). A row joins the row above
    (1) when every labelled cell of it joins up, does not (0) when none does, else is left out.

    Args:
        xe: the predicted column edges on the canvas
        ye: the predicted row edges on the canvas
        target: the table's targets (`build_target`)

    Returns:
        the cell codes (rows, cols) and the row labels (rows,)
    """
    nr, nc = len(ye) - 1, len(xe) - 1
    codes, row_labels = np.full((nr, nc), -1, np.int64), np.full(nr, -1, np.int64)
    if not target["occupancy"]:
        return codes, row_labels
    ra, ca = _assign(ye, target["rows"]), _assign(xe, target["cols"])
    owner = np.array([[target["occupancy"].get((ra[i][0], ca[j][0]), -1) for j in range(nc)] for i in range(nr)])
    for i in range(nr):
        for j in range(nc):
            up = i > 0 and owner[i, j] == owner[i - 1, j]
            left = j > 0 and owner[i, j] == owner[i, j - 1]
            codes[i, j] = CROSS if up and left else UP if up else LEFT if left else START
            if ra[i][1] or ca[j][1] or owner[i, j] < 0:
                codes[i, j] = -1
    for i in range(1, nr):
        known = codes[i] >= 0
        if known.any():
            up = np.isin(codes[i][known], (UP, CROSS))
            row_labels[i] = 1 if up.all() else 0 if not up.any() else -1
    return codes, row_labels


class LynxTSRPostProcessor:
    """The glue of LynxTSR between and after its networks: the splitter's scores -> the cuts and the cell boxes; the
    merger's scores -> a legal grid -> the cells, in docTR's format.

    Args:
        assume_straight_pages: if True, the cells are boxes (N, 4), else their four corners (N, 4, 2)
    """

    def __init__(self, assume_straight_pages: bool = True) -> None:
        self.assume_straight_pages = assume_straight_pages

    def cuts(
        self,
        row_scores: np.ndarray,
        col_scores: np.ndarray,
        count: int,
        canvas: np.ndarray,
        extent: tuple[float, float],
    ) -> tuple[list[float], list[float]]:
        """The column and row edges on the canvas, in pixels

        Args:
            row_scores: the splitter's row scores, one per row position
            col_scores: the splitter's column scores, one per column position
            count: the column-count head's answer
            canvas: the canvas, (H, W, 3) uint8 BGR, the picture at its top left
            extent: the picture's height and width on the canvas, in pixels (fractional, before rounding down)

        Returns:
            the column edges and the row edges
        """
        h, w = extent
        hi, wi = max(1, int(h)), max(1, int(w))
        down, across = min(len(row_scores), int(hi / STEP) + 1), min(len(col_scores), int(wi / STEP) + 1)
        scores = row_scores.copy()
        scores[down:] = -1e9
        rc = row_cuts(scores)
        cc = column_cuts(col_scores, across, count, text_map(canvas[:hi, :wi]))
        return [0.0] + [(q + 0.5) * STEP for q in cc] + [w], [0.0] + [(q + 0.5) * STEP for q in rc] + [h]

    def cells(
        self,
        grid: np.ndarray,
        kept_rows: list[int],
        kept_cols: list[int],
        xe: list[float],
        ye: list[float],
        cell_probs: np.ndarray | None,
        canvas_size: tuple[int, int],
    ) -> dict[str, Any]:
        """A printed grid -> the cells: boxes relative to the canvas, scores and logical coordinates

        Args:
            grid: the printed grid
            kept_rows: the splitter's rows the grid keeps
            kept_cols: the splitter's columns the grid keeps
            xe: the column edges on the canvas
            ye: the row edges on the canvas
            cell_probs: the merger's probability that a cell starts at each place of the splitter's grid (None when the
                grid was too large for the merger: every place is then its own cell, with a score of 1)
            canvas_size: the canvas' height and width, in pixels

        Returns:
            {"polygons": (N, 4) boxes (x0, y0, x1, y1), or (N, 4, 2) corners (top left, top right, bottom right, bottom
            left) when the pages are not assumed straight, relative to the canvas, "scores": (N,),
            "logical": (N, 4) start_col, end_col, start_row, end_row (0-indexed, inclusive)}
        """
        row_edges = [ye[k] for k in kept_rows] + [ye[-1]]
        col_edges = [xe[k] for k in kept_cols] + [xe[-1]]
        cells = grid_cells(grid)
        boxes = np.array(
            [[col_edges[c], row_edges[r], col_edges[c1], row_edges[r1]] for r, c, r1, c1 in cells], np.float32
        ).reshape(-1, 4)
        scores = np.array(
            [1.0 if cell_probs is None else cell_probs[kept_rows[r], kept_cols[c]] for r, c, _, _ in cells], np.float32
        )
        logical = np.array([[c, c1 - 1, r, r1 - 1] for r, c, r1, c1 in cells], np.int64).reshape(-1, 4)
        polygons = boxes / np.array([canvas_size[1], canvas_size[0]] * 2, np.float32)
        if not self.assume_straight_pages:
            x0, y0, x1, y1 = polygons.T
            polygons = np.stack([np.stack(pt, -1) for pt in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], 1).astype(
                np.float32
            )
        return {"polygons": polygons, "scores": scores, "logical": logical}
