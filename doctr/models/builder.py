# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


import bisect
import statistics
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fclusterdata

from doctr.io.elements import (
    Block,
    Document,
    Formula,
    KIEDocument,
    KIEPage,
    LayoutElement,
    Line,
    Page,
    Prediction,
    Table,
    TableCell,
    Word,
)
from doctr.models.table_structure.grid import assemble_page_table
from doctr.utils.constants import DEFAULT_PARAGRAPH_GAP
from doctr.utils.geometry import (
    estimate_page_angle,
    resolve_enclosing_bbox,
    resolve_enclosing_rbbox,
    rotate_boxes,
)
from doctr.utils.repr import NestedObject

__all__ = ["DocumentBuilder"]

# Median word height of body text relative to the page width, above which `paragraph_break` is scaled up
_BODY_WORD_HEIGHT = 0.02
# Weight of the horizontal distance to a row, relative to the vertical offset, when several rows are level with a box
_ROW_DISTANCE_WEIGHT = 0.02


class DocumentBuilder(NestedObject):
    """Implements a document builder

    Args:
        resolve_lines: whether words should be automatically grouped into lines
        resolve_blocks: whether lines should be automatically grouped into blocks
        paragraph_break: relative length of the minimum space separating paragraphs (scaled up for large type)
        export_as_straight_boxes: if True, force straight boxes in the export (fit a rectangle
            box to all rotated boxes). Else, keep the boxes format unchanged, no matter what it is.
        keep_reading_order: if True, arrange the content of every page in reading order (cf.
            :mod:`doctr.models.reading_order`). The reading direction is inferred from the recognized text.
            When a layout is available it is always preferred: the text blocks and the page furniture
            (headers, footers, ...) are taken from the layout regions.
        paragraph_gap: maximum vertical gap between stacked lines in reading order, as a multiple of
            the median element height. Applies to reading-order exports and, with `keep_reading_order=True`,
            stored blocks. To reuse a custom gap after `from_dict`, set `page.paragraph_gap` again.
    """

    def __init__(
        self,
        resolve_lines: bool = True,
        resolve_blocks: bool = False,
        paragraph_break: float = 0.035,
        export_as_straight_boxes: bool = False,
        keep_reading_order: bool = False,
        paragraph_gap: float = DEFAULT_PARAGRAPH_GAP,
    ) -> None:
        self.resolve_lines = resolve_lines
        self.resolve_blocks = resolve_blocks
        self.paragraph_break = paragraph_break
        self.export_as_straight_boxes = export_as_straight_boxes
        self.keep_reading_order = keep_reading_order
        self.paragraph_gap = paragraph_gap

    @staticmethod
    def _sort_boxes(boxes: np.ndarray, shape: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Sort bounding boxes from top to bottom, left to right

        Args:
            boxes: bounding boxes of shape (N, 4) or (N, 4, 2)
            shape: the page dimensions (height, width)

        Returns:
            tuple: indices of ordered boxes of shape (N,), boxes
                If straight boxes are passed tpo the function, boxes are unchanged
                else: boxes returned are straight boxes fitted to the straightened rotated boxes
                so that we fit the lines afterwards to the straigthened page
        """
        if boxes.ndim == 3:
            height, width = shape if shape is not None else (1024, 1024)
            scale = np.array([width, height], dtype=boxes.dtype)
            angle = estimate_page_angle(boxes * scale)
            rotated = rotate_boxes(
                loc_preds=boxes,
                angle=-angle,
                orig_shape=(height, width),
                min_angle=1.0,
            )
            # On rotated pages, detectors can output a mix of properly rotated polygons and axis-aligned
            # enclosing boxes. A box that is not itself rotated carries no rotation to remove
            if abs(angle) >= 1.0:
                edges = (boxes[:, 1] - boxes[:, 0]) * scale
                own_angle = np.rad2deg(np.arctan2(-edges[:, 1], edges[:, 0]))
                keep = np.abs(own_angle) < abs(angle) / 2
                if keep.any():
                    centers = boxes.mean(axis=1, keepdims=True)
                    new_centers = rotated.mean(axis=1, keepdims=True)
                    rotated[keep] = boxes[keep] - centers[keep] + new_centers[keep]
            boxes = np.concatenate((rotated.min(1), rotated.max(1)), -1)
        med_height = float(np.median(boxes[:, 3] - boxes[:, 1]))
        if not np.isfinite(med_height) or med_height <= 0:
            med_height = 1.0
        return (boxes[:, 0] + 2 * boxes[:, 3] / med_height).argsort(), boxes

    def _resolve_sub_lines(
        self,
        boxes: np.ndarray,
        word_idcs: list[int],
        break_dist: float | None = None,
        word_regions: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> list[list[int]]:
        """Split a line in sub_lines

        Args:
            boxes: bounding boxes of shape (N, 4)
            word_idcs: list of indexes for the words of the line
            break_dist: horizontal distance above which the line is split (defaults to `self.paragraph_break`)
            word_regions: optional region group of each box and coverage by each group (cf. `_word_regions`): the
                line is also split between two distinct regions, unless one box lies in the region of the other

        Returns:
            A list of (sub-)lines computed from the original line (words)
        """
        break_dist = self.paragraph_break if break_dist is None else break_dist
        groups, coverage = word_regions if word_regions is not None else (None, None)
        lines: list[list[int]] = []
        right, region, prev = 0.0, -1, -1  # right edge, region and last word of the current sub-line
        for idx in [word_idcs[i] for i in boxes[word_idcs, 0].argsort().tolist()]:
            box_region = -1 if groups is None else int(groups[idx])
            # A new sub-line after a gap of at least `break_dist` from the sub-line (a box can be nested in an earlier
            # one: its max right edge is used), or between two distinct regions (e.g. columns with a narrow gutter)
            if (
                not lines
                or not boxes[idx, 0] - right < break_dist
                or (
                    coverage is not None
                    and box_region >= 0
                    and region >= 0
                    and box_region != region
                    and coverage[idx, region] < 0.5
                    and coverage[prev, box_region] < 0.5
                )
            ):
                lines.append([])
                right, region = boxes[idx, 2], -1
            lines[-1].append(idx)
            right = max(right, boxes[idx, 2])
            region = box_region if region < 0 else region
            prev = idx
        return lines

    @staticmethod
    def _word_regions(
        boxes: np.ndarray,
        region_geoms: list[Any],
        region_labels: list[str],
        shape: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Assign each box to the group of the layout region covering it (or holding it horizontally)

        Args:
            boxes: bounding boxes of shape (N, 4) or (N, 4, 2)
            region_geoms: the geometries of the layout regions
            region_labels: the labels of the layout regions
            shape: the page dimensions (height, width), used to de-skew rotated pages exactly

        Returns:
            the region group of each box (-1 for none) and the coverage of each box by each group, None without regions
        """
        from doctr.models.reading_order.base import (
            _box_areas,
            _covering_regions,
            _pairwise_overlaps,
            _region_groups,
            _to_boxes,
            deskew_reading_geometries,
        )

        if len(region_geoms) == 0 or boxes.shape[0] == 0:
            return None
        word_geoms: Any = boxes
        if boxes.ndim == 3:  # de-skew the words and the regions together
            word_geoms, region_geoms = deskew_reading_geometries(
                list(boxes), region_geoms, page_shape=shape, angle_geoms=list(boxes)
            )
        regions, words = _to_boxes(region_geoms), _to_boxes(word_geoms)
        groups = np.asarray(_region_groups(regions, region_labels))
        covering = np.asarray(_covering_regions(words, regions, 0.5, region_labels))
        inter_w, inter_h = _pairwise_overlaps(words, regions)
        x_cov = inter_w / np.clip(words[:, 2:3] - words[:, 0:1], 1e-9, None)
        y_cov = inter_h / np.clip(words[:, 3:4] - words[:, 1:2], 1e-9, None)
        uncovered = np.flatnonzero(covering < 0)
        if (
            uncovered.size > 0
        ):  # e.g. a word sticking out of a region slightly too short: the smallest region holding it
            holding = (x_cov[uncovered] >= 0.9) & (y_cov[uncovered] >= 0.3)
            smallest = np.where(holding, _box_areas(regions)[None, :], np.inf).argmin(axis=1)
            covering[uncovered] = np.where(holding.any(axis=1), smallest, -1)
        coverage = np.zeros((words.shape[0], regions.shape[0]))
        np.maximum.at(coverage.T, groups, (x_cov * y_cov).T)
        return np.where(covering >= 0, groups[covering], -1), coverage

    @staticmethod
    def _resolve_rows(boxes: np.ndarray, idxs: np.ndarray, y_med: float) -> list[list[int]]:
        """Group straight boxes into visual rows

        A box joins the row whose horizontally closest boxes are the best aligned with it (less than half a median
        height apart), which follows slanted lines and keeps the rows of offset columns apart. A box right under or over
        one of them, away from the others (e.g. stacked figure labels), does not join the row.

        Args:
            boxes: straight bounding boxes of shape (N, 4)
            idxs: the order in which the boxes are visited (cf. `_sort_boxes`)
            y_med: the median box height

        Returns:
            the rows (lists of box indices)
        """
        if not y_med > 0:
            return [[idx] for idx in idxs.tolist()]
        lefts, rights = boxes[:, 0].tolist(), boxes[:, 2].tolist()
        centers = ((boxes[:, 1] + boxes[:, 3]) / 2).tolist()
        heights = (boxes[:, 3] - boxes[:, 1]).tolist()
        row_lefts: list[list[float]] = []  # sorted left edges of the boxes of each row
        row_boxes: list[list[int]] = []  # boxes of each row, sorted by left edge
        spans: list[list[float]] = []  # highest and lowest box center of each row

        def _stacked(idx: int, other: int, median: float) -> bool:
            """Whether two full-height boxes lie one over the other, `other` being level with its row"""
            overlap = min(rights[idx], rights[other]) - max(lefts[idx], lefts[other])
            return (
                overlap >= 0.5 * min(rights[idx] - lefts[idx], rights[other] - lefts[other])
                and abs(centers[idx] - centers[other]) >= y_med / 2
                and abs(centers[other] - median) < y_med / 2
                and min(heights[idx], heights[other]) >= 0.75 * y_med
            )

        def _best_row(idx: int, rows: list[int]) -> int:
            center, left, right = centers[idx], lefts[idx], rights[idx]
            best, best_key = -1, (float("inf"), float("inf"))
            for row in rows:
                if spans[row][0] >= center + y_med / 2 or spans[row][1] <= center - y_med / 2 or not row_boxes[row]:
                    continue
                # A few neighbors rather than one, so that a small mark (accent, punctuation) can't steer the box
                pos = bisect.bisect_left(row_lefts[row], left)
                nearest = sorted(
                    (max(lefts[other] - right, left - rights[other], 0.0), other)
                    for other in row_boxes[row][max(pos - 3, 0) : pos + 3]
                )[:3]
                median = statistics.median(centers[other] for _, other in nearest)
                stacked = [_stacked(idx, other, median) for _, other in nearest]
                if any(stacked) and all(dist >= y_med for (dist, _), flag in zip(nearest, stacked) if not flag):
                    continue
                offset = abs(median - center)
                # The distance breaks ties on slanted lines, where the next line can start before this one ends
                key = (offset + _ROW_DISTANCE_WEIGHT * nearest[0][0], nearest[0][0])
                if offset < y_med / 2 and key < best_key:
                    best, best_key = row, key
            return best

        def _add(row: int, idx: int) -> None:
            if row == len(row_boxes):
                row_lefts.append([])
                row_boxes.append([])
                spans.append([centers[idx], centers[idx]])
            pos = bisect.bisect_right(row_lefts[row], lefts[idx])
            row_lefts[row].insert(pos, lefts[idx])
            row_boxes[row].insert(pos, idx)
            spans[row] = [min(spans[row][0], centers[idx]), max(spans[row][1], centers[idx])]

        row_of: dict[int, int] = {}
        active: list[int] = []  # rows which can still receive a box: the boxes come roughly top to bottom
        for idx in idxs.tolist():
            active = [row for row in active if spans[row][1] > centers[idx] - 2 * y_med]
            row = _best_row(idx, active)
            if row < 0:
                row = len(row_boxes)
                active.append(row)
            _add(row, idx)
            row_of[idx] = row
        # Assign each box again once all rows exist: a box visited before the rest of its line (e.g. a short word
        # ending higher) may have joined a level row of another column
        highest, lowest = np.asarray(spans).T
        for idx in idxs.tolist():
            own = row_of[idx]
            pos = row_boxes[own].index(idx)
            del row_boxes[own][pos], row_lefts[own][pos]
            candidates = np.flatnonzero((highest < centers[idx] + y_med / 2) & (lowest > centers[idx] - y_med / 2))
            row = _best_row(idx, candidates.tolist())
            row_of[idx] = own if row < 0 else row
            _add(row_of[idx], idx)

        return [row for row in row_boxes if row]

    def _resolve_lines(
        self,
        boxes: np.ndarray,
        shape: tuple[int, int] | None = None,
        word_regions: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> list[list[int]]:
        """Order boxes to group them in lines

        Args:
            boxes: bounding boxes of shape (N, 4) or (N, 4, 2) in case of rotated bbox
            shape: the page dimensions (height, width), used to de-skew rotated pages exactly
            word_regions: optional region group of each box and coverage by each group (cf. `_word_regions`)

        Returns:
            nested list of box indices
        """
        # Sort boxes, and straighten the boxes if they are rotated
        idxs, boxes = self._sort_boxes(boxes, shape)

        # Compute median for boxes heights
        y_med = np.median(boxes[:, 3] - boxes[:, 1])

        # Group the words into visual rows
        rows = self._resolve_rows(boxes, idxs, float(y_med))

        # Split the rows horizontally, using a break distance adapted to the page spacing.
        # The gaps are collected with one vectorized pass per row (the loop is over rows, not word pairs).
        gap_chunks = []
        n_pairs = 0
        for row in rows:
            if len(row) < 2:
                continue
            row_idcs = np.asarray(row)
            row_idcs = row_idcs[np.argsort(boxes[row_idcs, 0], kind="stable")]
            n_pairs += row_idcs.shape[0] - 1
            gap_chunks.append(boxes[row_idcs[1:], 0] - np.maximum.accumulate(boxes[row_idcs, 2])[:-1])
        all_gaps = np.concatenate(gap_chunks) if gap_chunks else np.empty(0, dtype=boxes.dtype)
        pos_gaps = all_gaps[all_gaps > 0]
        # Median word height, converted to width units
        aspect = (shape[0] / shape[1]) if shape is not None else 1.0
        floor = float(y_med) * aspect
        cap = self.paragraph_break * max(1.0, floor / _BODY_WORD_HEIGHT)
        if pos_gaps.shape[0] >= 5 and pos_gaps.shape[0] >= 0.5 * n_pairs:
            break_dist = min(cap, max(3.0 * float(np.median(pos_gaps)), floor))
        elif n_pairs >= 5:
            break_dist = min(cap, floor)
        else:
            break_dist = self.paragraph_break

        lines = []
        for row in rows:
            lines.extend(self._resolve_sub_lines(boxes, row, break_dist, word_regions))

        return lines

    @staticmethod
    def _resolve_blocks(boxes: np.ndarray, lines: list[list[int]]) -> list[list[list[int]]]:
        """Order lines to group them in blocks

        Args:
            boxes: bounding boxes of shape (N, 4) or (N, 4, 2)
            lines: list of lines, each line is a list of idx

        Returns:
            nested list of box indices
        """
        # Resolve enclosing boxes of lines
        if boxes.ndim == 3:
            box_lines: np.ndarray = np.asarray([
                resolve_enclosing_rbbox([tuple(boxes[idx, :, :]) for idx in line]) for line in lines
            ])
        else:
            _box_lines = [
                resolve_enclosing_bbox([(tuple(boxes[idx, :2]), tuple(boxes[idx, 2:])) for idx in line])
                for line in lines
            ]
            box_lines = np.asarray([(x1, y1, x2, y2) for ((x1, y1), (x2, y2)) in _box_lines])

        # Compute geometrical features of lines to clusterize
        # Clusterizing only with box centers yield to poor results for complex documents
        if boxes.ndim == 3:
            box_features: np.ndarray = np.stack(
                (
                    (box_lines[:, 0, 0] + box_lines[:, 0, 1]) / 2,
                    (box_lines[:, 0, 0] + box_lines[:, 2, 0]) / 2,
                    (box_lines[:, 0, 0] + box_lines[:, 2, 1]) / 2,
                    (box_lines[:, 0, 1] + box_lines[:, 2, 1]) / 2,
                    (box_lines[:, 0, 1] + box_lines[:, 2, 0]) / 2,
                    (box_lines[:, 2, 0] + box_lines[:, 2, 1]) / 2,
                ),
                axis=-1,
            )
        else:
            box_features = np.stack(
                (
                    (box_lines[:, 0] + box_lines[:, 3]) / 2,
                    (box_lines[:, 1] + box_lines[:, 2]) / 2,
                    (box_lines[:, 0] + box_lines[:, 2]) / 2,
                    (box_lines[:, 1] + box_lines[:, 3]) / 2,
                    box_lines[:, 0],
                    box_lines[:, 1],
                ),
                axis=-1,
            )
        # Compute clusters
        clusters = fclusterdata(box_features, t=0.1, depth=4, criterion="distance", metric="euclidean")

        _blocks: dict[int, list[int]] = {}
        # Form clusters
        for line_idx, cluster_idx in enumerate(clusters):
            if cluster_idx in _blocks.keys():
                _blocks[cluster_idx].append(line_idx)
            else:
                _blocks[cluster_idx] = [line_idx]

        # Retrieve word-box level to return a fully nested structure
        blocks = [[lines[idx] for idx in block] for block in _blocks.values()]

        return blocks

    def _build_layout_elements(self, regions: dict[str, Any] | None, straight: bool) -> list[LayoutElement]:
        """Convert a raw layout prediction into exportable `LayoutElement` objects.

        Args:
            regions: a layout prediction `{"boxes": (R, 4) | (R, 4, 2), "class_names": [...], "scores": [...]}`
                as returned by a `LayoutPredictor`, or None
            straight: whether to export the geometries as straight boxes (else as polygons), as the words of the page

        Returns:
            list of `LayoutElement` (empty if no layout was provided).
        """
        if regions is None or len(regions.get("boxes", [])) == 0:
            return []
        boxes = np.asarray(regions["boxes"])
        class_names = regions.get("class_names") or ["" for _ in range(len(boxes))]
        scores = regions.get("scores")
        scores = scores if scores is not None else [1.0 for _ in range(len(boxes))]

        elements: list[LayoutElement] = []
        for box, cname, score in zip(boxes, class_names, scores):
            elements.append(
                LayoutElement(
                    layout_type=str(cname), confidence=float(score), geometry=self._export_geometry(box, straight)
                )
            )
        return elements

    def _build_tables(
        self,
        boxes: np.ndarray,
        word_preds: list[tuple[str, float]],
        page_table: dict[str, Any] | list[dict[str, Any]] | None,
        page_shape: tuple[int, int],
        straight: bool,
    ) -> tuple[list[Table], np.ndarray]:
        """Build the tables of a page from their structure and the words of the page.

        Args:
            boxes: word boxes of the page, of shape (N, 4) or (N, 4, 2), in relative coordinates
            word_preds: list of (text, confidence) for each of the N words
            page_table: the table structure prediction(s) for the page. Either a single grid
                `{"cells": [{"geometry", "score", "row_start", "row_end", "col_start", "col_end"}], "num_rows",
                "num_cols"}` (cell geometries in page-relative coordinates), a list of such grids, or None. The cells
                may list the indices of their words (`"words"`, cf. `TablePredictor.predict_regions`), otherwise the
                words are assigned to them
            page_shape: the (height, width) of the page
            straight: whether to export the geometries as straight boxes (else as polygons), as the words of the page

        Returns:
            a tuple with the list of `Table` objects of the page (one per provided table) and a boolean mask of
            shape (N,) that is True for words assigned to a table (to be removed from `blocks`)
        """
        consumed = np.zeros(boxes.shape[0], dtype=bool)
        raw_tables = [] if page_table is None else [page_table] if isinstance(page_table, dict) else list(page_table)
        tables: list[Table] = []
        for raw in raw_tables:
            if not raw or len(raw.get("cells", [])) == 0:
                continue
            cells, num_rows, num_cols = assemble_page_table(raw["cells"], boxes, page_shape, consumed)
            table_cells = []
            for cell in cells:
                words = [word_preds[idx] for idx in cell["words"]]
                table_cells.append(
                    TableCell(
                        value=" ".join(value for value, _ in words),
                        # An empty cell falls back to the score of the table model
                        confidence=float(np.mean([conf for _, conf in words])) if words else float(cell["score"] or 0),
                        geometry=self._export_geometry(cell["geometry"], straight),
                        row_start=cell["row_start"],
                        row_end=cell["row_end"],
                        col_start=cell["col_start"],
                        col_end=cell["col_end"],
                        objectness_score=cell["score"],
                    )
                )
            pts = np.concatenate([cell["geometry"] for cell in cells])
            (xmin, ymin), (xmax, ymax) = pts.min(axis=0), pts.max(axis=0)
            # The cells made from words have no score
            scores = [cell["score"] for cell in cells if cell["score"] is not None]
            tables.append(
                Table(
                    cells=table_cells,
                    num_rows=num_rows,
                    num_cols=num_cols,
                    geometry=self._export_geometry(
                        np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]), straight
                    ),
                    confidence=float(np.mean(scores)) if scores else 0.0,
                )
            )
        return tables, consumed

    def _build_formulas(self, page_formulas: list[dict[str, Any]] | None, straight: bool) -> list[Formula]:
        """Build the formulas of a page from their recognition

        Args:
            page_formulas: the formulas recognized on the page `{"geometry", "value", "confidence", "score"}`
                (cf. `FormulaPredictor.predict_regions`), with a straight box (4,) or a polygon (4, 2) in relative
                coordinates, or None
            straight: whether to export the geometries as straight boxes (else as polygons)

        Returns:
            the list of `Formula` objects of the page, the empty predictions left out
        """
        formulas: list[Formula] = []
        for raw in page_formulas or []:
            if not raw.get("value"):
                continue
            formulas.append(
                Formula(
                    value=raw["value"],
                    confidence=float(raw["confidence"]),
                    geometry=self._export_geometry(raw["geometry"], straight),
                    objectness_score=None if raw.get("score") is None else float(raw["score"]),
                )
            )
        return formulas

    @staticmethod
    def _export_geometry(geometry: Any, straight: bool) -> Any:
        """Export a geometry as a straight 2-point box or as a 4-point polygon, with Python floats

        Args:
            geometry: a straight box `(xmin, ymin, xmax, ymax)` / `((xmin, ymin), (xmax, ymax))` or a (4, 2) polygon,
                in relative coordinates
            straight: whether to export a straight box (the box enclosing a polygon), else a polygon

        Returns:
            `((xmin, ymin), (xmax, ymax))` if `straight`, else the 4 points of the polygon
        """
        pts = np.asarray(geometry, dtype=np.float64).reshape(-1, 2)
        if straight:
            (xmin, ymin), (xmax, ymax) = pts.min(axis=0), pts.max(axis=0)
            return ((float(xmin), float(ymin)), (float(xmax), float(ymax)))
        if len(pts) == 2:  # a straight box, exported as its polygon
            (xmin, ymin), (xmax, ymax) = pts
            pts = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
        return tuple((float(x), float(y)) for x, y in pts)

    def _build_blocks(
        self,
        boxes: np.ndarray,
        objectness_scores: np.ndarray,
        word_preds: list[tuple[str, float]],
        crop_orientations: list[dict[str, Any]],
        shape: tuple[int, int] | None = None,
        layout: list[LayoutElement] | None = None,
        font_styles: list[dict[str, Any]] | None = None,
    ) -> list[Block]:
        """Gather independent words in structured blocks

        Args:
            boxes: bounding boxes of all detected words of the page, of shape (N, 4) or (N, 4, 2)
            objectness_scores: objectness scores of all detected words of the page, of shape N
            word_preds: list of all detected words of the page, of shape N
            crop_orientations: list of dictoinaries containing
                the general orientation (orientations + confidences) of the crops
            shape: the page dimensions (height, width), used to de-skew rotated pages exactly when
                resolving lines
            layout: optional layout regions of the page
            font_styles: optional, the font style of each word of the page

        Returns:
            list of block elements
        """
        if boxes.shape[0] != len(word_preds):
            raise ValueError(f"Incompatible argument lengths: {boxes.shape[0]}, {len(word_preds)}")

        if boxes.shape[0] == 0:
            return []

        straight_or_rotated = boxes if boxes.ndim == 3 else boxes[:, :4]
        if not self.resolve_lines:
            # One line for all boxes, one block for the line
            lines = [self._sort_boxes(straight_or_rotated, shape)[0].tolist()]
        else:
            word_regions = (
                self._word_regions(boxes, [elt.geometry for elt in layout], [elt.type for elt in layout], shape)
                if layout
                else None
            )
            lines = self._resolve_lines(straight_or_rotated, shape, word_regions)
        blocks = (
            self._resolve_blocks(straight_or_rotated, lines)
            if self.resolve_lines and self.resolve_blocks and len(lines) > 1
            else [lines]
        )

        def _word(idx: int) -> Word:
            return Word(
                *word_preds[idx],
                self._export_geometry(straight_or_rotated[idx], boxes.ndim != 3),
                float(objectness_scores[idx]),
                crop_orientations[idx],
                font_styles[idx] if font_styles is not None else None,
            )

        return [Block([Line([_word(idx) for idx in line]) for line in block]) for block in blocks]

    @staticmethod
    def _words_to_boxes(words: list[Word]) -> np.ndarray:
        """Rebuild a localization array from word geometries (rotated polygons or straight boxes)."""
        geoms = [np.asarray(word.geometry, dtype=np.float32) for word in words]
        if len(geoms) > 0 and geoms[0].shape == (4, 2):
            return np.stack(geoms)  # (N, 4, 2) rotated polygons
        return np.asarray(
            [[g[0][0], g[0][1], g[1][0], g[1][1]] for g in geoms], dtype=np.float32
        )  # (N, 4) straight boxes

    def _apply_reading_order(self, page: Page) -> None:
        """Arrange the blocks of a page in reading order, in place.

        Args:
            page: the page whose blocks should be reordered in place
        """
        from doctr.io.exporters import _reading_order_signature, _store_reading_order, page_reading_order

        if not page.blocks:
            return

        collapse = not self.resolve_lines
        if collapse:
            words = [word for block in page.blocks for line in block.lines for word in line.words]
            if len(words) < 2:
                return
            word_boxes = self._words_to_boxes(words)
            word_regions = self._word_regions(
                word_boxes, [elt.geometry for elt in page.layout], [elt.type for elt in page.layout], page.dimensions
            )
            groups = self._resolve_lines(word_boxes, page.dimensions, word_regions)
            page.blocks = [Block([Line([words[idx] for idx in group]) for group in groups])]

        # With the figures: the result is stored back in the cache read by the exports
        items, labels, direction = page_reading_order(page, include_figures=True)
        blocks = [item for item in items if isinstance(item, Block)]
        page.blocks = (
            [Block(lines=[Line([word for block in blocks for line in block.lines for word in line.words])])]
            if collapse
            else blocks
        )
        if not collapse:
            # The page now *is* the reading order, so an export would recompute the very same linearization.
            # Re-key the cached result to the new block list so the first export reuses it.
            # Skipped when collapsing: the single flattened line no longer matches the line-level items.
            _store_reading_order(page, _reading_order_signature(page, "auto"), (items, labels, direction))

    def extra_repr(self) -> str:
        return (
            f"resolve_lines={self.resolve_lines}, resolve_blocks={self.resolve_blocks}, "
            f"paragraph_break={self.paragraph_break}, "
            f"export_as_straight_boxes={self.export_as_straight_boxes}, "
            f"keep_reading_order={self.keep_reading_order}"
        )

    def __call__(
        self,
        pages: list[np.ndarray],
        boxes: list[np.ndarray],
        objectness_scores: list[np.ndarray],
        text_preds: list[list[tuple[str, float]]],
        page_shapes: list[tuple[int, int]],
        crop_orientations: list[list[dict[str, Any]]],
        orientations: list[dict[str, Any]] | None = None,
        languages: list[dict[str, Any]] | None = None,
        regions: list[dict[str, Any] | None] | None = None,
        tables: Sequence[dict[str, Any] | list[dict[str, Any]] | None] | None = None,
        formulas: Sequence[list[dict[str, Any]] | None] | None = None,
        font_styles: list[list[dict[str, Any]]] | None = None,
    ) -> Document:
        """Re-arrange detected words into structured blocks

        Args:
            pages: list of N elements, where each element represents the page image
            boxes: list of N elements, where each element represents the localization predictions, of shape (*, 4)
                or (*, 4, 2) for all words for a given page
            objectness_scores: list of N elements, where each element represents the objectness scores
            text_preds: list of N elements, where each element is the list of all word prediction (text + confidence)
            page_shapes: shape of each page, of size N
            crop_orientations: list of N elements, where each element is
                a dictionary containing the general orientation (orientations + confidences) of the crops
            orientations: optional, list of N elements,
                where each element is a dictionary containing the orientation (orientation + confidence)
            languages: optional, list of N elements,
                where each element is a dictionary containing the language (language + confidence)
            regions: optional, list of N elements, where each element is a layout prediction
                `{"boxes": (R, 4|4x2), "class_names": [...], "scores": [...]}` attached to each page
            tables: optional, list of N elements, where each element is the table structure prediction(s) of a
                page: a single grid `{"cells": [...], "num_rows": int, "num_cols": int}` or a list of such grids
                (one per table region detected by the layout model). Words assigned to any table are removed from
                the `blocks` output of that page.
            formulas: optional, list of N elements, where each element is the list of formulas recognized on a page
                `{"geometry", "value", "confidence", "score"}` (cf. `FormulaPredictor.predict_regions`)
            font_styles: optional, list of N elements, where each element is the list of the font styles of the
                words of a page (cf. `FontStylePredictor`)

        Returns:
            document object
        """
        expected_len = len(boxes)
        if any(
            len(arg) != expected_len for arg in (pages, text_preds, crop_orientations, objectness_scores, page_shapes)
        ):
            raise ValueError("All arguments are expected to be lists of the same size")

        _orientations = orientations if isinstance(orientations, list) else [None] * len(boxes)
        _languages = languages if isinstance(languages, list) else [None] * len(boxes)
        _regions = regions if isinstance(regions, list) else [None] * len(boxes)
        _tables = tables if isinstance(tables, list) else [None] * len(boxes)
        _formulas = formulas if isinstance(formulas, list) else [None] * len(boxes)
        _font_styles = font_styles if isinstance(font_styles, list) else [None] * len(boxes)
        if self.export_as_straight_boxes and len(boxes) > 0:
            # If boxes are already straight OK, else fit a bounding rect
            if boxes[0].ndim == 3:
                # Iterate over pages and boxes
                boxes = [np.concatenate((p_boxes.min(1), p_boxes.max(1)), 1) for p_boxes in boxes]

        _pages = []
        for (
            page,
            _idx,
            shape,
            page_boxes,
            loc_scores,
            word_preds,
            word_crop_orientations,
            orientation,
            language,
            page_regions,
            page_table,
            page_formulas,
            word_font_styles,
        ) in zip(  # noqa: E501
            pages,
            range(len(boxes)),
            page_shapes,
            boxes,
            objectness_scores,
            text_preds,
            crop_orientations,
            _orientations,
            _languages,
            _regions,
            _tables,
            _formulas,
            _font_styles,
        ):
            # One decision for every geometry of the page: 2-point boxes if the words are straight boxes (straight
            # pages, or `export_as_straight_boxes`), else 4-point polygons
            straight = page_boxes.ndim != 3
            # Build the page tables and flag the words that belong to a table
            page_tables, consumed = self._build_tables(page_boxes, word_preds, page_table, shape, straight)
            if consumed.any():
                # Remove the words assigned to a table from the regular blocks output
                keep = ~consumed
                page_boxes = page_boxes[keep]
                loc_scores = loc_scores[keep]
                word_preds = [wp for wp, k in zip(word_preds, keep) if k]
                word_crop_orientations = [co for co, k in zip(word_crop_orientations, keep) if k]
                if word_font_styles is not None:
                    word_font_styles = [fs for fs, k in zip(word_font_styles, keep) if k]

            page_layout = self._build_layout_elements(page_regions, straight)
            page_blocks = self._build_blocks(
                page_boxes,
                loc_scores,
                word_preds,
                word_crop_orientations,
                shape,
                page_layout,
                word_font_styles,
            )
            _page = Page(
                page,
                page_blocks,
                _idx,
                shape,
                orientation,
                language,
                page_layout,
                page_tables,
                self._build_formulas(page_formulas, straight),
            )
            _page.paragraph_gap = self.paragraph_gap
            if self.keep_reading_order:
                self._apply_reading_order(_page)

            _pages.append(_page)

        return Document(_pages)


class KIEDocumentBuilder(DocumentBuilder):
    """Implements a KIE document builder

    Args:
        resolve_lines: whether words should be automatically grouped into lines
        resolve_blocks: whether lines should be automatically grouped into blocks
        paragraph_break: relative length of the minimum space separating paragraphs (scaled up for large type)
        export_as_straight_boxes: if True, force straight boxes in the export (fit a rectangle
            box to all rotated boxes). Else, keep the boxes format unchanged, no matter what it is.
        keep_reading_order: if True, arrange the content of every page in reading order (cf.
            :mod:`doctr.models.reading_order`). The reading direction is inferred from the recognized text.
            When a layout is available it is always preferred: the text blocks and the page furniture
            (headers, footers, ...) are taken from the layout regions.
    """

    def __init__(self, *args: Any, paragraph_gap: float = DEFAULT_PARAGRAPH_GAP, **kwargs: Any) -> None:
        # ``paragraph_gap`` was added as the sixth positional argument of the parent builder. Keep KIE from
        # accepting a non-default value through that legacy positional form as well as through the keyword form.
        if len(args) == 6:
            if paragraph_gap != DEFAULT_PARAGRAPH_GAP:
                raise ValueError("paragraph_gap was specified both positionally and by keyword")
            paragraph_gap = args[-1]
            args = args[:-1]
        if paragraph_gap != DEFAULT_PARAGRAPH_GAP:
            raise ValueError("paragraph_gap is only supported for OCR documents, not KIE documents")
        super().__init__(*args, paragraph_gap=paragraph_gap, **kwargs)

    def __call__(  # ty: ignore[incompatible-method-override]
        self,
        pages: list[np.ndarray],
        boxes: list[dict[str, np.ndarray]],
        objectness_scores: list[dict[str, np.ndarray]],
        text_preds: list[dict[str, list[tuple[str, float]]]],
        page_shapes: list[tuple[int, int]],
        crop_orientations: list[dict[str, list[dict[str, Any]]]],
        orientations: list[dict[str, Any]] | None = None,
        languages: list[dict[str, Any]] | None = None,
        regions: list[dict[str, Any] | None] | None = None,
        tables: Sequence[dict[str, Any] | list[dict[str, Any]] | None] | None = None,
        formulas: Sequence[list[dict[str, Any]] | None] | None = None,
        font_styles: list[dict[str, list[dict[str, Any]]]] | None = None,
    ) -> KIEDocument:
        """Re-arrange detected words into structured predictions

        Args:
            pages: list of N elements, where each element represents the page image
            boxes: list of N dictionaries, where each element represents the localization predictions for a class,
                of shape (*, 5) or (*, 6) for all predictions
            objectness_scores: list of N dictionaries, where each element represents the objectness scores for a class
            text_preds: list of N dictionaries, where each element is the list of all word prediction
            page_shapes: shape of each page, of size N
            crop_orientations: list of N dictonaries, where each element is
                a list containing the general crop orientations (orientations + confidences) of the crops
            orientations: optional, list of N elements,
                where each element is a dictionary containing the orientation (orientation + confidence)
            languages: optional, list of N elements,
                where each element is a dictionary containing the language (language + confidence)
            regions: optional, list of N elements, where each element is a layout prediction
                `{"boxes": (R, 4|4x2), "class_names": [...], "scores": [...]}` attached to each page
            tables: optional, list of N elements, where each element is the table structure prediction(s) of a
                page: a single grid `{"cells": [...], "num_rows": int, "num_cols": int}` or a list of such grids
                (one per table region detected by the layout model). Words assigned to any table are removed from
                the `blocks` output of that page. Unused for KIE documents, as tables are not supported in KIE.
            formulas: optional, list of N elements, where each element is the list of formulas recognized on a page.
                Unused for KIE documents, as formulas are not supported in KIE.
            font_styles: optional, list of N dictionaries, where each element is the list of the font styles of the
                predictions of a class

        Returns:
            document object
        """
        expected_len = len(boxes)
        if any(
            len(arg) != expected_len for arg in (pages, text_preds, crop_orientations, objectness_scores, page_shapes)
        ):
            raise ValueError("All arguments are expected to be lists of the same size")
        _orientations = orientations if isinstance(orientations, list) else [None] * len(boxes)
        _languages = languages if isinstance(languages, list) else [None] * len(boxes)
        _regions = regions if isinstance(regions, list) else [None] * len(boxes)
        _font_styles = font_styles if isinstance(font_styles, list) else [None] * len(boxes)
        if self.export_as_straight_boxes and len(boxes) > 0:
            # If boxes are already straight OK, else fit a bounding rect
            if next(iter(boxes[0].values())).ndim == 3:
                straight_boxes: list[dict[str, np.ndarray]] = []
                # Iterate over pages
                for p_boxes in boxes:
                    # Iterate over boxes of the pages
                    straight_boxes_dict = {}
                    for k, box in p_boxes.items():
                        straight_boxes_dict[k] = np.concatenate((box.min(1), box.max(1)), 1)
                    straight_boxes.append(straight_boxes_dict)
                boxes = straight_boxes

        _pages = [
            KIEPage(
                page,
                {
                    k: self._build_blocks(
                        page_boxes[k],
                        loc_scores[k],
                        word_preds[k],
                        word_crop_orientations[k],
                        shape,
                        page_font_styles[k] if page_font_styles is not None else None,
                    )
                    for k in page_boxes.keys()
                },
                _idx,
                shape,
                orientation,
                language,
                self._build_layout_elements(page_regions, all(b.ndim != 3 for b in page_boxes.values())),
            )
            for page, _idx, shape, page_boxes, loc_scores, word_preds, word_crop_orientations, orientation, language, page_regions, page_font_styles in zip(  # noqa: E501
                pages,
                range(len(boxes)),
                page_shapes,
                boxes,
                objectness_scores,
                text_preds,
                crop_orientations,
                _orientations,
                _languages,
                _regions,
                _font_styles,
            )
        ]

        return KIEDocument(_pages)

    def _build_blocks(  # ty: ignore[incompatible-method-override]
        self,
        boxes: np.ndarray,
        objectness_scores: np.ndarray,
        word_preds: list[tuple[str, float]],
        crop_orientations: list[dict[str, Any]],
        shape: tuple[int, int] | None = None,
        font_styles: list[dict[str, Any]] | None = None,
    ) -> list[Prediction]:
        """Gather independent words in structured blocks

        Args:
            boxes: bounding boxes of all detected words of the page, of shape (N, 4) or (N, 4, 2)
            objectness_scores: objectness scores of all detected words of the page
            word_preds: list of all detected words of the page, of shape N
            crop_orientations: list of orientations for each word crop
            shape: the page dimensions (height, width), used to de-skew rotated pages exactly
            font_styles: optional, the font style of each prediction

        Returns:
            list of block elements
        """
        if boxes.shape[0] != len(word_preds):
            raise ValueError(f"Incompatible argument lengths: {boxes.shape[0]}, {len(word_preds)}")

        if boxes.shape[0] == 0:
            return []

        # Decide whether we try to form lines
        _boxes = boxes
        idxs, _ = self._sort_boxes(_boxes if _boxes.ndim == 3 else _boxes[:, :4], shape)
        predictions = [
            Prediction(
                value=word_preds[idx][0],
                confidence=word_preds[idx][1],
                geometry=self._export_geometry(boxes[idx] if boxes.ndim == 3 else boxes[idx, :4], boxes.ndim != 3),
                objectness_score=float(objectness_scores[idx]),
                crop_orientation=crop_orientations[idx],
                font_style=font_styles[idx] if font_styles is not None else None,
            )
            for idx in idxs
        ]
        return predictions
