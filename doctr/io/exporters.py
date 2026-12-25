# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from html import escape as _html_escape
from html.entities import html5
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, cast
from xml.etree import ElementTree as ET
from xml.etree.ElementTree import Element as ETElement
from xml.etree.ElementTree import SubElement

import numpy as np

import doctr
from doctr.io.figures import FigureEncoder, is_picture_label, picture_regions
from doctr.utils.common_types import BoundingBox

if TYPE_CHECKING:  # pragma: no cover
    from doctr.io.elements import Block, Formula, KIEPage, LayoutElement, Line, Page, Table

__all__ = [
    "AsciiDocExporter",
    "DocumentExportsMixin",
    "HTMLExporter",
    "KIEPageExportsMixin",
    "MarkdownExporter",
    "PageExportsMixin",
    "TextExporter",
    "XMLExporter",
    "page_reading_order",
]


def _export_as(exporters: dict[str, Any], format: str, **kwargs: Any) -> Any:
    fmt = format.strip().lower()
    if fmt not in exporters:
        raise ValueError(f"unsupported export format '{format}', should be one of {sorted(exporters)}")
    return exporters[fmt](**kwargs)


def to_json_safe(value: Any) -> Any:
    """Recursively convert NumPy containers and scalars into built-in Python types.

    Args:
        value: any exported value

    Returns:
        the same value with every NumPy array converted to nested tuples and every NumPy scalar to its
        Python equivalent
    """
    if isinstance(value, np.ndarray):
        return value.item() if value.ndim == 0 else tuple(to_json_safe(item) for item in value)
    if isinstance(value, np.generic):  # np.float32, np.int64, np.bool_, ...
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(to_json_safe(item) for item in value)
    if isinstance(value, (list, set, frozenset)):
        return [to_json_safe(item) for item in value]
    return value


_LIST_LABELS = {"list_item"}
# Characters / line markers that carry a structural meaning and are escaped to preserve the raw OCR text
_MD_SPECIAL_CHARS = "\\`*_~[]|#<>"
_MD_LINE_MARKERS = "-+>#=`"
# Ordered list marker at the start of a line, e.g. "3." or "3)"
_MD_ORDERED_MARKER = re.compile(r"^(\s*\d{1,9})([.)])(?=\s|$)")
# A named character reference, e.g. "&copy;": Markdown reads it as the character it names
_MD_ENTITY = re.compile(r"&([A-Za-z][A-Za-z0-9]*;)")
# Written as character references: a backslash only escapes some of them in AsciiDoc, and is otherwise kept as is
_ADOC_SPECIAL_CHARS = "\\`*_#^~|+{}[]<>$"
# Ordered list ("1.", "a.", "iv)"), admonition ("NOTE:") or attribute entry (":name:") at the start of a line
_ADOC_LINE_PREFIX = re.compile(
    r"^\s*(?:(?:(?:\d+|[a-zA-Z]|[ivxIVX]+)[.)]|(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION):)(?=[ \t])"
    r"|:!?\w[^:]*:(?=[ \t]|$))"
)
_ADOC_LINE_MARKERS = "=*.-/+"
# Thematic break, or delimiter of a nested table
_ADOC_BREAK = re.compile(r"^\s*(?:'{3,}|!={3,})\s*$")
# E-mail address, left unescaped so Asciidoctor links the whole address (a character reference would split it)
_ADOC_EMAIL = re.compile(r"\w[\w.%+-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*\.[a-zA-Z]{2,4}\b")
# One character of the sequences that AsciiDoc does not render as they are: (C), (R), (TM), -- and ... (replaced with a
# symbol), the apostrophe between letters (made a curly one: "D'LA" -> "D’LA"), a named character reference ("&copy;"),
# an index term ("((a))") and the marker of a description list, "::" or ";;" before a space or the end of the text. A
# single ";" after a character reference reads as ";;" too: "a[1];" -> "a&#91;1&#93;;"
_ADOC_REPLACEMENT = re.compile(
    r"\((?=(?:C|R|TM)\))|-(?=-)|\.(?=\.\.)|(?<=\w)'(?=\w)"
    r"|&(?=[a-zA-Z]{2,}\d{0,2};)|\((?=\()|:(?=:(?:\s|$))|(?<=;);(?=\s|$)"
)


def _covering_region_indices(
    geoms: list[Any],
    region_geoms: list[Any],
    min_coverage: float = 0.5,
    region_labels: list[str] | None = None,
) -> list[int]:
    """Return the index of the layout region each geometry is assigned to (-1 for none)

    Same criterion as :func:`doctr.models.reading_order.assign_layout_labels`, on geometries in the same frame.
    """
    from doctr.models.reading_order.base import _covering_regions, _to_boxes

    if len(region_geoms) == 0 or len(geoms) == 0:
        return [-1] * len(geoms)
    return _covering_regions(_to_boxes(geoms), _to_boxes(region_geoms), min_coverage, region_labels)


def _merge_overlapping_regions(elt_regions: list[int], region_geoms: list[Any], region_labels: list[str]) -> list[int]:
    """Map the layout region of each element (-1 for none) to its group of overlapping regions of the same label"""
    from doctr.models.reading_order.base import _region_groups, _to_boxes

    if len(region_geoms) < 2:
        return list(elt_regions)
    groups = _region_groups(_to_boxes(region_geoms), region_labels)
    return [groups[reg] if reg >= 0 else reg for reg in elt_regions]


def _is_atomic(element: Any) -> bool:
    """Whether a reading-order element is an item of its own (a table, a formula or a figure), not a text line"""
    from doctr.io.elements import Formula, LayoutElement, Table

    return isinstance(element, (Table, Formula, LayoutElement))


def _xyxy(geometry: Any) -> tuple[float, float, float, float]:
    """Return the enclosing box (xmin, ymin, xmax, ymax) of a box or a polygon"""
    pts = np.asarray(geometry, dtype=np.float64).reshape(-1, 2)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _join_caption_lines(lines: list[str]) -> str:
    """Join the lines of a caption, mending the words hyphenated at a line break ("dif-" + "ferent")"""
    text = ""
    for line in (line.strip() for line in lines):
        if not line:
            continue
        if text.endswith("-") and line[0].islower():
            fragment = text[:-1].rsplit(" ", 1)[-1]
            text = text[:-1] + line if fragment.isalpha() and fragment.islower() else text + line
        else:
            text = f"{text} {line}" if text else line
    return text


def _reading_order_signature(page: "Page", direction: str) -> tuple[Any, ...]:
    """Return a cheap fingerprint of a page, used to invalidate the reading-order cache

    It covers the direction, paragraph gap and identity of the blocks (with their line count), tables, formulas
    and layout regions.
    In-place edits of the words of a line are not detected: drop `_reading_order_cache` after such edits.
    """
    return (
        direction,
        page.paragraph_gap,
        tuple((id(block), len(block.lines)) for block in page.blocks),
        tuple(id(table) for table in getattr(page, "tables", ()) or ()),
        tuple(id(formula) for formula in getattr(page, "formulas", ()) or ()),
        tuple(id(region) for region in getattr(page, "layout", ()) or ()),
    )


def _store_reading_order(page: "Page", signature: tuple[Any, ...], result: tuple[Any, ...]) -> None:
    """Memoize a reading-order result on the page, ignoring pages that reject attribute assignment."""
    try:
        page._reading_order_cache = (signature, result)
    except AttributeError:  # pragma: no cover
        pass


def page_reading_order(
    page: "Page", direction: str = "auto", include_figures: bool = False
) -> tuple[list[Any], list[str | None], str]:
    """Linearize the content of a page (blocks, tables, formulas and optionally figures) in reading order

    The result is cached on the page, so a page exported to several formats is ordered once. The figures always take
    part in the ordering, `include_figures` only controls whether they are returned.

    Args:
        page: the page to linearize
        direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
        include_figures: whether to return the figure regions too

    Returns:
        the ordered items, their layout label (None without layout) and the effective reading direction
    """
    from doctr.models.reading_order import ReadingOrderPredictor, deskew_reading_geometries, resolve_reading_segments

    signature = _reading_order_signature(page, direction)
    cached = getattr(page, "_reading_order_cache", None)
    if cached is not None and cached[0] == signature:
        cached_items, cached_labels, resolved = cached[1]
        return _select_items(list(cached_items), list(cached_labels), resolved, include_figures)

    lines = [line for block in page.blocks for line in block.lines]
    words = [word for line in lines for word in line.words]
    language = page.language.get("value") if isinstance(page.language, dict) else None
    direction = ReadingOrderPredictor(direction=direction).resolve_direction(
        [word.value for word in words], language=language
    )
    # Lines, tables and figures (as floats) and formulas (in the text flow) are ordered together
    elements: list[Any] = [*lines, *page.tables, *getattr(page, "formulas", []), *picture_regions(page)]
    items: list[Any] = []
    labels: list[str | None] = []
    if len(elements) > 0:
        # De-skew once so labeling, ordering and region grouping share the same upright frame; the page angle is
        # estimated from the word polygons, which carry the detection model's true orientation
        elt_geoms, region_geoms = deskew_reading_geometries(
            [elt.geometry for elt in elements],
            [region.geometry for region in page.layout],
            page_shape=page.dimensions,
            angle_geoms=[word.geometry for word in words],
        )
        region_labels = [region.type for region in page.layout]
        elt_regions = _covering_region_indices(elt_geoms, region_geoms, region_labels=region_labels)
        elt_labels = _element_labels(page, elements, elt_geoms, elt_regions, region_geoms)
        segments = resolve_reading_segments(
            elt_geoms,
            direction=direction,
            labels=[_order_label(elt, label) for elt, label in zip(elements, elt_labels)],
            paragraph_gap=page.paragraph_gap,
            page_shape=page.dimensions,
            column_voters=_column_voters(elements, elt_geoms, elt_regions, region_geoms, region_labels),
            region_groups=_merge_overlapping_regions(elt_regions, region_geoms, region_labels),
        )
        items, labels = _segments_to_items(page, elements, segments, elt_labels, elt_regions)
    _store_reading_order(page, signature, (items, labels, direction))
    return _select_items(list(items), list(labels), direction, include_figures)


def _element_labels(
    page: "Page", elements: list[Any], elt_geoms: list[Any], elt_regions: list[int], region_geoms: list[Any]
) -> list[str | None]:
    """Return the layout label of each element: the label of its layout region (None for none), 'Table' for a table,
    'Formula' for a formula

    A figure takes its own type, unless it lies in page furniture (e.g. a logo in the page header): it is then read with
    the furniture, along with its text.
    """
    from doctr.io.elements import Formula, LayoutElement, Table
    from doctr.models.reading_order import layout_label_role
    from doctr.models.reading_order.base import _FURNITURE_ROLES

    region_labels = [str(region.type) for region in page.layout]
    labels: list[str | None] = [region_labels[reg] if reg >= 0 else None for reg in elt_regions]
    furniture = [reg for reg, label in enumerate(region_labels) if layout_label_role(label) in _FURNITURE_ROLES]
    figures = [idx for idx, elt in enumerate(elements) if isinstance(elt, LayoutElement)]
    in_furniture = _covering_region_indices(
        [elt_geoms[idx] for idx in figures], [region_geoms[reg] for reg in furniture]
    )
    region_index = {id(region): reg for reg, region in enumerate(page.layout)}
    furniture_of_figure: dict[int, str] = {}  # figure region index -> label of the furniture holding it
    for idx, reg in zip(figures, in_furniture):
        labels[idx] = region_labels[furniture[reg]] if reg >= 0 else elements[idx].type
        if reg >= 0:
            furniture_of_figure[region_index[id(elements[idx])]] = region_labels[furniture[reg]]
    for idx, elt in enumerate(elements):
        if isinstance(elt, Table):
            labels[idx] = "Table"
        elif isinstance(elt, Formula):
            labels[idx] = "Formula"
        elif not isinstance(elt, LayoutElement) and elt_regions[idx] in furniture_of_figure:
            labels[idx] = furniture_of_figure[elt_regions[idx]]
    return labels


def _order_label(element: Any, label: str | None) -> str | None:
    """Return the label used to order an element: a text line in a table or figure region keeps the label of its
    region, but is grouped into paragraphs like regular text"""
    from doctr.io.elements import LayoutElement, Table
    from doctr.models.reading_order import layout_label_role
    from doctr.models.reading_order.base import _float_text_label

    if not isinstance(element, (Table, LayoutElement)) and layout_label_role(label) == "float":
        return _float_text_label(str(label))
    return label


def _column_voters(
    elements: list[Any], elt_geoms: list[Any], elt_regions: list[int], region_geoms: list[Any], region_labels: list[str]
) -> list[bool]:
    """Return the elements voting in the multi-column detection

    Page-wide figures and tables do not vote, nor do the text lines of a page-wide table region: its cells (e.g. the
    amounts of a receipt detected as a table) would read as columns.
    """
    from doctr.io.elements import LayoutElement, Table
    from doctr.models.reading_order import normalize_layout_label
    from doctr.models.reading_order.base import _to_boxes

    boxes = _to_boxes(elt_geoms)
    span = float(boxes[:, 2].max() - boxes[:, 0].min()) or 1.0
    region_boxes = _to_boxes(region_geoms)
    wide_tables = {
        reg
        for reg, (label, box) in enumerate(zip(region_labels, region_boxes))
        if normalize_layout_label(label) == "table" and box[2] - box[0] > 0.5 * span
    }
    return [
        not (box[2] - box[0] > 0.5 * span) if isinstance(elt, (LayoutElement, Table)) else reg not in wide_tables
        for elt, box, reg in zip(elements, boxes, elt_regions)
    ]


def _segments_to_items(
    page: "Page", elements: list[Any], segments: list[list[int]], elt_labels: list[str | None], elt_regions: list[int]
) -> tuple[list[Any], list[str | None]]:
    """Turn reading-ordered segments of elements into page items: one block per paragraph, one block per list item
    (a list item wrapped over several lines is one block), tables, formulas and figures as they are

    The artefacts of a block follow its first line; those of blocks without lines go to the last block.
    """
    from doctr.io.elements import Formula, Table
    from doctr.models.reading_order import normalize_layout_label

    artefacts = _ArtefactClaims(page.blocks)
    items: list[Any] = []
    labels: list[str | None] = []
    list_region: int | None = None  # region of the list item being built
    for run in (run for segment in segments for run in _float_runs(elements, segment)):
        first, label = elements[run[0]], elt_labels[run[0]]
        if _is_atomic(first):
            items.append(first)
            labels.append("Table" if isinstance(first, Table) else "Formula" if isinstance(first, Formula) else label)
            list_region = None
        elif normalize_layout_label(label) in _LIST_LABELS:
            # One bullet per list-item region: consecutive lines of the same region are a single bullet
            for idx in run:
                region = elt_regions[idx]
                if region != -1 and region == list_region:
                    items[-1] = artefacts.block([*items[-1].lines, elements[idx]], items[-1].artefacts)
                else:
                    items.append(artefacts.block([elements[idx]]))
                    labels.append(label)
                    list_region = region
        else:
            items.append(artefacts.block([elements[idx] for idx in run]))
            labels.append(label)
            list_region = None
    artefacts.attach_leftovers(items)
    return items, labels


class _ArtefactClaims:
    """Hand the artefacts of the page blocks over to the blocks built in reading order

    Args:
        blocks: the blocks of the page
    """

    def __init__(self, blocks: list[Any]) -> None:
        self.owner = {id(line): idx for idx, block in enumerate(blocks) for line in block.lines}
        self.pending = {idx: list(block.artefacts) for idx, block in enumerate(blocks) if block.artefacts}

    def block(self, lines: list[Any], artefacts: list[Any] | None = None) -> Any:
        """Build a block, which claims the artefacts of the blocks its lines come from (unless already claimed)"""
        from doctr.io.elements import Block

        claimed = list(artefacts or [])
        for line in lines:
            owner = self.owner.get(id(line))
            if owner is not None and owner in self.pending:
                claimed.extend(self.pending.pop(owner))
        return Block(lines=lines, artefacts=claimed)

    def attach_leftovers(self, items: list[Any]) -> None:
        """Attach the artefacts of blocks without any line to the last block, so they stay on the page"""
        from doctr.io.elements import Block

        leftover = [artefact for artefacts in self.pending.values() for artefact in artefacts]
        last_block = next((item for item in reversed(items) if isinstance(item, Block)), None)
        if leftover and last_block is not None:
            last_block.artefacts = [*last_block.artefacts, *leftover]


def _float_runs(elements: list[Any], segment: list[int]) -> list[list[int]]:
    """Split the tables, formulas and figures out of a segment (a figure in page furniture can share one)"""
    runs: list[list[int]] = []
    for idx in segment:
        is_atomic = _is_atomic(elements[idx])
        if runs and not is_atomic and not _is_atomic(elements[runs[-1][-1]]):
            runs[-1].append(idx)
        else:
            runs.append([idx])
    return runs


def _select_items(
    items: list[Any], labels: list[str | None], direction: str, include_figures: bool
) -> tuple[list[Any], list[str | None], str]:
    """Drop the figures from a linearization, unless requested"""
    from doctr.io.elements import LayoutElement

    if include_figures:
        return items, labels, direction
    kept = [(item, label) for item, label in zip(items, labels) if not isinstance(item, LayoutElement)]
    return [item for item, _ in kept], [label for _, label in kept], direction


@lru_cache(maxsize=65536)
def _word_direction(text: str) -> str | None:
    """The direction of the strong characters of a word ('ltr' or 'rtl'), None when it has none (digits, symbols)"""
    from doctr.models.reading_order.base import _RTL_BIDI_CATEGORIES

    rtl_count = ltr_count = 0
    for char in text:
        bidi = unicodedata.bidirectional(char)
        rtl_count += bidi in _RTL_BIDI_CATEGORIES
        ltr_count += bidi == "L"
    if rtl_count == ltr_count == 0:
        return None
    return "rtl" if rtl_count > ltr_count else "ltr"


def _is_number(text: str) -> bool:
    """Whether a word is a number: European or Arabic digits with separators such as '3.12' or '1,000'"""
    return any(char.isdigit() for char in text) and all(
        unicodedata.bidirectional(char) in ("EN", "AN", "ES", "ET", "CS") for char in text
    )


def _line_render_direction(line: "Line", page_direction: str, auto: bool) -> str:
    """Resolve the base direction used to order the words of a line.

    For vertical pages the words are always read top to bottom. For horizontal pages, when the page direction
    was inferred automatically, each line gets its own base direction: a line starts with a strong character of
    its base direction (as in the Unicode bidirectional algorithm), i.e. its rightmost word is right-to-left in a
    right-to-left line and its leftmost word is left-to-right in a left-to-right line. A line that fits only one
    of them takes it (e.g. a Latin quotation on an Arabic page is read left to right), any other line keeps the page
    direction. When the direction is set explicitly, it is applied uniformly to every line.
    """
    if page_direction in ("ttb-rtl", "ttb-ltr") or not auto or len(line.words) <= 1:
        return page_direction
    # The builder sorts every line by the left edge of its words, as the left-to-right branch of ordered_line_words does
    directions = [direction for direction in (_word_direction(word.render()) for word in line.words) if direction]
    if not directions:
        return page_direction
    fits_ltr, fits_rtl = directions[0] == "ltr", directions[-1] == "rtl"
    if fits_ltr != fits_rtl:
        return "ltr" if fits_ltr else "rtl"
    return page_direction


def _embedded_runs_in_order(words: list[Any], base: str) -> list[Any]:
    """Read the runs of words written against the base direction of a line in their own direction.

    In a right-to-left line, a run of left-to-right words (e.g. a product name in Latin script in an Arabic
    sentence) is displayed from left to right, and the other way around. The words between two words of such a
    run that have no strong direction (digits, symbols) belong to the run.

    Args:
        words: the words of the line, in the visual order of the base direction
        base: the base direction of the line, 'ltr' or 'rtl'

    Returns:
        the words of the line, ordered logically
    """
    other = "ltr" if base == "rtl" else "rtl"
    directions = [_word_direction(word.render()) for word in words]
    ordered: list[Any] = []
    idx = 0
    while idx < len(words):
        if directions[idx] != other:
            ordered.append(words[idx])
            idx += 1
            continue
        # In a right-to-left line, a number just to the right of a left-to-right run ends that run (UBA rule W7):
        # "Windows 10", "Python 3.12". This is not applied to right-to-left runs in a left-to-right line, where
        # "Chapter 12 <title>" is as common as "<title> 12".
        start = idx
        while base == "rtl" and start > 0 and directions[start - 1] is None and _is_number(words[start - 1].render()):
            ordered.pop()
            start -= 1
        # Extend the run up to its last word in the other direction, before the next word in the base direction
        end = cursor = idx
        while cursor < len(words) and directions[cursor] != base:
            if directions[cursor] == other:
                end = cursor
            cursor += 1
        ordered.extend(words[start : end + 1][::-1])
        idx = end + 1
    return ordered


def ordered_line_words(line: "Line", direction: str = "ltr", auto: bool = False) -> list[Any]:
    """Return the words of a line in reading order.

    The direction is the base direction of the line: in a horizontal line, the runs of words written in the
    other direction (e.g. Latin words in an Arabic line) keep their own order.

    Args:
        line: the line whose words should be ordered
        direction: the reading direction resolved for the page
        auto: whether the page direction was inferred (each line then gets its own base direction)

    Returns:
        the words of the line, ordered logically
    """
    direction = _line_render_direction(line, direction, auto)
    if direction in ("ttb-rtl", "ttb-ltr"):
        return sorted(line.words, key=lambda word: float(np.asarray(word.geometry, dtype=np.float64)[..., 1].mean()))
    if direction == "rtl":
        words = sorted(line.words, key=lambda word: -float(np.asarray(word.geometry, dtype=np.float64)[..., 0].mean()))
        return _embedded_runs_in_order(words, "rtl")
    return _embedded_runs_in_order(list(line.words), "ltr")


# The font style attributes rendered by the text exporters, and the values rendered as plain text
_STYLE_ATTRIBUTES = ("bold", "italic", "underline", "strikethrough", "highlight", "color")
# The default text color is not marked up, nor white text, which would be invisible on a white page
_PLAIN_COLORS = {"black", "white"}


def _word_style(word: Any) -> tuple[Any, ...]:
    """The font style attributes of a word rendered by the text exporters (all None when not detected)"""
    font_style = getattr(word, "font_style", None) or {}
    return tuple((font_style.get(attribute) or {}).get("value") for attribute in _STYLE_ATTRIBUTES)


def _style_runs(words: list[Any]) -> list[tuple[list[Any], dict[str, Any]]]:
    """Group consecutive words sharing the same font style, so that a styled phrase is marked up only once

    Args:
        words: the words, in reading order

    Returns:
        the runs of words, each with its font style {"bold": bool | None, "underline": str | None, ...}
    """
    runs: list[tuple[list[Any], dict[str, Any]]] = []
    previous = None
    for word in words:
        style = _word_style(word)
        if runs and style == previous:
            runs[-1][0].append(word)
        else:
            runs.append(([word], dict(zip(_STYLE_ATTRIBUTES, style))))
        previous = style
    return runs


def predictions_in_reading_order(page: "KIEPage", predictions: list[Any], direction: str = "auto") -> list[Any]:
    """Sort the predictions of a single KIE detection class in reading order.

    Args:
        page: the KIE page the predictions belong to (used for its dimensions and detected language)
        predictions: the predictions of one detection class
        direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'

    Returns:
        the predictions, ordered logically
    """
    from doctr.models.reading_order import ReadingOrderPredictor

    if len(predictions) < 2:
        return list(predictions)
    language = page.language.get("value") if isinstance(page.language, dict) else None
    order = ReadingOrderPredictor(direction=direction)(
        [prediction.geometry for prediction in predictions],
        texts=[prediction.value for prediction in predictions],
        language=language,
        page_shape=page.dimensions,
    )
    return [predictions[idx] for idx in order]


class _FigurePlan(NamedTuple):
    """Figures of a page to export, by item index"""

    markup: dict[int, str]  # figure markup
    captions: set[int]  # captions rendered with their figure
    hidden: set[int]  # text left out of the export


class _PageFigures:
    """The figures of a linearized page, in the upright frame of the reading order

    Args:
        page: the page
        items: the linearized page content, figures included
        labels: the layout label of each item
    """

    def __init__(self, page: "Page", items: list[Any], labels: list[str | None]) -> None:
        from doctr.io.elements import Block
        from doctr.models.reading_order import deskew_reading_geometries

        self.items, self.labels = items, labels
        # Same upright frame as the reading order, for the items and the lines of the blocks
        block_lines = [(idx, line) for idx, item in enumerate(items) if isinstance(item, Block) for line in item.lines]
        upright, upright_regions = deskew_reading_geometries(
            [item.geometry for item in items] + [line.geometry for _, line in block_lines],
            [region.geometry for region in page.layout],
            page_shape=page.dimensions,
            angle_geoms=[word.geometry for block in page.blocks for line in block.lines for word in line.words],
        )
        self.boxes = [_xyxy(geom) for geom in upright[: len(items)]]
        self.line_boxes: dict[int, list[tuple[float, ...]]] = {}
        for (owner, _), geom in zip(block_lines, upright[len(items) :]):
            self.line_boxes.setdefault(owner, []).append(_xyxy(geom))
        self.region_of = _covering_region_indices(
            upright[: len(items)], upright_regions, region_labels=[region.type for region in page.layout]
        )

    def in_furniture(self, fig: int) -> bool:
        """Whether a figure is read with the page furniture"""
        from doctr.models.reading_order import layout_label_role
        from doctr.models.reading_order.base import _FURNITURE_ROLES

        return layout_label_role(self.labels[fig]) in _FURNITURE_ROLES

    def without_furniture(self, figs: list[int]) -> tuple[list[int], set[int]]:
        """Leave out the figures read with the page furniture

        Returns:
            the other figures, and the text of the figures left out
        """
        furniture = [fig for fig in figs if self.in_furniture(fig)]
        return [fig for fig in figs if fig not in furniture], {text for fig in furniture for text in self.text_of(fig)}

    def _inside(self, idx: int, fig: int) -> bool:
        """Whether each line of a block lies in a figure, by at least half of its area"""
        target = self.boxes[fig]

        def _coverage(box: tuple[float, ...]) -> float:
            inter = max(min(box[2], target[2]) - max(box[0], target[0]), 0.0) * max(
                min(box[3], target[3]) - max(box[1], target[1]), 0.0
            )
            return inter / max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)

        return all(_coverage(box) >= 0.5 for box in self.line_boxes.get(idx, [self.boxes[idx]]))

    def _is_block(self, idx: int) -> bool:
        from doctr.io.elements import Block

        return 0 <= idx < len(self.items) and isinstance(self.items[idx], Block)

    def _is_caption(self, idx: int) -> bool:
        from doctr.models.reading_order import normalize_layout_label

        return self._is_block(idx) and normalize_layout_label(self.labels[idx]) == "caption"

    def text_of(self, fig: int) -> set[int]:
        """The blocks inside a figure and labeled as part of it (or as furniture, for a figure in furniture)"""
        from doctr.models.reading_order import layout_label_role
        from doctr.models.reading_order.base import _FURNITURE_ROLES

        in_furniture = self.in_furniture(fig)
        return {
            idx
            for idx in range(len(self.items))
            if self._is_block(idx)
            and (
                is_picture_label(self.labels[idx])
                or (in_furniture and layout_label_role(self.labels[idx]) in _FURNITURE_ROLES)
            )
            and self._inside(idx, fig)
        }

    def _caption_run(self, start: int) -> tuple[int, ...]:
        """The caption blocks of the caption region of a block (a caption region can span several blocks)"""
        if self.region_of[start] == -1:
            return (start,)
        return tuple(
            idx
            for idx in range(len(self.items))
            if self._is_caption(idx) and self.region_of[idx] == self.region_of[start]
        )

    def _distance(self, run: tuple[int, ...], target: int) -> float:
        from doctr.models.reading_order.base import _caption_distance

        run_box = tuple(func(self.boxes[idx][k] for idx in run) for k, func in enumerate((min, min, max, max)))
        return _caption_distance(run_box, self.boxes[target])

    def _table_without_caption(self, idx: int, run: tuple[int, ...]) -> bool:
        """Whether a table stands next to a caption run, without its own caption on its other side"""
        from doctr.io.elements import Table

        if not (0 <= idx < len(self.items) and isinstance(self.items[idx], Table)):
            return False
        return not self._is_caption(idx + 1 if idx > run[-1] else idx - 1)

    def captions(self, figures: list[int]) -> dict[int, tuple[int, ...]]:
        """Pair figures and captions: each caption read right before a figure, or right after the text inside it, goes
        to its closest float (a table without caption competes for it), and each figure keeps its closest caption

        Args:
            figures: the figures to caption

        Returns:
            the caption blocks of each captioned figure
        """
        claims: dict[tuple[int, ...], list[int]] = {}
        for fig in figures:
            after = fig + 1
            while self._is_block(after) and not self._is_caption(after) and self._inside(after, fig):
                after += 1
            for cap in (fig - 1, after):
                if self._is_caption(cap):
                    claims.setdefault(self._caption_run(cap), []).append(fig)
        captions: dict[int, tuple[int, ...]] = {}
        for run, candidates in claims.items():
            tables = [idx for idx in (run[0] - 1, run[-1] + 1) if self._table_without_caption(idx, run)]
            best = min([*candidates, *tables], key=lambda target: self._distance(run, target))
            if best in tables or (
                best in captions and self._distance(captions[best], best) <= self._distance(run, best)
            ):
                continue
            captions[best] = run
        return captions


def _html_decorations(text: str, style: dict[str, Any], color: bool) -> str:
    """Wrap a styled run in the HTML elements of its underline, text color and highlight

    Args:
        text: the run, already escaped and marked up
        style: the font style of the run
        color: whether the text color is rendered

    Returns:
        the decorated run
    """
    if style.get("underline") == "single":
        text = f"<u>{text}</u>"
    elif style.get("underline") == "double":
        text = f'<u style="text-decoration-style: double">{text}</u>'
    if color and style.get("color") and style["color"] not in _PLAIN_COLORS:
        text = f'<span style="color: {style["color"]}">{text}</span>'
    highlight = style.get("highlight")
    if highlight and highlight != "none":
        # `<mark>` is yellow by default
        text = (
            f"<mark>{text}</mark>" if highlight == "yellow" else f'<mark style="background: {highlight}">{text}</mark>'
        )
    return text


class _PageTextExporter:
    """Shared logic of the reading-order-aware text exporters

    Subclasses define the format specifics: headings, bullets, escaping, line finalization, tables and figures.

    Args:
        font_style: whether the font style detected for the words (`detect_font_style=True`) is marked up (bold,
            italic, underline, strikethrough, colors): False exports the plain text
    """

    def __init__(self, font_style: bool = True) -> None:
        self.font_style = font_style

    headings: ClassVar[dict[str, str]] = {}
    bullet: ClassVar[str] = "- "
    block_break: ClassVar[str] = "\n\n"
    page_break: ClassVar[str] = "\n\n"
    # Whether the format can render figures
    supports_figures: ClassVar[bool] = False
    # Rendered for a figure without pixels
    figure_placeholder: ClassVar[str] = ""

    def escape_text(self, text: str) -> str:
        """Escape the characters carrying a structural meaning in the target format"""
        return text

    def finalize_line(self, line: str) -> str:
        """Neutralize the block-level markers a line must not start with in the target format"""
        return line

    def render_table(self, table: "Table", escape: bool = True) -> str:
        """Render a recognized table in the target format"""
        raise NotImplementedError

    def render_formula(self, formula: "Formula", escape: bool = True) -> str:
        """Render a recognized formula in the target format (its LaTeX source is never escaped as text)"""
        return formula.value

    def render_figure(self, source: str | None, caption: str | None = None, escape: bool = True) -> str:
        """Render a figure in the target format

        Args:
            source: the image source (data URI or relative path), None to render the placeholder
            caption: the unescaped caption of the figure, if any
            escape: whether to escape the characters carrying a structural meaning

        Returns:
            the figure markup
        """
        return self.figure_placeholder

    def render_heading(self, norm_label: str, lines: list[str], escape: bool = True) -> str:
        """Render a heading in the target format"""
        return self.headings[norm_label] + " ".join(lines)

    def render_list_item(self, lines: list[str], escape: bool = True) -> str:
        """Render a list item in the target format"""
        text = " ".join(lines)
        return self.bullet + (self.finalize_line(text) if escape else text)

    def render_list(self, items: list[str]) -> str:
        """Render a list from its rendered items in the target format"""
        return "\n".join(items)

    def render_paragraph(self, lines: list[str], escape: bool = True) -> str:
        """Render a paragraph in the target format"""
        return "\n".join(self.finalize_line(line) if escape else line for line in lines)

    def class_header(self, class_name: str, escape: bool = True) -> str:
        """Render the header of a detection class in a KIE export"""
        raise NotImplementedError

    def render_styled(self, text: str, style: dict[str, Any]) -> str:
        """Mark up a run of words sharing the same font style (cf. `Word.font_style`) in the target format

        Args:
            text: the text of the run, already escaped
            style: the font style of the run, {"bold": bool | None, "italic": ..., "underline": "none" | "single" |
                "double" | None, "strikethrough": ..., "highlight": "none" | color name | None, "color": ...}

        Returns:
            the marked up text
        """
        return text

    def _words_text(self, words: list[Any], escape: bool) -> str:
        """Render words in reading order, marking up their font style when it was detected"""
        runs = []
        style_runs = _style_runs(words) if self.font_style else [(list(words), {})]
        for run_words, style in style_runs:
            text = " ".join(word.render() for word in run_words)
            text = self.escape_text(text) if escape else text
            runs.append(self.render_styled(text, style) if text.strip() else text)
        return " ".join(runs)

    def _line_text(self, line: "Line", direction: str, escape: bool) -> str:
        """Render the text of a line, ordering the words according to the reading direction."""
        return self._words_text(ordered_line_words(line, direction), escape)

    def _block_lines(self, block: "Block", direction: str, escape: bool, auto: bool) -> list[str]:
        """Render the non-empty lines of a block"""
        lines = [self._line_text(line, _line_render_direction(line, direction, auto), escape) for line in block.lines]
        return [line for line in lines if line.strip()]

    def _plan_figures(
        self,
        page: "Page",
        items: list[Any],
        labels: list[str | None],
        encoder: FigureEncoder,
        direction: str,
        escape: bool,
        auto: bool,
        include_furniture: bool = True,
    ) -> "_FigurePlan":
        """Render the figures of a page, with their caption when they carry their pixels

        Args:
            page: the page to export
            items: the linearized page content, figures included
            labels: the layout label of each item
            encoder: the figure encoder
            direction: the effective reading direction
            escape: whether to escape the characters carrying a structural meaning
            auto: whether the reading direction was detected automatically
            include_furniture: whether page headers, page footers and footnotes are exported

        Returns:
            the figure markup, the captions rendered with their figure and the text to leave out
        """
        from doctr.io.elements import LayoutElement

        figure_idcs = [idx for idx, item in enumerate(items) if isinstance(item, LayoutElement)]
        render = self.supports_figures and encoder.enabled
        if not figure_idcs or not (render or not include_furniture):
            return _FigurePlan({}, set(), set())

        figures = _PageFigures(page, items, labels)
        hidden: set[int] = set()
        if not include_furniture:
            # Figures read with the page furniture are left out with it, along with their text
            figure_idcs, hidden = figures.without_furniture(figure_idcs)
        if not render or not figure_idcs:
            return _FigurePlan({}, set(), hidden)

        sources = {idx: encoder.source(page, items[idx], rank) for rank, idx in enumerate(figure_idcs, start=1)}
        # Only a figure exported with its pixels makes its text redundant, and takes a caption as alternative text
        shown = [idx for idx in figure_idcs if sources[idx] is not None]
        hidden |= {text for idx in shown for text in figures.text_of(idx)}
        captions = figures.captions(shown)
        markup: dict[int, str] = {}
        consumed: set[int] = set()
        for idx in figure_idcs:
            caption = self._caption_text([items[cap] for cap in captions.get(idx, ())], direction, auto)
            if caption is not None:
                consumed.update(captions[idx])
            markup[idx] = self.render_figure(sources[idx], caption, escape=escape)
        return _FigurePlan(markup, consumed, hidden)

    def _caption_text(self, blocks: list[Any], direction: str, auto: bool) -> str | None:
        """Join the lines of the caption blocks of a figure into one caption (None without any text)"""
        lines = [line for block in blocks for line in self._block_lines(block, direction, False, auto)]
        return _join_caption_lines(lines) or None

    def export_page(
        self,
        page: "Page",
        direction: str = "auto",
        escape: bool = True,
        include_furniture: bool = True,
        block_break: str | None = None,
        images: "str | FigureEncoder | None" = "placeholder",
    ) -> str:
        """Export a page, with its content sorted in reading order.

        Args:
            page: the page to export
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            escape: whether the characters or markers carrying a structural meaning should be neutralized
            include_furniture: whether page headers, page footers and footnotes should be included
            block_break: the string inserted between two blocks (the format-specific default when None)
            images: how to render the figures: 'none', 'placeholder', 'embedded', or a
                :class:`~doctr.io.FigureEncoder` (required for 'referenced')

        Returns:
            the exported page as a string
        """
        from doctr.io.elements import Formula, LayoutElement, Table
        from doctr.models.reading_order import layout_label_role, normalize_layout_label
        from doctr.models.reading_order.base import _FURNITURE_ROLES

        auto = direction == "auto"
        encoder = FigureEncoder.resolve(images)
        items, labels, direction = page_reading_order(page, direction, include_figures=True)
        figures, absorbed_captions, figure_text = self._plan_figures(
            page, items, labels, encoder, direction, escape, auto, include_furniture=include_furniture
        )
        parts: list[str] = []
        list_group: list[str] = []

        def _flush_list() -> None:
            if list_group:
                parts.append(self.render_list(list_group))
                list_group.clear()

        for index, (item, label) in enumerate(zip(items, labels)):
            if not include_furniture and layout_label_role(label) in _FURNITURE_ROLES:
                continue
            if isinstance(item, LayoutElement):
                if figures.get(index):
                    _flush_list()
                    parts.append(figures[index])
                continue
            if index in absorbed_captions or index in figure_text:
                continue
            if isinstance(item, (Table, Formula)):
                _flush_list()
                rendered = (
                    self.render_table(item, escape=escape)
                    if isinstance(item, Table)
                    else self.render_formula(item, escape=escape)
                )
                if rendered:
                    parts.append(rendered)
                continue
            item_lines = self._block_lines(item, direction, escape, auto)
            if len(item_lines) == 0:
                continue
            norm_label = normalize_layout_label(label)
            if layout_label_role(label) == "float":
                # Text of a table or figure region without structure: one paragraph per row
                _flush_list()
                parts.extend(self.render_paragraph([line], escape) for line in item_lines)
            elif norm_label in self.headings:
                _flush_list()
                parts.append(self.render_heading(norm_label, item_lines, escape))
            elif norm_label in _LIST_LABELS:
                # A list item (possibly wrapped over several lines) renders as a single bullet
                list_group.append(self.render_list_item(item_lines, escape))
            else:
                _flush_list()
                parts.append(self.render_paragraph(item_lines, escape))
        _flush_list()
        return (self.block_break if block_break is None else block_break).join(parts)

    def export_kie_page(self, page: "KIEPage", direction: str = "auto", escape: bool = True) -> str:
        """Export a KIE page, with the predictions of each class sorted in reading order.

        Args:
            page: the KIE page to export
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            escape: whether the characters or markers carrying a structural meaning should be neutralized

        Returns:
            the exported page as a string, with one section per detection class
        """
        parts: list[str] = []
        for class_name, predictions in page.predictions.items():
            if len(predictions) == 0:
                continue
            values = "\n".join(
                self.bullet
                + (
                    self.finalize_line(self._words_text([prediction], escape))
                    if escape
                    else self._words_text([prediction], escape)
                )
                for prediction in predictions_in_reading_order(page, predictions, direction)
            )
            parts.append(f"{self.class_header(class_name, escape)}\n\n{values}")
        return "\n\n".join(parts)

    def export_document(self, document: Any, page_break: str | None = None, **kwargs: Any) -> str:
        """Export a document page by page.

        Args:
            document: the document to export
            page_break: the string inserted between two pages (a format-specific default when None)
            **kwargs: additional keyword arguments passed to the page export

        Returns:
            the exported document as a string
        """
        from doctr.io.elements import KIEPage

        page_break = self.page_break if page_break is None else page_break
        return page_break.join(
            self.export_kie_page(page, **kwargs) if isinstance(page, KIEPage) else self.export_page(page, **kwargs)
            for page in document.pages
        )


class TextExporter(_PageTextExporter):
    """Export OCR results to plain text, with the content sorted in reading order.

    >>> from doctr.io import TextExporter
    >>> text = TextExporter().export_page(page)
    """

    headings: ClassVar[dict[str, str]] = {}
    bullet: ClassVar[str] = ""
    block_break: ClassVar[str] = "\n\n"
    page_break: ClassVar[str] = "\n\n\n\n"

    def render_table(self, table: "Table", escape: bool = True) -> str:
        """Render a table as tab-separated values, one line per row"""
        return table.render()

    def class_header(self, class_name: str, escape: bool = True) -> str:
        return f"{class_name}:"


class MarkdownExporter(_PageTextExporter):
    """Export OCR results to Markdown, with the content sorted in reading order.

    >>> from doctr.io import MarkdownExporter
    >>> markdown = MarkdownExporter().export_page(page)
    """

    headings: ClassVar[dict[str, str]] = {"title": "# ", "section_header": "## "}
    bullet: ClassVar[str] = "- "
    page_break: ClassVar[str] = "\n\n---\n\n"
    supports_figures: ClassVar[bool] = True
    figure_placeholder: ClassVar[str] = "<!-- image -->"

    def escape_text(self, text: str) -> str:
        escaped = "".join(f"\\{char}" if char in _MD_SPECIAL_CHARS else char for char in text)
        return _MD_ENTITY.sub(lambda m: f"\\{m.group(0)}" if m.group(1) in html5 else m.group(0), escaped)

    def finalize_line(self, line: str) -> str:
        stripped = line.lstrip()
        if stripped and stripped[0] in _MD_LINE_MARKERS:
            return f"\\{line}" if line[0] != "\\" else line
        # Escape the list delimiter: a backslash before a digit is not a Markdown escape
        return _MD_ORDERED_MARKER.sub(r"\1\\\2", line)

    def render_table(self, table: "Table", escape: bool = True) -> str:
        """Render a table as a GitHub-flavored Markdown table (first row used as header)"""
        grid = table.to_grid()
        if len(grid) == 0 or len(grid[0]) == 0:
            return ""

        def _cell(value: str) -> str:
            value = self.escape_text(value) if escape else value.replace("|", "\\|")
            return value.replace("\n", " ").strip()

        rows = ["| " + " | ".join(_cell(value) for value in row) + " |" for row in grid]
        separator = "| " + " | ".join("---" for _ in grid[0]) + " |"
        return "\n".join([rows[0], separator, *rows[1:]])

    def render_formula(self, formula: "Formula", escape: bool = True) -> str:
        """Render a formula as display math: `$$`, the LaTeX source and `$$` on their own lines"""
        return f"$$\n{formula.value}\n$$" if formula.value else ""

    def render_figure(self, source: str | None, caption: str | None = None, escape: bool = True) -> str:
        """Render a figure as an image, with its caption as alt text and as a visible italic line below"""
        if source is None:
            return self.figure_placeholder
        caption = caption or ""
        # The link label delimiters are escaped in any case
        if escape:
            alt = self.escape_text(caption)
        else:
            alt = caption.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
        image = f"![{alt}]({source})"
        if not caption:
            return image
        return f"{image}\n\n*{self.escape_text(caption) if escape else caption}*"

    def class_header(self, class_name: str, escape: bool = True) -> str:
        return f"**{self.escape_text(class_name) if escape else class_name}**"

    def render_styled(self, text: str, style: dict[str, Any]) -> str:
        """Bold, italic and strikethrough (GFM) as Markdown emphasis, underline and highlight as inline HTML
        (Markdown has no syntax for them). The text color is not rendered."""
        emphasis = "**" * bool(style.get("bold")) + "*" * bool(style.get("italic"))
        text = f"{emphasis}{text}{emphasis[::-1]}"
        if style.get("strikethrough"):
            text = f"~~{text}~~"
        return _html_decorations(text, style, color=False)


class AsciiDocExporter(_PageTextExporter):
    """Export OCR results to AsciiDoc, with the content sorted in reading order.

    >>> from doctr.io import AsciiDocExporter
    >>> asciidoc = AsciiDocExporter().export_page(page)
    """

    headings: ClassVar[dict[str, str]] = {"title": "== ", "section_header": "=== "}
    bullet: ClassVar[str] = "* "
    page_break: ClassVar[str] = "\n\n<<<\n\n"
    supports_figures: ClassVar[bool] = True
    figure_placeholder: ClassVar[str] = "// image"

    def escape_text(self, text: str) -> str:
        parts = _ADOC_EMAIL.split(text)
        emails = _ADOC_EMAIL.findall(text) + [""]
        return "".join(self._escape_part(part) + email for part, email in zip(parts, emails))

    @staticmethod
    def _escape_part(text: str) -> str:
        escaped = "".join(f"&#{ord(char)};" if char in _ADOC_SPECIAL_CHARS else char for char in text)
        return _ADOC_REPLACEMENT.sub(lambda m: f"&#{ord(m.group(0))};", escaped)

    def finalize_line(self, line: str) -> str:
        stripped = line.lstrip()
        if (stripped and stripped[0] in _ADOC_LINE_MARKERS) or _ADOC_LINE_PREFIX.match(line) or _ADOC_BREAK.match(line):
            return f"{{empty}}{line}"
        return line

    def render_table(self, table: "Table", escape: bool = True) -> str:
        """Render a table as an AsciiDoc table (first row used as header). A cell spanning several rows / columns is
        written with a span specifier (e.g. `2+|`, `.2+|`) when the positions it covers hold no other text; the cells
        of the header row span columns only (a header cell cannot span into the body)."""
        grid = table.to_grid()
        if len(grid) == 0 or len(grid[0]) == 0:
            return ""
        grid = [
            [
                (self.escape_text(value) if escape else value.replace("|", "\\|")).replace("\n", " ").strip()
                for value in row
            ]
            for row in grid
        ]
        spans = (
            (cell.row_start, cell.col_start, cell.row_start if cell.row_start == 0 else cell.row_end, cell.col_end)
            for cell in table.cells
        )
        merged, covered, dropped, _ = _table_merges(grid, spans)

        def _cell(value: str, position: tuple[int, int]) -> str:
            row_span, col_span = merged.get(position, (1, 1))
            spec = (str(col_span) if col_span > 1 else "") + (f".{row_span}" if row_span > 1 else "")
            return f"{spec}+|{value}" if spec else f"|{value}"

        rows = [
            " ".join(_cell(value, (r, c)) for c, value in enumerate(row) if (r, c) not in covered)
            for r, row in enumerate(grid)
            if r not in dropped
        ]
        # The columns are given: a first row with merged cells has fewer cells than the table has columns
        return "\n".join([f'[cols="{len(grid[0])}*",options="header"]', "|===", rows[0], "", *rows[1:], "|==="])

    def render_formula(self, formula: "Formula", escape: bool = True) -> str:
        """Render a formula as a `latexmath` passthrough block"""
        return f"[latexmath]\n++++\n{formula.value}\n++++" if formula.value else ""

    def render_figure(self, source: str | None, caption: str | None = None, escape: bool = True) -> str:
        """Render a figure as a block image macro, titled with its caption"""
        if source is None:
            return self.figure_placeholder
        if not caption:
            return f"image::{source}[]"
        title = self.escape_text(caption) if escape else caption
        if title.startswith("."):  # would open a literal block
            title = "{empty}" + title
        # Quoted, so that commas do not split the alt text into several attributes
        alt = caption.replace('"', '\\"')
        if escape:  # attribute references are also substituted in attribute values
            alt = alt.replace("{", "\\{").replace("}", "\\}")
        # The detected caption carries its own label (e.g. "Figure 3:"): disable the automatic "Figure N." prefix
        return f'[caption=""]\n.{title}\nimage::{source}["{alt}"]'

    def class_header(self, class_name: str, escape: bool = True) -> str:
        return f"*{self.escape_text(class_name) if escape else class_name}*"

    def render_styled(self, text: str, style: dict[str, Any]) -> str:
        """Bold and italic as unconstrained AsciiDoc quotes, the other attributes as roles of an inline span
        (`underline`, `line-through`, the text color and `<color>-background`, as in the Asciidoctor stylesheet)"""
        if style.get("italic"):
            text = f"__{text}__"
        if style.get("bold"):
            text = f"**{text}**"
        roles = []
        if style.get("underline") in ("single", "double"):
            roles.append("underline")
            if style["underline"] == "double":
                roles.append("double-underline")
        if style.get("strikethrough"):
            roles.append("line-through")
        if style.get("color") and style["color"] not in _PLAIN_COLORS:
            roles.append(style["color"])
        if style.get("highlight") and style["highlight"] != "none":
            roles.append(f"{style['highlight']}-background")
        return f"[{''.join('.' + role for role in roles)}]#{text}#" if roles else text


def _table_merges(
    grid: list[list[str]],
    spans: Iterable[tuple[int, int, int, int]],
    dense: bool = True,
) -> tuple[dict[tuple[int, int], tuple[int, int]], set[tuple[int, int]], set[int], set[tuple[int, int]]]:
    """The merged cells a table export writes, from the cells of a table.

    A merge is written when the positions it covers hold no other text and no other merged cell (with `dense=False`,
    no top-left of another cell either): the one whose top-left comes first (row-major) wins, and with the same
    top-left, the one ending first. Rows entirely covered by merges from above are dropped, and with `dense=False`, so
    are the rows that no cell starts in or crosses.

    Args:
        grid: `num_rows` lists of `num_cols` cell values
        spans: the cells, as `(row_start, col_start, row_end, col_end)`
        dense: write every position that no merge covers (the layout of the export); else only the positions where a
            cell starts, so that a missing cell is missing from the table

    Returns:
        the (row span, column span) of each merged cell by its top-left position (row spans shrunk by the dropped
        rows), the positions the merges cover, the dropped rows and the positions where a cell starts
    """
    num_rows, num_cols = len(grid), len(grid[0])
    ordered = sorted(spans)
    starts = {(r0, c0) for r0, c0, _, _ in ordered}

    # Top-left position -> (row span, column span) of the merged cells, and the positions they cover
    merged: dict[tuple[int, int], tuple[int, int]] = {}
    covered: set[tuple[int, int]] = set()
    for r0, c0, row_end, col_end in ordered:
        r1, c1 = min(row_end, num_rows - 1), min(col_end, num_cols - 1)
        if r0 < 0 or c0 < 0 or r1 < r0 or c1 < c0 or (r1 == r0 and c1 == c0):
            continue
        area = {(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}
        others = area - {(r0, c0)}
        # Keep the dense layout when the merge would hide text or cross another merged cell, and with dense=False, when
        # another cell starts under it: that cell is kept and the merge is left out
        if (
            area & covered
            or any(pos in merged for pos in area)
            or any(grid[r][c].strip() or (not dense and (r, c) in starts) for r, c in others)
        ):
            continue
        merged[(r0, c0)] = (r1 - r0 + 1, c1 - c0 + 1)
        covered |= others

    # Drop the rows entirely covered by merges from above, shrinking the row spans crossing them
    dropped = {r for r in range(num_rows) if all((r, c) in covered for c in range(num_cols))}
    if not dense:
        # Also drop the rows that no cell starts in or crosses: a missing row is left out of the table
        dropped |= {
            r for r in range(num_rows) if not any((r, c) in starts or (r, c) in covered for c in range(num_cols))
        }
    if dropped:
        merged = {
            (r0, c0): (row_span - sum(r in dropped for r in range(r0, r0 + row_span)), col_span)
            for (r0, c0), (row_span, col_span) in merged.items()
        }
    return merged, covered, dropped, starts


def _spanned_table_html(
    grid: list[list[str]],
    spans: Iterable[tuple[int, int, int, int]],
    header: bool = True,
    dense: bool = True,
) -> str:
    """Render a grid of cell values as an HTML table, with `rowspan` / `colspan` for the merged cells (cf.
    `_table_merges`): rows entirely covered by merges from above are dropped (no `<tr></tr>`).

    Args:
        grid: `num_rows` lists of `num_cols` cell values, written as they are (escape them first if needed)
        spans: the cells, as `(row_start, col_start, row_end, col_end)`
        header: write the first row with `<th>` (else every cell is a `<td>`)
        dense: write every position that no merge covers (the layout of the export); else only the positions where a
            cell starts, so that a missing cell is missing from the table

    Returns:
        the `<table>` element, or an empty string for an empty grid
    """
    if len(grid) == 0 or len(grid[0]) == 0:
        return ""
    merged, covered, dropped, starts = _table_merges(grid, spans, dense)

    def _cell(value: str, tag: str, position: tuple[int, int]) -> str:
        row_span, col_span = merged.get(position, (1, 1))
        attrs = (f' rowspan="{row_span}"' if row_span > 1 else "") + (f' colspan="{col_span}"' if col_span > 1 else "")
        return f"<{tag}{attrs}>{value.strip()}</{tag}>"

    rows = [
        "<tr>"
        + "".join(
            _cell(value, "th" if header and r == 0 else "td", (r, c))
            for c, value in enumerate(row)
            if (r, c) not in covered and (dense or (r, c) in starts)
        )
        + "</tr>"
        for r, row in enumerate(grid)
        if r not in dropped
    ]
    return "<table>\n" + "\n".join(rows) + "\n</table>"


def _logic_to_html(logic: np.ndarray) -> str:
    """Build the HTML structure of a table from the logical coordinates of its cells, for structure-only scoring
    (TEDS-S): every cell is an empty `<td>`, a merged cell gets `rowspan` / `colspan` as in the HTML export, and the
    table is wrapped in `<html><body>`, the input format of TEDS. Only the given cells are written: a position that no
    cell covers is left out, so that a missing cell lowers the score, and so is a row that no cell starts in or
    crosses, so that a missing row scores the same wherever it is. When given cells overlap, a cell that starts under
    a merged cell blocks the merge, as text does in the export: a spurious merged cell is left out of the structure
    (it lowers the cell precision only), while a stray cell under a correct merged cell splits it.

    Args:
        logic: the logical coordinates of the cells, `[start_col, end_col, start_row, end_row]` each, shape (N, 4)

    Returns:
        the HTML page, or an empty string for a table without cells (which TEDS scores 0)
    """
    cells = np.asarray(logic, dtype=np.int64).reshape(-1, 4)
    if cells.shape[0] == 0:
        return ""
    num_rows, num_cols = int(np.max(cells[:, 2:])) + 1, int(np.max(cells[:, :2])) + 1
    if num_rows <= 0 or num_cols <= 0:
        return ""
    grid = [[""] * num_cols for _ in range(num_rows)]
    spans = ((start_row, start_col, end_row, end_col) for start_col, end_col, start_row, end_row in cells.tolist())
    return f"<html><body>{_spanned_table_html(grid, spans, header=False, dense=False)}</body></html>"


class HTMLExporter(_PageTextExporter):
    """Export OCR results to semantic HTML, with the content sorted in reading order.

    Headings map to `<h1>`/`<h2>`, list items to `<ul><li>`, recognized tables to `<table>`, recognized formulas to
    `<div class="formula">` holding `$$...$$` display math (rendered by MathJax or KaTeX auto-render) and
    paragraphs to `<p>` (with `<br>` between the visual lines of a paragraph). The output is a
    fragment, not a full document: it carries no doctype, `<html>` or charset declaration.

    .. warning::
        The recognized text is HTML-escaped by default. Passing ``escape=False`` interpolates the OCR
        output into the markup verbatim, so a document containing markup yields active HTML.
        Only disable escaping for output that is never rendered in a browser.

    >>> from doctr.io import HTMLExporter
    >>> html = HTMLExporter().export_page(page)
    """

    headings: ClassVar[dict[str, str]] = {"title": "h1", "section_header": "h2"}
    block_break: ClassVar[str] = "\n"
    page_break: ClassVar[str] = "\n<hr>\n"
    supports_figures: ClassVar[bool] = True
    figure_placeholder: ClassVar[str] = "<!-- image -->"

    def escape_text(self, text: str) -> str:
        return _html_escape(text, quote=False)

    def render_styled(self, text: str, style: dict[str, Any]) -> str:
        """`<strong>`, `<em>`, `<s>`, `<u>` (double: `text-decoration-style: double`), `<mark>` for the highlight and
        a `<span>` for the text color"""
        if style.get("italic"):
            text = f"<em>{text}</em>"
        if style.get("bold"):
            text = f"<strong>{text}</strong>"
        if style.get("strikethrough"):
            text = f"<s>{text}</s>"
        return _html_decorations(text, style, color=True)

    def render_heading(self, norm_label: str, lines: list[str], escape: bool = True) -> str:
        tag = self.headings[norm_label]
        return f"<{tag}>{' '.join(lines)}</{tag}>"

    def render_list_item(self, lines: list[str], escape: bool = True) -> str:
        return f"<li>{' '.join(lines)}</li>"

    def render_list(self, items: list[str]) -> str:
        return "<ul>\n" + "\n".join(items) + "\n</ul>"

    def render_paragraph(self, lines: list[str], escape: bool = True) -> str:
        return "<p>" + "<br>\n".join(lines) + "</p>"

    def render_figure(self, source: str | None, caption: str | None = None, escape: bool = True) -> str:
        """Render a figure as a `<figure>` element, with its caption as `<figcaption>`"""
        if source is None:
            return self.figure_placeholder
        alt = _html_escape(caption or "", quote=True)
        figcaption = f"\n<figcaption>{self.escape_text(caption) if escape else caption}</figcaption>" if caption else ""
        return f'<figure><img src="{_html_escape(source, quote=True)}" alt="{alt}">{figcaption}</figure>'

    def render_formula(self, formula: "Formula", escape: bool = True) -> str:
        """Render a formula as `$$...$$` display math in a `<div class="formula">`"""
        if not formula.value:
            return ""
        return f'<div class="formula">$${self.escape_text(formula.value) if escape else formula.value}$$</div>'

    def render_table(self, table: "Table", escape: bool = True) -> str:
        """Render a table as an HTML table (first row used as header). A cell spanning several rows / columns is
        written with `rowspan` / `colspan` when the positions it covers hold no other text."""
        grid = [[self.escape_text(value) if escape else value for value in row] for row in table.to_grid()]
        return _spanned_table_html(
            grid, ((cell.row_start, cell.col_start, cell.row_end, cell.col_end) for cell in table.cells)
        )

    def export_kie_page(self, page: "KIEPage", direction: str = "auto", escape: bool = True) -> str:
        parts: list[str] = []
        for class_name, predictions in page.predictions.items():
            if len(predictions) == 0:
                continue
            values = "\n".join(
                f"<li>{self._words_text([prediction], escape)}</li>"
                for prediction in predictions_in_reading_order(page, predictions, direction)
            )
            header = self.escape_text(class_name) if escape else class_name
            parts.append(f"<h3>{header}</h3>\n<ul>\n{values}\n</ul>")
        return "\n".join(parts)


def _resolve_hocr_language(language: dict[str, Any]) -> str:
    """Resolve the language code to use in the hOCR export, falling back to 'en'.

    Args:
        language: the page language dictionary `{"value": str | None, "confidence": float | None}`

    Returns:
        the detected language code when available, 'en' otherwise
    """
    lang_value = language.get("value") if isinstance(language, dict) else None
    return lang_value if isinstance(lang_value, str) and len(lang_value) > 0 else "en"


def _hocr_bbox(geometry: BoundingBox | np.ndarray, width: int, height: int) -> str:
    """Format a relative straight bounding box as an absolute hOCR `bbox` property string.

    Args:
        geometry: the relative bounding box ((xmin, ymin), (xmax, ymax))
        width: the page width in pixels
        height: the page height in pixels

    Returns:
        the hOCR `bbox` property string
    """
    (xmin, ymin), (xmax, ymax) = geometry
    return (
        f"bbox {int(round(xmin * width))} {int(round(ymin * height))} "
        f"{int(round(xmax * width))} {int(round(ymax * height))}"
    )


def _hocr_text_size(geometry: BoundingBox | np.ndarray, height: int, dpi: int = 72) -> tuple[int, int]:
    """Estimate the hOCR `x_size` and `x_fsize` properties from the height of a relative bounding box.

    Args:
        geometry: the relative bounding box ((xmin, ymin), (xmax, ymax))
        height: the page height in pixels
        dpi: the page resolution in dots per inch, used to convert the text height to font points

    Returns:
        a tuple of the text height in pixels (`x_size`), and the estimated font size in points (`x_fsize`)
    """
    (_, ymin), (_, ymax) = geometry
    x_size = int(round((ymax - ymin) * height))
    return x_size, int(round(x_size * 72 / dpi))


# Characters that XML 1.0 does not allow in a document, not even as a character reference
_XML_INVALID_CHARS = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _xml_text(text: str) -> str:
    """Remove the characters that make an XML document invalid, such as control characters"""
    return _XML_INVALID_CHARS.sub("", text)


def _hocr_font(word: Any, mark_up: bool = True) -> str:
    """The hOCR `x_font` property of a word (its closest font family), empty when the font style is not detected"""
    family = (getattr(word, "font_style", None) or {}).get("family", {}).get("value") if mark_up else None
    if not family:
        return ""
    family = family.replace("\\", "\\\\").replace('"', '\\"')
    return f'; x_font "{family}"'


def _set_hocr_word_text(word_div: ETElement, word: Any, mark_up: bool = True) -> None:
    """Write the text of an `ocrx_word`, inside `<strong>` / `<em>` when the word is bold / italic (cf. hOCR spec)"""
    font_style = (getattr(word, "font_style", None) or {}) if mark_up else {}
    parent = word_div
    for attribute, tag in (("bold", "strong"), ("italic", "em")):
        if (font_style.get(attribute) or {}).get("value"):
            parent = SubElement(parent, tag)
    parent.text = _xml_text(word.value)


class XMLExporter:
    """hOCR (XML) exporter for pages, KIE pages and documents.
    See the hOCR 1.2 specification for the XML convention: https://github.com/kba/hocr-spec/blob/master/1.2/spec.md

    >>> from doctr.io import XMLExporter
    >>> xml_bytes, xml_tree = XMLExporter().export_page(page)

    Args:
        font_style: whether the font style detected for the words (`detect_font_style=True`) is exported: the font
            family (`x_font`), and `<strong>` / `<em>` for bold / italic words
    """

    def __init__(self, font_style: bool = True) -> None:
        self.font_style = font_style

    ocr_capabilities: ClassVar[str] = "ocr_page ocr_carea ocr_par ocr_line ocrx_word ocr_photo ocr_math"

    def _new_document(self, file_title: str, language: str) -> tuple[ETElement, ETElement]:
        """Create the hOCR root element with its <head>, returning the root and its <body> element."""
        root = ETElement("html", attrib={"xmlns": "http://www.w3.org/1999/xhtml", "xml:lang": str(language)})
        head = SubElement(root, "head")
        SubElement(head, "title").text = file_title
        SubElement(head, "meta", attrib={"http-equiv": "Content-Type", "content": "text/html; charset=utf-8"})
        SubElement(
            head,
            "meta",
            attrib={"name": "ocr-system", "content": f"python-doctr {doctr.__version__}"},
        )
        SubElement(head, "meta", attrib={"name": "ocr-capabilities", "content": self.ocr_capabilities})
        return root, SubElement(root, "body")

    def _add_table(
        self, page_div: ETElement, table: "Table", width: int, height: int, table_count: int, dpi: int = 72
    ) -> int:
        """Serialize a recognized table as an hOCR text area, with one `ocr_line` per row.

        Args:
            page_div: the `ocr_page` element the table is appended to
            table: the table to serialize
            width: the page width in pixels
            height: the page height in pixels
            table_count: the 1-based index of the table on the page
            dpi: the page resolution in dots per inch, used to estimate font sizes

        Returns:
            the index of the next table
        """
        if len(table.geometry) != 2 or any(len(cell.geometry) != 2 for cell in table.cells):
            raise TypeError("XML export is only available for straight bounding boxes for now.")
        table_bbox = _hocr_bbox(table.geometry, width, height)
        table_div = SubElement(
            page_div, "div", attrib={"class": "ocr_carea", "id": f"table_{table_count}", "title": table_bbox}
        )
        paragraph = SubElement(
            table_div, "p", attrib={"class": "ocr_par", "id": f"table_par_{table_count}", "title": table_bbox}
        )
        rows: dict[int, list[Any]] = {}
        for cell in table.cells:
            rows.setdefault(cell.row_start, []).append(cell)
        for row_idx in sorted(rows):
            cells = sorted(rows[row_idx], key=lambda cell: cell.col_start)
            xs = [coord for cell in cells for coord in (cell.geometry[0][0], cell.geometry[1][0])]
            ys = [coord for cell in cells for coord in (cell.geometry[0][1], cell.geometry[1][1])]
            row_geometry = ((min(xs), min(ys)), (max(xs), max(ys)))
            row_bbox = _hocr_bbox(row_geometry, width, height)
            row_x_size, row_x_fsize = _hocr_text_size(row_geometry, height, dpi)
            line_span = SubElement(
                paragraph,
                "span",
                attrib={
                    "class": "ocr_line",
                    "id": f"table_{table_count}_row_{row_idx + 1}",
                    "title": (
                        f"{row_bbox}; baseline 0 0; x_size {row_x_size}; x_fsize {row_x_fsize}; "
                        "x_descenders 0; x_ascenders 0"
                    ),
                },
            )
            for col_idx, cell in enumerate(cells):
                cell_span = SubElement(
                    line_span,
                    "span",
                    attrib={
                        "class": "ocrx_word",
                        "id": f"table_{table_count}_cell_{row_idx + 1}_{col_idx + 1}",
                        "title": (
                            f"{_hocr_bbox(cell.geometry, width, height)}; x_wconf {int(round(cell.confidence * 100))}"
                        ),
                    },
                )
                cell_span.text = _xml_text(cell.value)
        return table_count + 1

    def _add_formula(self, page_div: ETElement, formula: "Formula", width: int, height: int, formula_count: int) -> int:
        """Add a formula as an hOCR text area holding an `ocr_math` element, with its LaTeX source as text

        Args:
            page_div: the `ocr_page` element
            formula: the formula
            width: page width in pixels
            height: page height in pixels
            formula_count: 1-based index of the formula on the page

        Returns:
            the index of the next formula
        """
        xmin, ymin, xmax, ymax = _xyxy(formula.geometry)
        bbox = _hocr_bbox(((xmin, ymin), (xmax, ymax)), width, height)
        area = SubElement(
            page_div, "div", attrib={"class": "ocr_carea", "id": f"formula_area_{formula_count}", "title": bbox}
        )
        paragraph = SubElement(
            area, "p", attrib={"class": "ocr_par", "id": f"formula_par_{formula_count}", "title": bbox}
        )
        math = SubElement(
            paragraph,
            "span",
            attrib={
                "class": "ocr_math",
                "id": f"formula_{formula_count}",
                "title": f"{bbox}; x_wconf {int(round(formula.confidence * 100))}",
            },
        )
        math.text = _xml_text(formula.value)
        return formula_count + 1

    def _add_figure(
        self, page_div: ETElement, region: "LayoutElement", width: int, height: int, figure_count: int
    ) -> int:
        """Add a figure as an hOCR `ocr_photo` area, with its enclosing box

        Args:
            page_div: the `ocr_page` element
            region: the figure region
            width: page width in pixels
            height: page height in pixels
            figure_count: 1-based index of the figure on the page

        Returns:
            the index of the next figure
        """
        xmin, ymin, xmax, ymax = _xyxy(region.geometry)
        SubElement(
            page_div,
            "div",
            attrib={
                "class": "ocr_photo",
                "id": f"figure_{figure_count}",
                "title": _hocr_bbox(((xmin, ymin), (xmax, ymax)), width, height),
            },
        )
        return figure_count + 1

    def export_page(
        self,
        page: "Page",
        file_title: str = "docTR - XML export (hOCR)",
        direction: str = "auto",
        reading_order: bool = True,
        dpi: int = 72,
    ) -> tuple[bytes, ET.ElementTree]:
        """Export a page as hOCR XML, with its content sorted in reading order.

        Figures are exported as `ocr_photo` areas, formulas as `ocr_math` elements holding their LaTeX source.

        Args:
            page: the page to export
            file_title: the title of the XML file
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            reading_order: whether the content should be linearized in reading order. Pass False to serialize
                `page.blocks`, `page.tables` then `page.formulas` in their raw order.
            dpi: the page resolution in dots per inch, used to estimate font sizes (`x_size`, `x_fsize`)

        Returns:
            a tuple of the XML byte string, and its ElementTree
        """
        from doctr.io.elements import Formula, LayoutElement, Table

        block_count: int = 1
        line_count: int = 1
        word_count: int = 1
        table_count: int = 1
        figure_count: int = 1
        formula_count: int = 1
        height, width = page.dimensions
        page_hocr, body = self._new_document(file_title, _resolve_hocr_language(page.language))
        page_div = SubElement(
            body,
            "div",
            attrib={
                "class": "ocr_page",
                "id": f"page_{page.page_idx + 1}",
                "title": f"image; bbox 0 0 {width} {height}; ppageno 0",
            },
        )
        auto = direction == "auto"
        if reading_order:
            items, _, direction = page_reading_order(page, direction, include_figures=True)
        else:
            items = [*page.blocks, *page.tables, *page.formulas, *picture_regions(page)]
        # iterate over the blocks / lines / words and create the XML elements line by line with the attributes
        for item in items:
            if isinstance(item, Table):
                table_count = self._add_table(page_div, item, width, height, table_count, dpi=dpi)
                continue
            if isinstance(item, LayoutElement):
                figure_count = self._add_figure(page_div, item, width, height, figure_count)
                continue
            if isinstance(item, Formula):
                formula_count = self._add_formula(page_div, item, width, height, formula_count)
                continue
            block = item
            if len(block.geometry) != 2:
                raise TypeError("XML export is only available for straight bounding boxes for now.")
            block_bbox = _hocr_bbox(block.geometry, width, height)
            block_div = SubElement(
                page_div,
                "div",
                attrib={"class": "ocr_carea", "id": f"block_{block_count}", "title": block_bbox},
            )
            paragraph = SubElement(
                block_div,
                "p",
                attrib={"class": "ocr_par", "id": f"par_{block_count}", "title": block_bbox},
            )
            block_count += 1
            for line in block.lines:
                # NOTE: baseline, x_descenders, x_ascenders are currently initialized to 0,
                # while x_size and x_fsize are estimated from the line box height
                x_size, x_fsize = _hocr_text_size(line.geometry, height, dpi)
                line_span = SubElement(
                    paragraph,
                    "span",
                    attrib={
                        "class": "ocr_line",
                        "id": f"line_{line_count}",
                        "title": (
                            f"{_hocr_bbox(line.geometry, width, height)}; "
                            f"baseline 0 0; x_size {x_size}; x_fsize {x_fsize}; x_descenders 0; x_ascenders 0"
                        ),
                    },
                )
                line_count += 1
                for word in ordered_line_words(line, direction, auto):
                    word_div = SubElement(
                        line_span,
                        "span",
                        attrib={
                            "class": "ocrx_word",
                            "id": f"word_{word_count}",
                            "title": (
                                f"{_hocr_bbox(word.geometry, width, height)}; "
                                f"x_wconf {int(round(word.confidence * 100))}{_hocr_font(word, self.font_style)}"
                            ),
                        },
                    )
                    _set_hocr_word_text(word_div, word, self.font_style)
                    word_count += 1
        return ET.tostring(page_hocr, encoding="utf-8", method="xml"), ET.ElementTree(page_hocr)

    def export_kie_page(
        self,
        page: "KIEPage",
        file_title: str = "docTR - XML export (hOCR)",
        direction: str = "auto",
        reading_order: bool = True,
        dpi: int = 72,
    ) -> tuple[bytes, ET.ElementTree]:
        """Export a KIE page as hOCR XML, with the predictions of each class sorted in reading order.

        Args:
            page: the KIE page to export
            file_title: the title of the XML file
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            reading_order: whether the predictions of each class should be sorted in reading order
            dpi: the page resolution in dots per inch, used to estimate font sizes (`x_size`, `x_fsize`)

        Returns:
            a tuple of the XML byte string, and its ElementTree
        """
        prediction_count: int = 1
        height, width = page.dimensions
        page_hocr, body = self._new_document(file_title, _resolve_hocr_language(page.language))
        page_div = SubElement(
            body,
            "div",
            attrib={
                "class": "ocr_page",
                "id": f"page_{page.page_idx + 1}",
                "title": f"image; bbox 0 0 {width} {height}; ppageno 0",
            },
        )
        # iterate over the predictions and create the XML elements line by line with the attributes
        for class_name, predictions in page.predictions.items():
            ordered = predictions_in_reading_order(page, predictions, direction) if reading_order else predictions
            for prediction in ordered:
                if len(prediction.geometry) != 2:
                    raise TypeError("XML export is only available for straight bounding boxes for now.")
                prediction_bbox = _hocr_bbox(prediction.geometry, width, height)
                x_size, x_fsize = _hocr_text_size(prediction.geometry, height, dpi)
                prediction_div = SubElement(
                    page_div,
                    "div",
                    attrib={
                        "class": "ocr_carea",
                        "id": f"{class_name}_prediction_{prediction_count}",
                        "title": prediction_bbox,
                    },
                )
                # NOTE: ocr_par, ocr_line and ocrx_word are the same because the KIE predictions contain only words
                # This is a workaround to make it PDF/A compatible
                par_div = SubElement(
                    prediction_div,
                    "p",
                    attrib={
                        "class": "ocr_par",
                        "id": f"{class_name}_par_{prediction_count}",
                        "title": prediction_bbox,
                    },
                )
                line_span = SubElement(
                    par_div,
                    "span",
                    attrib={
                        "class": "ocr_line",
                        "id": f"{class_name}_line_{prediction_count}",
                        "title": (
                            f"{prediction_bbox}; baseline 0 0; x_size {x_size}; x_fsize {x_fsize}; "
                            "x_descenders 0; x_ascenders 0"
                        ),
                    },
                )
                word_div = SubElement(
                    line_span,
                    "span",
                    attrib={
                        "class": "ocrx_word",
                        "id": f"{class_name}_word_{prediction_count}",
                        "title": (
                            f"{prediction_bbox}; x_wconf {int(round(prediction.confidence * 100))}"
                            f"{_hocr_font(prediction, self.font_style)}"
                        ),
                    },
                )
                _set_hocr_word_text(word_div, prediction, self.font_style)
                prediction_count += 1
        return ET.tostring(page_hocr, encoding="utf-8", method="xml"), ET.ElementTree(page_hocr)

    def export_document(self, document: Any, **kwargs: Any) -> list[tuple[bytes, ET.ElementTree]]:
        """Export a document as a list of hOCR pages.

        Args:
            document: the document to export
            **kwargs: additional keyword arguments passed to the page export

        Returns:
            list of tuple of (bytes, ElementTree), one per page
        """
        from doctr.io.elements import KIEPage

        return [
            self.export_kie_page(page, **kwargs) if isinstance(page, KIEPage) else self.export_page(page, **kwargs)
            for page in document.pages
        ]


class PageExportsMixin:
    """Export functionality of a :class:`~doctr.io.elements.Page`"""

    if TYPE_CHECKING:  # structural attributes provided by the element class
        page: np.ndarray
        blocks: list["Block"]
        page_idx: int
        _reading_order_cache: tuple[Any, ...]
        dimensions: tuple[int, int]
        orientation: dict[str, Any]
        language: dict[str, Any]
        layout: list[Any]
        tables: list["Table"]
        formulas: list["Formula"]

    def render(self, block_break: str = "\n\n", direction: str = "auto", include_furniture: bool = True) -> str:
        """Renders the full text of the page, with its content sorted in reading order.

        Args:
            block_break: the string inserted between two blocks
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            include_furniture: whether page headers, page footers and footnotes should be included

        Returns:
            the text of the page
        """
        return TextExporter().export_page(
            cast("Page", self), direction=direction, include_furniture=include_furniture, block_break=block_break
        )

    def export(self, reading_order: bool = True) -> dict[str, Any]:
        """Export the page into a nested dict, with its content sorted in reading order.

        Args:
            reading_order: whether the blocks should be linearized in reading order, exactly like the
                Markdown / HTML / AsciiDoc / hOCR exports. Pass False to serialize `page.blocks` as stored.

        Returns:
            a JSON-serializable dict
        """
        from doctr.io.elements import Block, Element

        export_dict = Element.export(cast("Element", self))
        if reading_order:
            # Tables, formulas and layout regions have their own export keys
            blocks = [item for item in page_reading_order(cast("Page", self))[0] if isinstance(item, Block)]
            if blocks:  # an empty linearization (no line on the page) leaves the stored blocks untouched
                export_dict["blocks"] = [block.export() for block in blocks]
        return export_dict

    def export_as_xml(
        self,
        file_title: str = "docTR - XML export (hOCR)",
        direction: str = "auto",
        reading_order: bool = True,
        dpi: int = 72,
        font_style: bool = True,
    ) -> tuple[bytes, ET.ElementTree]:
        """Export the page as XML (hOCR-format), with its content sorted in reading order
        convention: https://github.com/kba/hocr-spec/blob/master/1.2/spec.md

        Args:
            file_title: the title of the XML file
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            reading_order: whether the content should be linearized in reading order
            dpi: the page resolution in dots per inch, used to estimate font sizes (`x_size`, `x_fsize`)
            font_style: whether the font style detected for the words (`detect_font_style=True`) is exported

        Returns:
            a tuple of the XML byte string, and its ElementTree
        """
        return XMLExporter(font_style=font_style).export_page(
            cast("Page", self), file_title=file_title, direction=direction, reading_order=reading_order, dpi=dpi
        )

    def items_in_reading_order(
        self, direction: str = "auto", include_figures: bool = False
    ) -> list["Block | Table | Formula | LayoutElement"]:
        """Return the content of the page (blocks, tables, formulas and optionally figures) sorted in reading order.

        Args:
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            include_figures: whether to return the figure regions too

        Returns:
            list of blocks, tables, formulas and, if requested, figures in reading order
        """
        return page_reading_order(cast("Page", self), direction, include_figures=include_figures)[0]

    def export_as_markdown(
        self,
        direction: str = "auto",
        escape: bool = True,
        include_furniture: bool = True,
        images: "str | FigureEncoder | None" = "placeholder",
        font_style: bool = True,
    ) -> str:
        """Export the page as Markdown, with its content sorted in reading order.

        Args:
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            escape: whether the characters carrying a structural meaning in Markdown should be escaped
            include_furniture: whether page headers, page footers and footnotes should be included
            images: how to render the figures: 'none', 'placeholder', 'embedded', or a
                :class:`~doctr.io.FigureEncoder` (required for 'referenced')
            font_style: whether the font style detected for the words (`detect_font_style=True`) is marked up

        Returns:
            a Markdown string
        """
        return MarkdownExporter(font_style=font_style).export_page(
            cast("Page", self),
            direction=direction,
            escape=escape,
            include_furniture=include_furniture,
            images=images,
        )

    def export_as_asciidoc(
        self,
        direction: str = "auto",
        escape: bool = True,
        include_furniture: bool = True,
        images: "str | FigureEncoder | None" = "placeholder",
        font_style: bool = True,
    ) -> str:
        """Export the page as AsciiDoc, with its content sorted in reading order.

        Args:
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            escape: whether the characters and line markers carrying a structural meaning in AsciiDoc should
                be escaped
            include_furniture: whether page headers, page footers and footnotes should be included
            images: how to render the figures: 'none', 'placeholder', 'embedded', or a
                :class:`~doctr.io.FigureEncoder` (required for 'referenced')
            font_style: whether the font style detected for the words (`detect_font_style=True`) is marked up

        Returns:
            an AsciiDoc string
        """
        return AsciiDocExporter(font_style=font_style).export_page(
            cast("Page", self),
            direction=direction,
            escape=escape,
            include_furniture=include_furniture,
            images=images,
        )

    def export_as_html(
        self,
        direction: str = "auto",
        include_furniture: bool = True,
        images: "str | FigureEncoder | None" = "placeholder",
        font_style: bool = True,
    ) -> str:
        """Export the page as semantic HTML, with its content sorted in reading order.

        Args:
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            include_furniture: whether page headers, page footers and footnotes should be included
            images: how to render the figures: 'none', 'placeholder', 'embedded', or a
                :class:`~doctr.io.FigureEncoder` (required for 'referenced')
            font_style: whether the font style detected for the words (`detect_font_style=True`) is marked up

        Returns:
            an HTML string
        """
        return HTMLExporter(font_style=font_style).export_page(
            cast("Page", self), direction=direction, include_furniture=include_furniture, images=images
        )

    def export_as(self, format: str, **kwargs: Any) -> Any:
        """Export the page in the requested format.

        Args:
            format: one of 'markdown'/'md', 'asciidoc'/'adoc', 'html', 'text'/'txt', 'json'/'dict',
                'xml'/'hocr'
            **kwargs: additional keyword arguments passed to the format-specific export method

        Returns:
            the exported page
        """
        exporters: dict[str, Any] = {
            "markdown": self.export_as_markdown,
            "md": self.export_as_markdown,
            "asciidoc": self.export_as_asciidoc,
            "adoc": self.export_as_asciidoc,
            "html": self.export_as_html,
            "text": self.render,
            "txt": self.render,
            "json": self.export,
            "dict": self.export,
            "xml": self.export_as_xml,
            "hocr": self.export_as_xml,
        }
        return _export_as(exporters, format, **kwargs)


class KIEPageExportsMixin:
    """Export functionality of a :class:`~doctr.io.elements.KIEPage`"""

    if TYPE_CHECKING:  # structural attributes provided by the element class
        page: np.ndarray
        predictions: dict[str, list[Any]]
        page_idx: int
        dimensions: tuple[int, int]
        orientation: dict[str, Any]
        language: dict[str, Any]

    def export(self, reading_order: bool = True) -> dict[str, Any]:
        """Export the KIE page into a nested dict, with the predictions of each class in reading order.

        Args:
            reading_order: whether the predictions of each class should be sorted in reading order

        Returns:
            a JSON-serializable dict
        """
        from doctr.io.elements import Element

        export_dict = Element.export(cast("Element", self))
        if reading_order:
            export_dict["predictions"] = {
                class_name: [
                    prediction.export()
                    for prediction in predictions_in_reading_order(cast("KIEPage", self), predictions)
                ]
                for class_name, predictions in self.predictions.items()
            }
        return export_dict

    def render(self, prediction_break: str = "\n\n", direction: str = "auto") -> str:
        """Renders the full text of the page, with the predictions of each class sorted in reading order.

        Args:
            prediction_break: the string inserted between two predictions
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'

        Returns:
            the text of the page, one section per detection class with its predictions in reading order
        """
        parts: list[str] = []
        for class_name, predictions in self.predictions.items():
            parts.extend(
                f"{class_name}: {prediction.render()}"
                for prediction in predictions_in_reading_order(cast("KIEPage", self), predictions, direction)
            )
        return prediction_break.join(parts)

    def export_as_xml(
        self,
        file_title: str = "docTR - XML export (hOCR)",
        direction: str = "auto",
        reading_order: bool = True,
        dpi: int = 72,
        font_style: bool = True,
    ) -> tuple[bytes, ET.ElementTree]:
        """Export the page as XML (hOCR-format), with the predictions of each class in reading order
        convention: https://github.com/kba/hocr-spec/blob/master/1.2/spec.md

        Args:
            file_title: the title of the XML file
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            reading_order: whether the predictions of each class should be sorted in reading order
            dpi: the page resolution in dots per inch, used to estimate font sizes (`x_size`, `x_fsize`)
            font_style: whether the font style detected for the words (`detect_font_style=True`) is exported

        Returns:
            a tuple of the XML byte string, and its ElementTree
        """
        return XMLExporter(font_style=font_style).export_kie_page(
            cast("KIEPage", self), file_title=file_title, direction=direction, reading_order=reading_order, dpi=dpi
        )

    def export_as_markdown(self, direction: str = "auto", escape: bool = True, font_style: bool = True) -> str:
        """Export the KIE page as Markdown, with the predictions of each class sorted in reading order.

        Args:
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            escape: whether the characters carrying a structural meaning in Markdown should be escaped
            font_style: whether the font style detected for the words (`detect_font_style=True`) is marked up

        Returns:
            a Markdown string with one section per detection class
        """
        return MarkdownExporter(font_style=font_style).export_kie_page(
            cast("KIEPage", self), direction=direction, escape=escape
        )

    def export_as_asciidoc(self, direction: str = "auto", escape: bool = True, font_style: bool = True) -> str:
        """Export the KIE page as AsciiDoc, with the predictions of each class sorted in reading order.

        Args:
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            escape: whether the characters and line markers carrying a structural meaning in AsciiDoc should
                be escaped
            font_style: whether the font style detected for the words (`detect_font_style=True`) is marked up

        Returns:
            an AsciiDoc string with one section per detection class
        """
        return AsciiDocExporter(font_style=font_style).export_kie_page(
            cast("KIEPage", self), direction=direction, escape=escape
        )

    def export_as_html(self, direction: str = "auto", font_style: bool = True) -> str:
        """Export the KIE page as semantic HTML, with the predictions of each class sorted in reading order

        Args:
            direction: reading direction, one of 'auto', 'ltr', 'rtl', 'ttb-rtl' or 'ttb-ltr'
            font_style: whether the font style detected for the words (`detect_font_style=True`) is marked up

        Returns:
            an HTML string with one section per detection class
        """
        return HTMLExporter(font_style=font_style).export_kie_page(cast("KIEPage", self), direction=direction)

    def export_as(self, format: str, **kwargs: Any) -> Any:
        """Export the KIE page in the requested format ('markdown'/'md', 'asciidoc'/'adoc', 'html',
        'text'/'txt', 'json'/'dict', 'xml'/'hocr')."""
        exporters: dict[str, Any] = {
            "markdown": self.export_as_markdown,
            "md": self.export_as_markdown,
            "asciidoc": self.export_as_asciidoc,
            "adoc": self.export_as_asciidoc,
            "html": self.export_as_html,
            "text": self.render,
            "txt": self.render,
            "json": self.export,
            "dict": self.export,
            "xml": self.export_as_xml,
            "hocr": self.export_as_xml,
        }
        return _export_as(exporters, format, **kwargs)


class DocumentExportsMixin:
    """Export functionality of a :class:`~doctr.io.elements.Document` (also used by `KIEDocument`)"""

    if TYPE_CHECKING:  # structural attributes provided by the element class
        pages: list[Any]
        _exported_keys: list[str]

    def render(self, page_break: str = "\n\n\n\n", **kwargs: Any) -> str:
        """Renders the full text of the document, with the content of each page sorted in reading order.

        Args:
            page_break: the string inserted between two pages
            **kwargs: additional keyword arguments passed to the `Page.render` / `KIEPage.render` method

        Returns:
            the text of the document
        """
        return page_break.join(page.render(**kwargs) for page in self.pages)

    def export(self, reading_order: bool = True) -> dict[str, Any]:
        """Export the document into a nested dict, with the content of each page sorted in reading order.

        Args:
            reading_order: whether the content of each page should be linearized in reading order

        Returns:
            a JSON-serializable dict
        """
        export_dict: dict[str, Any] = {key: to_json_safe(getattr(self, key)) for key in self._exported_keys}
        export_dict["pages"] = [page.export(reading_order=reading_order) for page in self.pages]
        return export_dict

    def export_as_xml(self, font_style: bool = True, **kwargs: Any) -> list[tuple[bytes, ET.ElementTree]]:
        """Export the document as XML (hOCR-format)

        Args:
            font_style: whether the font style detected for the words (`detect_font_style=True`) is exported
            **kwargs: additional keyword arguments passed to the XML page export

        Returns:
            list of tuple of (bytes, ElementTree)
        """
        return XMLExporter(font_style=font_style).export_document(self, **kwargs)

    def export_as_markdown(self, page_break: str = "\n\n---\n\n", **kwargs: Any) -> str:
        """Export the document as Markdown, with the content of each page sorted in reading order.

        Args:
            page_break: the string inserted between two pages (a thematic break by default)
            **kwargs: additional keyword arguments passed to the `Page.export_as_markdown` method (e.g. `images`,
                not supported by KIE pages)

        Returns:
            a Markdown string
        """
        return page_break.join(page.export_as_markdown(**kwargs) for page in self.pages)

    def export_as_asciidoc(self, page_break: str = "\n\n<<<\n\n", **kwargs: Any) -> str:
        """Export the document as AsciiDoc, with the content of each page sorted in reading order.

        Args:
            page_break: the string inserted between two pages (an AsciiDoc page break by default)
            **kwargs: additional keyword arguments passed to the `Page.export_as_asciidoc` method (e.g. `images`,
                not supported by KIE pages)

        Returns:
            an AsciiDoc string
        """
        return page_break.join(page.export_as_asciidoc(**kwargs) for page in self.pages)

    def export_as_html(self, page_break: str = "<hr>", **kwargs: Any) -> str:
        """Export the document as semantic HTML, with the content of each page sorted in reading order.

        Args:
            page_break: the HTML snippet inserted between two pages
            **kwargs: additional keyword arguments passed to the page export (e.g. `images`, not supported by
                KIE pages)

        Returns:
            an HTML string
        """
        return page_break.join(page.export_as_html(**kwargs) for page in self.pages)

    def export_as(self, format: str, **kwargs: Any) -> Any:
        """Export the document in the requested format ('markdown'/'md', 'asciidoc'/'adoc', 'html',
        'text'/'txt', 'json'/'dict', 'xml'/'hocr')."""
        exporters: dict[str, Any] = {
            "markdown": self.export_as_markdown,
            "md": self.export_as_markdown,
            "asciidoc": self.export_as_asciidoc,
            "adoc": self.export_as_asciidoc,
            "html": self.export_as_html,
            "text": self.render,
            "txt": self.render,
            "json": self.export,
            "dict": self.export,
            "xml": self.export_as_xml,
            "hocr": self.export_as_xml,
        }
        return _export_as(exporters, format, **kwargs)
