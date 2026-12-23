import json
import re
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pytest

from doctr.file_utils import CLASS_NAME
from doctr.io import elements
from doctr.io.exporters import (
    AsciiDocExporter,
    DocumentExportsMixin,
    HTMLExporter,
    KIEPageExportsMixin,
    MarkdownExporter,
    PageExportsMixin,
    TextExporter,
    XMLExporter,
    _covering_region_indices,
    _join_caption_lines,
    _logic_to_html,
    _PageTextExporter,
    ordered_line_words,
    page_reading_order,
    to_json_safe,
)
from doctr.io.figures import FigureEncoder

_ORIENTATION = {"value": 0, "confidence": None}


def _word_at(text, x0, y0, x1, y1):
    return elements.Word(text, 0.95, ((x0, y0), (x1, y1)), 0.9, _ORIENTATION)


def _line_at(text, x0, y0, x1, y1, rtl=False):
    """Build a line whose words are laid out geometrically (leftmost word = last logical word when rtl)"""
    words = text.split()
    step = (x1 - x0) / max(len(words), 1)
    geo_words = words[::-1] if rtl else words
    return elements.Line([
        _word_at(word, x0 + idx * step, y0, x0 + (idx + 0.9) * step, y1) for idx, word in enumerate(geo_words)
    ])


def _page(lines, image=None, dims=(1000, 800), **kwargs):
    """A page whose lines form a single block, as in the default builder configuration"""
    image = np.zeros((10, 10, 3), dtype=np.uint8) if image is None else image
    return elements.Page(image, [elements.Block(lines=lines)], 0, dims, **kwargs)


def _texts(items):
    return [[" ".join(word.value for word in line.words) for line in item.lines] for item in items]


def _flat_texts(items):
    return [text for item in _texts(items) for text in item]


def _prediction(value, y0, y1):
    return elements.Prediction(value, 0.9, ((0.1, y0), (0.9, y1)), 0.9, _ORIENTATION)


def _kie_page(predictions=None):
    """A KIE page whose predictions are stored bottom-first"""
    if predictions is None:
        predictions = {CLASS_NAME: [_prediction("second", 0.5, 0.6), _prediction("first", 0.1, 0.2)]}
    return elements.KIEPage(np.zeros((10, 10, 3), dtype=np.uint8), predictions, 0, (1000, 800))


def _reading_order_page():
    """A page in the default builder configuration (single block) with a title, 2 columns & a footer"""
    lines = [_line_at("A Two Column Study", 0.2, 0.05, 0.8, 0.09)]
    lines += [_line_at(f"left line {idx}", 0.08, 0.14 + 0.05 * idx, 0.46, 0.17 + 0.05 * idx) for idx in range(3)]
    lines += [_line_at(f"right line {idx}", 0.54, 0.14 + 0.05 * idx, 0.92, 0.17 + 0.05 * idx) for idx in range(3)]
    lines += [_line_at("- item one", 0.08, 0.4, 0.46, 0.43), _line_at("Page 3 of 12", 0.4, 0.95, 0.6, 0.97)]
    # Shuffle the lines to make sure the export does not rely on the input order
    lines = [lines[idx] for idx in [5, 0, 8, 2, 4, 7, 1, 6, 3]]
    layout = [
        elements.LayoutElement("Title", 0.99, ((0.15, 0.04), (0.85, 0.1))),
        elements.LayoutElement("Text", 0.98, ((0.06, 0.12), (0.48, 0.32))),
        elements.LayoutElement("Text", 0.98, ((0.52, 0.12), (0.94, 0.32))),
        elements.LayoutElement("List-item", 0.97, ((0.06, 0.38), (0.48, 0.45))),
        elements.LayoutElement("Page-footer", 0.97, ((0.35, 0.94), (0.65, 0.98))),
    ]
    return _page(lines, layout=layout)


def _order_cells():
    return [
        elements.TableCell("Name", 0.9, ((0.1, 0.55), (0.4, 0.6)), 0, 0, 0, 0),
        elements.TableCell("Qty", 0.9, ((0.4, 0.55), (0.7, 0.6)), 0, 0, 1, 1),
        elements.TableCell("Bolt", 0.9, ((0.1, 0.6), (0.4, 0.65)), 1, 1, 0, 0),
        elements.TableCell("12|3", 0.9, ((0.4, 0.6), (0.7, 0.65)), 1, 1, 1, 1),
    ]


def _table_page(num_rows=2, num_cols=1, rotated=False):
    """A page with an intro line and one recognized table"""
    geo = ((0.1, 0.6), (0.4, 0.66), (0.4, 0.71), (0.1, 0.71)) if rotated else ((0.1, 0.6), (0.4, 0.71))
    cells = [
        elements.TableCell("head", 0.9, ((0.1, 0.6), (0.4, 0.65)), 0, 0, 0, 0),
        elements.TableCell("body", 0.9, ((0.1, 0.66), (0.4, 0.71)), 1, 1, 0, 0),
    ]
    table = elements.Table(cells=cells, num_rows=num_rows, num_cols=num_cols, geometry=geo)
    return _page([_line_at("intro line", 0.1, 0.1, 0.9, 0.15)], tables=[table])


def _rotated_line(text, x0, y0, x1, y1, deg, height, width):
    """A line rotated by `deg` degrees around the center of a page of the given size (in pixels)"""
    angle = np.deg2rad(deg)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = np.array([width / 2, height / 2])
    tokens = text.split()
    step = (x1 - x0) / len(tokens)
    words = []
    for idx, token in enumerate(tokens):
        pts = np.array([
            [(x0 + idx * step) * width, y0 * height],
            [(x0 + (idx + 0.9) * step) * width, y0 * height],
            [(x0 + (idx + 0.9) * step) * width, y1 * height],
            [(x0 + idx * step) * width, y1 * height],
        ])
        pts = ((pts - center) @ rot.T + center) / [width, height]
        words.append(elements.Word(token, 0.9, tuple(tuple(pt) for pt in pts), 0.9, _ORIENTATION))
    return elements.Line(words)


# --- Reading order ---------------------------------------------------------------------------------------------------


def test_page_reading_order():
    page = _reading_order_page()
    items = page.items_in_reading_order()
    assert all(isinstance(item, elements.Block) for item in items)
    rendered = [item.render(line_break=" ") for item in items]
    assert rendered[0] == "A Two Column Study"
    assert rendered[-1] == "Page 3 of 12"
    assert rendered.index("left line 0 left line 1 left line 2") < rendered.index(
        "right line 0 right line 1 right line 2"
    )
    # The JSON export follows the reading order too...
    exported = [
        " ".join(word["value"] for line in block["lines"] for word in line["words"])
        for block in page.export()["blocks"]
    ]
    assert exported[0] == "A Two Column Study"
    assert exported[-1] == "Page 3 of 12"
    assert exported.index("left line 0 left line 1 left line 2") < exported.index(
        "right line 0 right line 1 right line 2"
    )
    # ... which can be opted out of
    raw = page.export(reading_order=False)["blocks"]
    assert len(raw) == 1 and len(raw[0]["lines"]) == 9
    # render() too, with the page furniture that can be dropped, exactly like in the Markdown / HTML exports
    assert page.render().splitlines()[0] == "A Two Column Study"
    assert "Page 3 of 12" in page.render()
    assert "Page 3 of 12" not in page.render(include_furniture=False)

    # Multi-block pages are ordered at the block level
    top = elements.Block([_line_at("first words", 0.1, 0.1, 0.9, 0.15)])
    bottom = elements.Block([_line_at("last words", 0.1, 0.5, 0.9, 0.55)])
    page = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [bottom, top], 0, (1000, 800))
    assert [block.render() for block in page.items_in_reading_order()] == ["first words", "last words"]
    # The blocks are stored right-first, but render() linearizes them like the other exporters
    left = elements.Block(
        lines=[_line_at("left top", 0.08, 0.1, 0.45, 0.13), _line_at("left low", 0.08, 0.2, 0.45, 0.23)]
    )
    right = elements.Block(
        lines=[_line_at("right top", 0.55, 0.1, 0.92, 0.13), _line_at("right low", 0.55, 0.2, 0.92, 0.23)]
    )
    page = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [right, left], 0, (1000, 800))
    assert page.render() == "left top\n\nleft low\n\nright top\n\nright low"
    assert page.render(block_break=" | ") == "left top | left low | right top | right low"
    # Single-block and empty pages
    single = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [left], 0, (1000, 800))
    assert single.render(block_break=" | ") == "left top | left low"
    assert elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [], 0, (1000, 800)).render() == ""
    # Degenerate page dimensions
    lines = [_line_at("first line here", 0.1, 0.1, 0.5, 0.13), _line_at("second part", 0.6, 0.1, 0.9, 0.13)]
    for dims in [(0, 0), (0, 100), (100, 0)]:
        assert _flat_texts(page_reading_order(_page(lines, dims=dims))[0]) == ["first line here", "second part"]

    # Artefacts survive the regrouping
    artefact = elements.Artefact("qr_code", 0.9, ((0.1, 0.8), (0.2, 0.9)))
    page = elements.Page(
        np.zeros((10, 10, 3), dtype=np.uint8),
        [elements.Block(lines=[_line_at("a line", 0.1, 0.1, 0.9, 0.15)], artefacts=[artefact])],
        0,
        (1000, 800),
    )
    assert page.export()["blocks"][0]["artefacts"] == [artefact.export()]
    # ... also those of a block without any line
    artefact = elements.Artefact("qr_code", 0.9, ((0.7, 0.7), (0.9, 0.9)))
    orphan = elements.Block(lines=[], artefacts=[artefact], geometry=((0.7, 0.7), (0.9, 0.9)), objectness_score=0.9)
    text = elements.Block(lines=[_line_at("some text", 0.1, 0.1, 0.9, 0.15)])
    page = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [orphan, text], 0, (1000, 800))
    items = page.items_in_reading_order()
    assert [artefact.export() for artefact in items[-1].artefacts] == [artefact.export()]
    assert page.export()["blocks"][-1]["artefacts"] == [artefact.export()]


@pytest.mark.parametrize(
    "height, width, lines, degrees",
    [
        (
            1000,
            800,
            [
                ("big page title", 0.1, 0.05, 0.9, 0.09),
                ("left one", 0.1, 0.15, 0.45, 0.19),
                ("left two", 0.1, 0.21, 0.45, 0.25),
                ("left three", 0.1, 0.27, 0.45, 0.31),
                ("right one", 0.55, 0.15, 0.9, 0.19),
                ("right two", 0.55, 0.21, 0.9, 0.25),
                ("right three", 0.55, 0.27, 0.9, 0.31),
            ],
            (15, 25),
        ),
        (
            800,
            1200,
            [
                ("big page title", 0.1, 0.05, 0.9, 0.09),
                ("left one", 0.1, 0.15, 0.45, 0.19),
                ("left two", 0.1, 0.21, 0.45, 0.25),
                ("right one", 0.55, 0.15, 0.9, 0.19),
                ("right two", 0.55, 0.21, 0.9, 0.25),
            ],
            (-35, 35),
        ),
    ],
    ids=["portrait", "landscape"],
)
def test_page_reading_order_rotated(height, width, lines, degrees):
    # A rotated page is read like the same page without rotation
    def _rotated_page(deg):
        return _page([_rotated_line(*line, deg, height, width) for line in lines], dims=(height, width))

    expected = _rotated_page(0).export_as_markdown()
    assert expected.split()[:3] == ["big", "page", "title"]
    for deg in degrees:
        assert _rotated_page(deg).export_as_markdown().split() == expected.split()


def test_page_reading_order_with_tables():
    # A page-wide table does not prevent the columns above and below it from being detected
    lines = [_line_at("A title over both columns", 0.2, 0.02, 0.8, 0.06)]
    for col, x in (("left", 0.05), ("right", 0.55)):
        lines += [_line_at(f"{col} {i}", x, 0.1 + 0.05 * i, x + 0.4, 0.13 + 0.05 * i) for i in range(3)]
        lines += [_line_at(f"{col} {i}", x, 0.3 + 0.05 * i, x + 0.4, 0.33 + 0.05 * i) for i in range(3, 6)]
    page = _page(lines, tables=[elements.Table(_order_cells(), 2, 2, ((0.05, 0.25), (0.95, 0.28)), 0.95)])
    blocks = [item for item in page.items_in_reading_order() if isinstance(item, elements.Block)]
    # Each section is read column after column
    sections = [[f"{col} {i}" for col in ("left", "right") for i in idcs] for idcs in (range(3), range(3, 6))]
    assert _flat_texts(blocks) == ["A title over both columns", *sections[0], *sections[1]]

    # A table region from the layout model, without table structure (`detect_tables=False`): its lines keep the
    # region label, but they are not floats themselves, so they are neither nested into each other nor isolated
    lines = [
        _line_at("Pos Datum Einzelpreis Gesamt", 0.10, 0.40, 0.90, 0.44),  # header line merged across the cells
        _line_at("pro UE", 0.55, 0.425, 0.75, 0.46),  # second header row, under "Einzelpreis"
        _line_at("EUR", 0.80, 0.42, 0.88, 0.45),  # second header row, under "Gesamt": mostly inside the first line
        _line_at("1 Deutsch 22,50 22,50", 0.10, 0.48, 0.90, 0.52),
    ]
    page = _page(lines, layout=[elements.LayoutElement("Table", 0.9, ((0.08, 0.38), (0.92, 0.54)))])
    items, labels, _ = page_reading_order(page)
    texts = _flat_texts(items)
    assert texts == ["Pos Datum Einzelpreis Gesamt", "pro UE", "EUR", "1 Deutsch 22,50 22,50"]
    assert labels == ["Table"] * len(items)
    assert len(items) < len(lines)
    # Rendered like the rows of a table: one paragraph per line
    assert page.export_as_markdown().split("\n\n") == texts

    # The rows of a table region level with the paragraph beside it are read after that paragraph
    lines = [_line_at(f"intro line {i} of the body", 0.08, 0.05 + 0.04 * i, 0.92, 0.08 + 0.04 * i) for i in range(6)]
    lines += [
        _line_at(f"para line {i} beside the table", 0.08, 0.30 + 0.04 * i, 0.55, 0.33 + 0.04 * i) for i in range(4)
    ]
    lines += [_line_at(f"Row{i} {i}0", 0.62, 0.30 + 0.04 * i, 0.92, 0.33 + 0.04 * i) for i in range(4)]
    lines += [_line_at(f"outro line {i} of the body", 0.08, 0.50 + 0.04 * i, 0.92, 0.53 + 0.04 * i) for i in range(6)]
    layout = [
        elements.LayoutElement("Text", 0.9, ((0.06, 0.04), (0.94, 0.28))),
        elements.LayoutElement("Text", 0.9, ((0.06, 0.29), (0.57, 0.46))),
        elements.LayoutElement("Table", 0.9, ((0.60, 0.29), (0.94, 0.46))),
        elements.LayoutElement("Text", 0.9, ((0.06, 0.49), (0.94, 0.74))),
    ]
    items, labels, _ = page_reading_order(_page(lines, layout=layout))
    texts = _flat_texts(items)
    paragraph = [texts.index(f"para line {i} beside the table") for i in range(4)]
    rows = [texts.index(f"Row{i} {i}0") for i in range(4)]
    assert paragraph == list(range(paragraph[0], paragraph[0] + 4))
    assert rows == list(range(paragraph[-1] + 1, paragraph[-1] + 5))
    assert {label for item, label in zip(_texts(items), labels) if item[0].startswith("Row")} == {"Table"}

    # A receipt detected as one page-wide table under its header: the cells left over by a small recognized table are
    # rows of that table, not two text columns, whether or not the page-wide table element votes in the column detection
    lines = [
        _line_at("Corner Shop", 0.05, 0.010, 0.25, 0.030),
        _line_at("12 Main Street, Springfield", 0.05, 0.032, 0.40, 0.052),
        _line_at("2026-10-26 09:13", 0.05, 0.054, 0.30, 0.074),
    ]
    for i in range(8):
        lines.append(_line_at(f"Item {i} description", 0.05, 0.20 + 0.05 * i, 0.40, 0.23 + 0.05 * i))
        lines.append(_line_at(f"Remark for item {i} written out", 0.55, 0.20 + 0.05 * i, 0.90, 0.23 + 0.05 * i))
    layout = [elements.LayoutElement("Table", 0.9, ((0.03, 0.09), (0.97, 0.95)))]
    cells = [
        elements.TableCell("Header", 0.9, ((0.04, 0.10), (0.96, 0.13)), 0, 0, 0, 0),
        elements.TableCell("Subheader", 0.9, ((0.04, 0.13), (0.96, 0.16)), 1, 1, 0, 0),
    ]
    expected = [text for i in range(8) for text in (f"Item {i} description", f"Remark for item {i} written out")]
    for tables in ([], [elements.Table(cells, 2, 1, ((0.04, 0.10), (0.96, 0.16)), 0.9)]):
        items, _, _ = page_reading_order(_page(lines, layout=layout, tables=tables))
        texts = _flat_texts(item for item in items if isinstance(item, elements.Block))
        assert texts == ["Corner Shop", "12 Main Street, Springfield", "2026-10-26 09:13", *expected]


def test_reading_direction():
    # Two columns of Arabic text: the right column is read first, and the words of each line are emitted
    # from the rightmost to the leftmost one
    lines = [
        _line_at("النص في العمود الأيمن", 0.54, 0.1, 0.92, 0.14, rtl=True),
        _line_at("النص في العمود الأيسر", 0.08, 0.1, 0.46, 0.14, rtl=True),
    ]
    page = _page(lines)
    assert page.export_as_markdown() == "النص في العمود الأيمن\n\nالنص في العمود الأيسر"
    # An explicit direction takes precedence over the detection: the left column is read first
    assert page.export_as_markdown(direction="ltr") == "النص في العمود الأيسر\n\nالنص في العمود الأيمن"

    line = _line_at("one two three", 0.1, 0.1, 0.7, 0.15)
    assert [word.render() for word in ordered_line_words(line, "ltr")] == ["one", "two", "three"]
    line = _line_at("واحد اثنان ثلاثة", 0.1, 0.1, 0.7, 0.15)
    assert [word.render() for word in ordered_line_words(line, "rtl")] == ["ثلاثة", "اثنان", "واحد"]
    # Vertical pages read their words top to bottom
    stacked = elements.Line([_word_at(value, 0.1, 0.1 * idx, 0.2, 0.1 * idx + 0.05) for idx, value in enumerate("abc")])
    assert [word.render() for word in ordered_line_words(stacked, "ttb-rtl")] == ["a", "b", "c"]
    assert [word.render() for word in ordered_line_words(stacked, "ttb-ltr")] == ["a", "b", "c"]
    # A single-word line short-circuits the per-line detection
    single = elements.Line([_word_at("solo", 0.1, 0.1, 0.2, 0.15)])
    assert [word.render() for word in ordered_line_words(single, "auto", auto=True)] == ["solo"]

    # A vertical direction reaches every exporter
    page = _reading_order_page()
    for export in (page.render, page.export_as_markdown, page.export_as_asciidoc, page.export_as_html):
        assert isinstance(export(direction="ttb-ltr"), str)
    assert isinstance(page.export_as_xml(direction="ttb-rtl")[0], bytes)


def _bidi_line(visual, y0=0.1):
    """Build a line from its words as a bidirectional renderer draws them, from the leftmost to the rightmost one"""
    return _line_at(visual, 0.1, y0, 0.9, y0 + 0.04)


@pytest.mark.parametrize(
    "visual, direction, expected",
    [
        # Latin words in an Arabic line keep their order
        (
            "المشروع في Hugging Face Transformers مكتبة استخدمت",
            "rtl",
            "استخدمت مكتبة Hugging Face Transformers في المشروع",
        ),
        # Digits and symbols between two Latin words belong to the Latin run
        ("Visual Studio 2022 Community يستخدم", "rtl", "يستخدم Visual Studio 2022 Community"),
        # Digits between Arabic words follow the Arabic order
        ("30 من 12 صفحة", "rtl", "صفحة 12 من 30"),
        # Arabic words in a Latin line keep their order
        ("The phrase بالعالم مرحبا means hello world", "ltr", "The phrase مرحبا بالعالم means hello world"),
        # A number after a Latin run in a right-to-left line belongs to the run: product names with versions
        ("مكتبة Windows 10 استخدمت", "rtl", "استخدمت Windows 10 مكتبة"),
        ("مكتبة Python 3.12 استخدمت", "rtl", "استخدمت Python 3.12 مكتبة"),
        # Hebrew: Latin runs in a Hebrew line (digits after Hebrew stay European numbers)
        ("בתוך Python 3.12 בספרייה השתמשתי", "rtl", "השתמשתי בספרייה Python 3.12 בתוך"),
        ("שלום Hugging Face עולם", "rtl", "עולם Hugging Face שלום"),
        # A Hebrew run in a Latin line keeps its order; a number before it is not pulled into the run
        ("The phrase עולם שלום means hello", "ltr", "The phrase שלום עולם means hello"),
        ("Chapter 12 עולם שלום", "ltr", "Chapter 12 שלום עולם"),
        # A line of a single script is ordered as a whole
        ("one two three", "ltr", "one two three"),
        ("ثلاثة اثنان واحد", "rtl", "واحد اثنان ثلاثة"),
    ],
)
def test_ordered_line_words_embedded_runs(visual, direction, expected):
    line = _bidi_line(visual)
    assert " ".join(word.render() for word in ordered_line_words(line, direction)) == expected


def test_line_direction_with_more_latin_than_arabic():
    # Arabic page with lines where Latin letters outnumber the Arabic ones: the line still reads from the right
    lines = [
        _bidi_line("الصفحة اتجاه لتحديد طويل عربي سطر هذا", 0.05),
        _bidi_line("الإنجليزية الكلمات بعض على يحتوي الذي النص من", 0.1),
        _bidi_line("Hugging Face Transformers مكتبة", 0.15),
        _bidi_line("Retrieval-Augmented Generation تقنية", 0.2),
        # A Latin quotation on the Arabic page is still read from the left
        _bidi_line("Attention is all you need", 0.25),
        # A line of digits only has no strong direction and keeps the page direction
        _bidi_line("30 / 12", 0.3),
    ]
    page = _page(lines)
    expected = [
        "هذا سطر عربي طويل لتحديد اتجاه الصفحة",
        "من النص الذي يحتوي على بعض الكلمات الإنجليزية",
        "مكتبة Hugging Face Transformers",
        "تقنية Retrieval-Augmented Generation",
        "Attention is all you need",
        "12 / 30",
    ]
    assert page.render(block_break="\n").split("\n") == expected
    assert page.export_as_markdown(escape=False).replace("\n\n", "\n").split("\n") == expected
    html = page.export_as_html()
    assert all(line in html for line in expected)
    # On a Latin page, a line that reads the same from both sides keeps the page direction
    lines = [_bidi_line("A long English line sets the page direction", 0.1), _bidi_line("Hugging Face مكتبة", 0.15)]
    assert _page(lines).render(block_break="\n").split("\n")[1] == "Hugging Face مكتبة"


def test_document_forwards_reading_order_options():
    left = elements.Block(lines=[_line_at("left col", 0.08, 0.2, 0.45, 0.23)])
    right = elements.Block(lines=[_line_at("right col", 0.55, 0.2, 0.92, 0.23)])
    footer = elements.Block(lines=[_line_at("Page 1 of 2", 0.4, 0.95, 0.6, 0.97)])
    layout = [
        elements.LayoutElement("Text", 0.98, ((0.06, 0.18), (0.48, 0.26))),
        elements.LayoutElement("Text", 0.98, ((0.52, 0.18), (0.94, 0.26))),
        elements.LayoutElement("Page-footer", 0.97, ((0.35, 0.94), (0.65, 0.98))),
    ]
    page = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [right, left, footer], 0, (1000, 800), layout=layout)
    doc = elements.Document([page, page])
    assert (
        doc.render(page_break=" || ") == "left col\n\nright col\n\nPage 1 of 2 || left col\n\nright col\n\nPage 1 of 2"
    )
    assert "Page 1 of 2" not in doc.render(include_furniture=False)
    assert doc.render(block_break=" ", page_break=" || ").startswith("left col right col")
    assert doc.export_as("text", include_furniture=False) == doc.render(include_furniture=False)
    ordered = doc.export()["pages"][0]["blocks"]
    assert [block["lines"][0]["words"][0]["value"] for block in ordered] == ["left", "right", "Page"]
    raw = doc.export(reading_order=False)["pages"][0]["blocks"]
    assert [block["lines"][0]["words"][0]["value"] for block in raw] == ["right", "left", "Page"]
    assert doc.export_as("json", reading_order=False) == doc.export(reading_order=False)
    json.dumps(doc.export(reading_order=False))

    # KIE documents
    doc = elements.KIEDocument([_kie_page()])
    assert doc.render() == f"{CLASS_NAME}: first\n\n{CLASS_NAME}: second"
    # The reading direction reaches KIEPage.render through the document
    assert doc.render(direction="ttb-ltr") == f"{CLASS_NAME}: first\n\n{CLASS_NAME}: second"
    assert [p["value"] for p in doc.export()["pages"][0]["predictions"][CLASS_NAME]] == ["first", "second"]
    raw = doc.export(reading_order=False)["pages"][0]["predictions"][CLASS_NAME]
    assert [p["value"] for p in raw] == ["second", "first"]
    json.dumps(doc.export(reading_order=False))


def test_kie_page_exports():
    page = _kie_page()
    # Predictions are exported in reading order
    assert page.render() == f"{CLASS_NAME}: first\n\n{CLASS_NAME}: second"
    assert page.export_as_markdown() == f"**{CLASS_NAME}**\n\n- first\n- second"
    assert page.export_as_asciidoc() == f"*{CLASS_NAME}*\n\n* first\n* second"
    assert page.export_as("md") == page.export_as_markdown()
    with pytest.raises(ValueError):
        page.export_as("yaml")
    assert elements.KIEDocument([page]).export_as_markdown() == page.export_as_markdown()
    assert [p["value"] for p in page.export()["predictions"][CLASS_NAME]] == ["first", "second"]
    assert [p["value"] for p in page.export(reading_order=False)["predictions"][CLASS_NAME]] == ["second", "first"]
    xml = page.export_as_xml()[0].decode()
    assert xml.index(">first<") < xml.index(">second<")

    # Classes without any prediction are skipped by every text exporter
    kie = _kie_page({CLASS_NAME: [_prediction("second", 0.5, 0.6), _prediction("first", 0.1, 0.2)], "empty": []})
    assert TextExporter().export_kie_page(kie) == f"{CLASS_NAME}:\n\nfirst\nsecond"
    assert "empty" not in MarkdownExporter().export_kie_page(kie)
    assert "empty" not in AsciiDocExporter().export_kie_page(kie)
    assert "empty" not in HTMLExporter().export_kie_page(kie)
    # export_document dispatches on the page type and uses the format-specific page break
    mixed = elements.Document([_page([_line_at("a page", 0.1, 0.1, 0.9, 0.15)]), kie])
    assert TextExporter().export_document(mixed) == f"a page\n\n\n\n{CLASS_NAME}:\n\nfirst\nsecond"
    assert TextExporter().export_document(mixed, page_break=" // ").startswith("a page // ")


# --- Text formats ----------------------------------------------------------------------------------------------------


def test_page_export_as_markdown():
    page = _reading_order_page()
    parts = page.export_as_markdown().split("\n\n")
    assert parts[0] == "# A Two Column Study"
    assert parts[1] == "left line 0\nleft line 1\nleft line 2"
    # The list item belongs to the left column, hence it is read before the right column
    assert parts[2] == "- \\- item one"  # list item, with the raw OCR dash escaped
    assert parts[3] == "right line 0\nright line 1\nright line 2"
    assert parts[4] == "Page 3 of 12"
    # Page furniture can be dropped
    assert "Page 3 of 12" not in page.export_as_markdown(include_furniture=False)
    # AsciiDoc follows the same structure
    parts = page.export_as_asciidoc().split("\n\n")
    assert parts[0] == "== A Two Column Study"
    assert parts[2] == "* {empty}- item one"
    assert "Page 3 of 12" not in page.export_as_asciidoc(include_furniture=False)
    # Markdown structural characters are escaped by default
    page = _page([_line_at("*bold* #tag [link]", 0.1, 0.1, 0.9, 0.15)])
    assert page.export_as_markdown() == "\\*bold\\* \\#tag \\[link\\]"
    assert page.export_as_markdown(escape=False) == "*bold* #tag [link]"
    # A named character reference is escaped too, to keep the OCR text as is
    page = _page([_line_at("&copy; 2024 R&D", 0.1, 0.1, 0.9, 0.15)])
    assert page.export_as_markdown() == "\\&copy; 2024 R&D"
    assert page.export_as_markdown(escape=False) == "&copy; 2024 R&D"
    # Empty pages export to an empty string
    assert elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [], 0, (1000, 800)).export_as_markdown() == ""


@pytest.mark.parametrize(
    "line, expected",
    [
        ("3. not a list", "3\\. not a list"),
        ("12) neither", "12\\) neither"),
        ("  7.", "  7\\."),
        ("3", "3"),
        ("2022 was a year", "2022 was a year"),
        ("1.5 million", "1.5 million"),
        ("- dash", "\\- dash"),
        ("# hash", "\\# hash"),
    ],
)
def test_markdown_finalize_line(line, expected):
    assert MarkdownExporter().finalize_line(line) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # A backslash does not escape these mid-word in AsciiDoc and would be shown: use character references
        ("snake_case", "snake&#95;case"),
        ("C++", "C&#43;&#43;"),
        ("*bold* #tag", "&#42;bold&#42; &#35;tag"),
        ("x^2^ H~2~O", "x&#94;2&#94; H&#126;2&#126;O"),
        ("{attr} <<ref>>", "&#123;attr&#125; &#60;&#60;ref&#62;&#62;"),
        # A line made of a bracketed text would be read as a block attribute line, and dropped
        ("[1]", "&#91;1&#93;"),
        ("a\\b", "a&#92;b"),
        ("plain text: 50%", "plain text: 50%"),
        # A passthrough ($$...$$) would drop the dollars and show the references inside as is
        ("$$<img$$", "&#36;&#36;&#60;img&#36;&#36;"),
        # E-mail addresses are kept as is, so Asciidoctor links the whole address
        ("mail jane_doe@example.com", "mail jane_doe@example.com"),
        ("<john+tag@example.com>", "&#60;john+tag@example.com&#62;"),
        # AsciiDoc replaces these with a symbol, a dash or an ellipsis
        ("(C) Paris (R) (TM)", "&#40;C) Paris &#40;R) &#40;TM)"),
        ("pages 3--7 -- end", "pages 3&#45;-7 &#45;- end"),
        ("Wait... 12....", "Wait&#46;.. 12&#46;&#46;.."),
        ("D'LA it's 'quoted' 5'7", "D&#39;LA it&#39;s 'quoted' 5&#39;7"),
        ("(c) (A) a-b 1..2", "(c) (A) a-b 1..2"),
        # An index term: the parentheses would be dropped, and with three of them the text too
        ("f((x+1)(y+2))", "f&#40;(x&#43;1)(y&#43;2))"),
        ("(((note)))", "&#40;&#40;(note)))"),
        # A character reference would be replaced with its character
        ("&copy; 2024 R&D", "&#38;copy; 2024 R&D"),
        # The marker of a description list, also made by the ";" that ends a character reference
        ("Total:: 5", "Total&#58;: 5"),
        ("2001:db8::", "2001:db8&#58;:"),
        ("done ;;", "done ;&#59;"),
        ("int a[10];", "int a&#91;10&#93;&#59;"),
        ("std::cout a;b; c", "std::cout a;b; c"),
    ],
)
def test_asciidoc_escape_text(text, expected):
    assert AsciiDocExporter().escape_text(text) == expected


@pytest.mark.parametrize(
    "line, expected",
    [
        ("1. first", "{empty}1. first"),
        ("J. Smith", "{empty}J. Smith"),
        ("iv) fourth", "{empty}iv) fourth"),
        ("NOTE: keep dry", "{empty}NOTE: keep dry"),
        ("WARNING: hot", "{empty}WARNING: hot"),
        (". dot", "{empty}. dot"),
        ("'''", "{empty}'''"),
        ("1.5 million", "1.5 million"),
        ("Note: lower case", "Note: lower case"),
        ("2022 was a year", "2022 was a year"),
        ("'90s music", "'90s music"),
        ("'tis", "'tis"),
        # An attribute entry and the delimiter of a nested table would be left out
        (":name: John", "{empty}:name: John"),
        (":name:", "{empty}:name:"),
        ("!===", "{empty}!==="),
        (":) hello", ":) hello"),
        ("10:30: start", "10:30: start"),
        ("! warning", "! warning"),
    ],
)
def test_asciidoc_finalize_line(line, expected):
    assert AsciiDocExporter().finalize_line(line) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # "~~~" at the start of a line opens a code block, and "~~text~~" is struck through
        ("~~~", "\\~\\~\\~"),
        ("~~old~~ price", "\\~\\~old\\~\\~ price"),
        ("~5 min", "\\~5 min"),
    ],
)
def test_markdown_escape_text_tilde(text, expected):
    exporter = MarkdownExporter()
    assert exporter.finalize_line(exporter.escape_text(text)) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("&copy; 2024", "\\&copy; 2024"),
        ("use &amp; and &lt;div&gt;", "use \\&amp; and \\&lt;div\\&gt;"),
        ("&nbsp;&nbsp;", "\\&nbsp;\\&nbsp;"),
        ("R&D", "R&D"),
        ("AT&T Inc.", "AT&T Inc."),
        ("Q&A; session", "Q&A; session"),
        ("fish & chips;", "fish & chips;"),
        ("&;", "&;"),
        ("&1;", "&1;"),
    ],
)
def test_markdown_escape_text_entity(text, expected):
    # Markdown reads "&copy;" as the character: the ampersand of such a reference is escaped, any other one is kept
    assert MarkdownExporter().escape_text(text) == expected


def test_page_export_list_items():
    # Three separate single-line list items, each covered by its own List-item region -> three bullets
    lines = [_line_at(f"item number {idx}", 0.1, 0.1 + 0.1 * idx, 0.5, 0.13 + 0.1 * idx) for idx in range(3)]
    layout = [
        elements.LayoutElement("List-item", 0.9, ((0.08, 0.09 + 0.1 * idx), (0.52, 0.14 + 0.1 * idx)))
        for idx in range(3)
    ]
    page = _page(lines, layout=layout)
    assert page.export_as_markdown() == "- item number 0\n- item number 1\n- item number 2"
    assert page.export_as_asciidoc() == "* item number 0\n* item number 1\n* item number 2"
    # each list item is its own block in reading order
    items = page.items_in_reading_order()
    assert len(items) == 3
    assert all(len(item.lines) == 1 for item in items)
    # list items render as one <li> per item in HTML
    lines = [_line_at(f"item {idx} <x>", 0.1, 0.1 + 0.1 * idx, 0.5, 0.13 + 0.1 * idx) for idx in range(2)]
    page = _page(lines, layout=layout[:2])
    assert page.export_as_html() == "<ul>\n<li>item 0 &lt;x&gt;</li>\n<li>item 1 &lt;x&gt;</li>\n</ul>"

    # A single list item wrapped over three visual lines (one region) must render as ONE bullet, while a
    # second item (another region) is a second bullet.
    lines = [
        _line_at("first item wrapping over", 0.1, 0.10, 0.9, 0.13),
        _line_at("several visual lines here", 0.1, 0.14, 0.9, 0.17),
        _line_at("until it finally ends", 0.1, 0.18, 0.6, 0.21),
        _line_at("second short item", 0.1, 0.26, 0.5, 0.29),
    ]
    layout = [
        elements.LayoutElement("List-item", 0.9, ((0.08, 0.09), (0.92, 0.22))),
        elements.LayoutElement("List-item", 0.9, ((0.08, 0.25), (0.52, 0.30))),
    ]
    page = _page(lines, layout=layout)
    assert page.export_as_markdown() == (
        "- first item wrapping over several visual lines here until it finally ends\n- second short item"
    )
    items = page.items_in_reading_order()
    assert len(items) == 2
    assert len(items[0].lines) == 3 and len(items[1].lines) == 1


def test_page_export_as_html():
    page = _reading_order_page()
    html = page.export_as_html()
    # title heading, paragraphs in reading order, escaping
    assert html.startswith("<h1>")
    assert page.export_as("html") == html
    assert HTMLExporter().export_page(page) == html
    # Page furniture can be dropped from the HTML export too
    assert "Page 3 of 12" in html
    assert "Page 3 of 12" not in page.export_as_html(include_furniture=False)
    # Words recognized as empty strings must not produce an empty paragraph / list item
    blank = elements.Block(lines=[elements.Line([_word_at("", 0.1, 0.1, 0.4, 0.15)])])
    text = elements.Block(lines=[_line_at("real text", 0.1, 0.5, 0.9, 0.55)])
    page = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [blank, text], 0, (1000, 800))
    assert page.render() == "real text"
    assert page.export_as_markdown() == "real text"
    assert page.export_as_html() == "<p>real text</p>"


def test_export_as_dispatch():
    page = _reading_order_page()
    assert page.export_as("markdown") == page.export_as("md") == page.export_as_markdown()
    assert page.export_as("adoc") == page.export_as_asciidoc()
    assert page.export_as("text") == page.render()
    assert page.export_as("json") == page.export()
    assert isinstance(page.export_as("xml")[0], bytes)
    assert page.export_as("markdown", include_furniture=False) == page.export_as_markdown(include_furniture=False)
    with pytest.raises(ValueError):
        page.export_as("yaml")
    # The element export surface comes from the mixins in doctr.io.exporters, with the API unchanged
    for method in (
        "render",
        "export_as_xml",
        "export_as_markdown",
        "export_as_asciidoc",
        "export_as_html",
        "export_as",
    ):
        assert getattr(elements.Page, method) is getattr(PageExportsMixin, method)
        assert getattr(elements.KIEPage, method) is getattr(KIEPageExportsMixin, method)
        assert getattr(elements.Document, method) is getattr(DocumentExportsMixin, method)
    assert elements.Page.items_in_reading_order is PageExportsMixin.items_in_reading_order
    # The dispatcher covers every format, for every element
    page = _page([_line_at("page text", 0.1, 0.1, 0.9, 0.15)])
    kie_page = _kie_page({CLASS_NAME: [_prediction("value", 0.1, 0.2)]})
    formats = ("markdown", "md", "asciidoc", "adoc", "html", "text", "txt", "json", "dict", "xml", "hocr")
    for element in (page, kie_page, elements.Document([page]), elements.KIEDocument([kie_page])):
        for fmt in formats:
            assert element.export_as(fmt) is not None
        with pytest.raises(ValueError, match="unsupported export format"):
            element.export_as("pptx")

    # The document-level named methods carry the page break of their format
    doc = elements.Document([page, page])
    assert doc.export_as_html() == "<p>page text</p><hr><p>page text</p>"
    assert doc.export_as_html(page_break="\n") == "<p>page text</p>\n<p>page text</p>"
    assert doc.export_as_markdown() == "page text\n\n---\n\npage text"
    assert doc.export_as_asciidoc() == "page text\n\n<<<\n\npage text"
    assert doc.export_as_markdown(page_break="\n\n") == "page text\n\npage text"
    assert doc.export_as("markdown") == doc.export_as_markdown()
    assert doc.export_as("text") == doc.render()
    assert doc.export_as("json") == doc.export()
    assert len(doc.export_as("xml")) == 2 and len(doc.export_as_xml()) == 2
    with pytest.raises(ValueError):
        doc.export_as("pdf")
    kie_doc = elements.KIEDocument([kie_page, kie_page])
    kie_html = f"<h3>{CLASS_NAME}</h3>\n<ul>\n<li>value</li>\n</ul>"
    assert kie_doc.export_as_html() == f"{kie_html}<hr>{kie_html}"
    assert kie_page.export_as_html() == kie_html
    assert kie_page.export_as_html(direction="rtl") == kie_page.export_as_html()


def test_exporter_classes():
    # The exporter classes are usable directly, and export_document dispatches per page type
    page = _reading_order_page()
    md, adoc = MarkdownExporter(), AsciiDocExporter()
    assert md.export_page(page) == page.export_as_markdown()
    assert adoc.export_page(page) == page.export_as_asciidoc()

    class _Doc:
        pages = [page, page]

    assert md.export_document(_Doc()) == "\n\n---\n\n".join([page.export_as_markdown()] * 2)
    assert adoc.export_document(_Doc(), page_break="\n\n") == "\n\n".join([page.export_as_asciidoc()] * 2)
    # page_reading_order returns (items, labels, direction)
    items, labels, direction = page_reading_order(page)
    assert len(items) == len(labels) and direction == "ltr"
    # The base text exporter is abstract
    table = elements.Table(cells=[], num_rows=0, num_cols=0, geometry=((0.0, 0.0), (0.0, 0.0)))
    with pytest.raises(NotImplementedError):
        _PageTextExporter().render_table(table)
    with pytest.raises(NotImplementedError):
        _PageTextExporter().class_header("cls")


def test_table_exports():
    page = _page(
        [_line_at("before the table", 0.1, 0.1, 0.9, 0.14), _line_at("after the table", 0.1, 0.7, 0.9, 0.74)],
        tables=[elements.Table(_order_cells(), 2, 2, ((0.1, 0.55), (0.7, 0.65)), 0.95)],
    )
    assert page.export_as_markdown().split("\n\n") == [
        "before the table",
        "| Name | Qty |\n| --- | --- |\n| Bolt | 12\\|3 |",
        "after the table",
    ]
    asciidoc = page.export_as_asciidoc()
    assert "|===\n|Name |Qty\n\n|Bolt |12&#124;3\n|===" in asciidoc
    assert asciidoc.index("before the table") < asciidoc.index("|===") < asciidoc.index("after the table")
    # Recognized tables are part of the plain text render and of the HTML export
    page = _table_page()
    assert page.render() == "intro line\n\nhead\nbody"
    html = page.export_as_html()
    assert "<table>" in html and "<th>head</th>" in html and "<td>body</td>" in html
    assert html.index("<p>intro line</p>") < html.index("<table>")
    # A single-row table has a header but no body
    single = elements.Table(
        cells=[elements.TableCell("only", 0.9, ((0.1, 0.6), (0.4, 0.65)), 0, 0, 0, 0)],
        num_rows=1,
        num_cols=1,
        geometry=((0.1, 0.6), (0.4, 0.65)),
    )
    assert HTMLExporter().render_table(single) == "<table>\n<tr><th>only</th></tr>\n</table>"
    # An empty table contributes nothing to the page export
    empty = elements.Table(cells=[], num_rows=0, num_cols=0, geometry=((0.0, 0.0), (0.0, 0.0)))
    for exporter in (MarkdownExporter(), AsciiDocExporter(), HTMLExporter(), TextExporter()):
        assert exporter.render_table(empty) == ""
    page = _page([_line_at("only text", 0.1, 0.1, 0.9, 0.15)], tables=[empty])
    assert page.export_as_markdown() == "only text"
    assert page.export_as_html() == "<p>only text</p>"


def test_table_html_export_spans():
    geo = ((0.1, 0.6), (0.4, 0.65))

    def _table(cells, num_rows, num_cols):
        return elements.Table(
            cells=[elements.TableCell(value, 0.9, geo, *logic) for value, *logic in cells],
            num_rows=num_rows,
            num_cols=num_cols,
            geometry=geo,
        )

    # A cell merged over rows, a cell merged over columns: written with rowspan / colspan, the covered positions skipped
    merged = _table(
        [
            ("Item", 0, 1, 0, 0),
            ("Revenue", 0, 0, 1, 2),
            ("2023", 1, 1, 1, 1),
            ("2024", 1, 1, 2, 2),
            ("Widgets", 2, 2, 0, 0),
            ("10", 2, 2, 1, 1),
            ("12", 2, 2, 2, 2),
        ],
        3,
        3,
    )
    assert HTMLExporter().render_table(merged) == (
        '<table>\n<tr><th rowspan="2">Item</th><th colspan="2">Revenue</th></tr>\n'
        "<tr><td>2023</td><td>2024</td></tr>\n"
        "<tr><td>Widgets</td><td>10</td><td>12</td></tr>\n</table>"
    )
    # The dense grid of the other formats is unchanged
    assert merged.to_grid() == [["Item", "Revenue", ""], ["", "2023", "2024"], ["Widgets", "10", "12"]]
    # AsciiDoc: span specifiers and the number of columns; the header row spans columns only
    assert AsciiDocExporter().render_table(merged) == (
        '[cols="3*",options="header"]\n|===\n|Item 2+|Revenue\n\n| |2023 |2024\n|Widgets |10 |12\n|==='
    )
    body = _table(
        [("H1", 0, 0, 0, 0), ("H2", 0, 0, 1, 1), ("Group", 1, 2, 0, 0), ("a", 1, 1, 1, 1), ("b", 2, 2, 1, 1)], 3, 2
    )
    assert AsciiDocExporter().render_table(body) == (
        '[cols="2*",options="header"]\n|===\n|H1 |H2\n\n.2+|Group |a\n|b\n|==='
    )

    # A merge that would hide the text of another cell is not written: the dense layout is kept, no text is lost
    hiding = _table([("wide", 0, 0, 0, 1), ("inside", 0, 0, 1, 1), ("a", 1, 1, 0, 0), ("b", 1, 1, 1, 1)], 2, 2)
    assert HTMLExporter().render_table(hiding) == (
        "<table>\n<tr><th>wide</th><th>inside</th></tr>\n<tr><td>a</td><td>b</td></tr>\n</table>"
    )

    # A span reaching outside the grid is clipped to it
    clipped = _table([("head", 0, 0, 0, 5), ("a", 1, 1, 0, 0), ("b", 1, 1, 1, 1)], 2, 2)
    assert HTMLExporter().render_table(clipped) == (
        '<table>\n<tr><th colspan="2">head</th></tr>\n<tr><td>a</td><td>b</td></tr>\n</table>'
    )

    # Crossing merges: the first one in row-major order wins, whatever the order of the cells
    first, second, corner = ("", 0, 1, 0, 1), ("", 1, 2, 1, 2), ("z", 0, 0, 2, 2)
    expected = (
        '<table>\n<tr><th rowspan="2" colspan="2"></th><th>z</th></tr>\n'
        "<tr><td></td></tr>\n<tr><td></td><td></td><td></td></tr>\n</table>"
    )
    assert HTMLExporter().render_table(_table([first, second, corner], 3, 3)) == expected
    assert HTMLExporter().render_table(_table([second, first, corner], 3, 3)) == expected

    # A row covered entirely by merges from above is dropped and the row spans crossing it shrink
    full = _table([("A", 0, 1, 0, 0), ("B", 0, 1, 1, 1), ("x", 2, 2, 0, 0), ("y", 2, 2, 1, 1)], 3, 2)
    assert HTMLExporter().render_table(full) == (
        "<table>\n<tr><th>A</th><th>B</th></tr>\n<tr><td>x</td><td>y</td></tr>\n</table>"
    )
    tall = _table([("L", 0, 2, 0, 0), ("R", 0, 1, 1, 1), ("r2", 2, 2, 1, 1)], 3, 2)
    assert HTMLExporter().render_table(tall) == (
        '<table>\n<tr><th rowspan="2">L</th><th>R</th></tr>\n<tr><td>r2</td></tr>\n</table>'
    )

    # Merges sharing their top-left: the one ending first wins, whatever the order of the cells
    down, across = ("", 0, 1, 0, 0), ("", 0, 0, 0, 1)
    expected = '<table>\n<tr><th colspan="2"></th></tr>\n<tr><td></td><td></td></tr>\n</table>'
    assert HTMLExporter().render_table(_table([down, across], 2, 2)) == expected
    assert HTMLExporter().render_table(_table([across, down], 2, 2)) == expected


def test_logic_to_html():
    # [start_col, end_col, start_row, end_row]: a header cell over both columns, then a row of two cells; every cell
    # is an empty <td> (no header), the merges are written as in the HTML export
    logic = np.array([[0, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]], dtype=np.int64)
    assert _logic_to_html(logic) == (
        '<html><body><table>\n<tr><td colspan="2"></td></tr>\n<tr><td></td><td></td></tr>\n</table></body></html>'
    )
    # A cell over two rows
    assert _logic_to_html(np.array([[0, 0, 0, 1], [1, 1, 0, 0], [1, 1, 1, 1]])) == (
        '<html><body><table>\n<tr><td rowspan="2"></td><td></td></tr>\n<tr><td></td></tr>\n</table></body></html>'
    )
    # Only the given cells are written: a position no cell covers is left out, so a missing cell lowers TEDS-S
    assert _logic_to_html(np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]])) == (
        "<html><body><table>\n<tr><td></td><td></td></tr>\n<tr><td></td></tr>\n</table></body></html>"
    )
    # A row that no cell starts in or crosses is left out too, so that a missing row scores the same wherever it is
    assert _logic_to_html(np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 2, 2], [1, 1, 2, 2]])) == (
        "<html><body><table>\n<tr><td></td><td></td></tr>\n<tr><td></td><td></td></tr>\n</table></body></html>"
    )
    # A row that a merged cell crosses stays, so that its row span is unchanged
    assert _logic_to_html(np.array([[0, 0, 0, 1], [1, 1, 0, 0]])) == (
        '<html><body><table>\n<tr><td rowspan="2"></td><td></td></tr>\n<tr></tr>\n</table></body></html>'
    )
    # A cell that starts under a merged cell blocks the merge, as text does in the export
    assert _logic_to_html(np.array([[0, 1, 0, 0], [1, 1, 0, 0]])) == (
        "<html><body><table>\n<tr><td></td><td></td></tr>\n</table></body></html>"
    )
    # No cell, or no cell inside the table: an empty string, which TEDS scores 0
    assert _logic_to_html(np.zeros((0, 4), dtype=np.int64)) == ""
    assert _logic_to_html(np.array([[-1, -1, -1, -1]])) == ""


# --- XML / JSON ------------------------------------------------------------------------------------------------------


def test_xml_export_without_invalid_characters():
    text = "a\x00b\x1bc\x08d\ud800e\ufffef"
    cells = [elements.TableCell(text, 0.9, ((0.1, 0.6), (0.4, 0.65)), 0, 0, 0, 0)]
    table = elements.Table(cells=cells, num_rows=1, num_cols=1, geometry=((0.1, 0.6), (0.4, 0.65)))
    formula = elements.Formula(text, 0.8, ((0.3, 0.22), (0.7, 0.32)), 0.9)
    page = elements.Page(
        np.zeros((10, 10, 3), dtype=np.uint8),
        [elements.Block(lines=[_line_at(text, 0.1, 0.1, 0.9, 0.15)])],
        0,
        (1000, 800),
        tables=[table],
        formulas=[formula],
    )
    kie = elements.KIEPage(
        np.zeros((10, 10, 3), dtype=np.uint8),
        {CLASS_NAME: [elements.Prediction(text, 0.9, ((0.1, 0.1), (0.9, 0.2)), 0.9, {"value": 0, "confidence": None})]},
        0,
        (1000, 800),
    )
    for xml_bytes in (page.export_as_xml()[0], kie.export_as_xml()[0]):
        texts = [e.text for e in ET.fromstring(xml_bytes).iter() if e.text and e.text.strip()]
        assert "abcdef" in texts
        assert all(not re.search("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800\ufffe]", t) for t in texts)


def test_xml_export():
    page = _reading_order_page()
    xml = page.export_as_xml()[0].decode()
    words = re.findall(r'class="ocrx_word"[^>]*>([^<]*)<', xml)
    assert words[:4] == ["A", "Two", "Column", "Study"]
    assert words[-4:] == ["Page", "3", "of", "12"]
    assert words.index("left") < words.index("right")
    # The mixin method delegates to the exporter class, so the output is identical
    xml_bytes, tree = XMLExporter().export_page(page)
    assert isinstance(xml_bytes, bytes) and isinstance(tree, ET.ElementTree)
    assert page.export_as_xml()[0] == xml_bytes
    assert page.export_as("xml")[0] == xml_bytes
    kie = _kie_page({CLASS_NAME: [_prediction("hi", 0.1, 0.2)]})
    assert kie.export_as_xml()[0] == XMLExporter().export_kie_page(kie)[0]
    doc = elements.Document([page, page])
    doc_xml = XMLExporter().export_document(doc)
    assert len(doc_xml) == 2 and doc.export_as_xml()[0][0] == doc_xml[0][0]

    # Recognized tables are serialized as an hOCR text area (they used to be dropped)
    xml = _table_page().export_as_xml()[0].decode()
    assert 'id="table_1"' in xml and ">head<" in xml and ">body<" in xml
    # The linearization can be opted out of: blocks first, then tables, in their stored order
    xml = _table_page().export_as_xml(reading_order=False)[0].decode()
    assert xml.index("intro") < xml.index(">head<")

    # x_size (text height in pixels) and x_fsize (font size in points) are estimated from the
    # element box height; the dpi kwarg scales the pixel-to-point conversion (default 72)
    page = _page([_line_at("one two", 0.1, 0.1, 0.9, 0.2)])
    xml = page.export_as_xml()[0].decode()
    # the line spans y=0.1..0.2 of a 1000px-high page -> 100px text height, 100pt at 72 dpi
    assert "x_size 100; x_fsize 100;" in xml
    assert "x_size 0;" not in xml
    assert "x_size 100; x_fsize 50;" in page.export_as_xml(dpi=144)[0].decode()
    # table rows and KIE predictions carry the estimated sizes as well
    # row 0 spans y=0.6..0.65 -> 50px, row 1 spans y=0.66..0.71 -> 50px
    assert "x_size 50; x_fsize 50;" in _table_page().export_as_xml()[0].decode()
    assert "x_size 100; x_fsize 100;" in kie.export_as_xml()[0].decode()

    assert _covering_region_indices([], [((0.0, 0.0), (1.0, 1.0))]) == []
    # Rotated geometries are rejected with an explicit error, for blocks, tables and KIE predictions alike
    poly = np.asarray([[0.1, 0.1], [0.4, 0.1], [0.4, 0.2], [0.1, 0.2]], dtype=np.float32)
    with pytest.raises(TypeError):
        _page([elements.Line([elements.Word("rot", 0.9, poly, 0.9, _ORIENTATION)])]).export_as_xml()
    with pytest.raises(TypeError):
        XMLExporter().export_page(_table_page(rotated=True))
    with pytest.raises(TypeError):
        _kie_page({CLASS_NAME: [elements.Prediction("rot", 0.9, poly, 0.9, _ORIENTATION)]}).export_as_xml()


def test_json_export():
    # Straight boxes built from a detection array carry np.float32 coordinates
    page = elements.Page(
        np.zeros((10, 10, 3), dtype=np.uint8),
        [
            elements.Block(
                lines=[
                    elements.Line([
                        elements.Word(
                            "np",
                            np.float32(0.9),
                            ((np.float32(0.1), np.float32(0.1)), (np.float32(0.4), np.float32(0.2))),
                            np.float32(0.8),
                            {"value": np.int64(0), "confidence": None},
                        )
                    ])
                ]
            )
        ],
        np.int64(0),
        (np.int64(1000), np.int64(800)),
        {"value": np.float32(0.0), "confidence": np.float32(1.0)},
    )
    exported = page.export()
    assert json.loads(json.dumps(exported)) is not None
    word = exported["blocks"][0]["lines"][0]["words"][0]
    assert [coord for point in word["geometry"] for coord in point] == pytest.approx([0.1, 0.1, 0.4, 0.2])
    assert all(type(coord) is float for point in word["geometry"] for coord in point)
    assert type(word["confidence"]) is float and type(word["objectness_score"]) is float
    assert type(word["crop_orientation"]["value"]) is int
    assert exported["page_idx"] == 0 and type(exported["page_idx"]) is int
    assert exported["dimensions"] == (1000, 800) and all(type(dim) is int for dim in exported["dimensions"])
    # Rotated lines / blocks resolve their geometry as points of Python floats, like the words
    poly = np.asarray([[0.1, 0.1], [0.4, 0.1], [0.4, 0.2], [0.1, 0.2]], dtype=np.float32)
    rot_page = _page([elements.Line([elements.Word("rot", 0.9, poly, 0.8, _ORIENTATION)])])
    geometry = rot_page.blocks[0].geometry
    assert isinstance(geometry, tuple) and all(type(coord) is float for point in geometry for coord in point)
    rot_export = rot_page.export()
    assert isinstance(rot_export["blocks"][0]["geometry"], tuple)
    json.dumps(rot_export)
    # ... and a whole document round-trips through JSON
    doc = elements.Document([page, rot_page])
    assert elements.Document.from_dict(json.loads(json.dumps(doc.export()))) is not None

    # 0-d arrays and numpy scalars collapse to their Python equivalent
    assert to_json_safe(np.array(3.5)) == 3.5 and type(to_json_safe(np.array(3.5))) is float
    assert to_json_safe(np.int64(7)) == 7 and type(to_json_safe(np.int64(7))) is int
    assert to_json_safe(np.bool_(True)) is True
    # arrays become nested tuples, so `create_obj_patch` still recognizes an exported geometry
    assert to_json_safe(np.asarray([[0.0, 1.0], [2.0, 3.0]])) == ((0.0, 1.0), (2.0, 3.0))
    # lists stay lists, sets are normalized to lists, dict keys to str
    assert to_json_safe([np.float32(1.0), (np.int8(2),)]) == [1.0, (2,)]
    assert sorted(to_json_safe({np.int64(1), np.int64(2)})) == [1, 2]
    assert to_json_safe({np.int64(1): np.float32(0.5)}) == {"1": 0.5}
    # anything already built-in is returned untouched
    assert to_json_safe("text") == "text" and to_json_safe(None) is None
    json.dumps(to_json_safe({"a": [np.float32(0.1)], "b": np.arange(3)}))


# --- Figures ---------------------------------------------------------------------------------------------------------


def _figure_page(caption="Figure 1 quarterly revenue", picture=((0.12, 0.30), (0.88, 0.60))):
    """A title, a paragraph, a captioned figure and a closing paragraph"""
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[300:600, 100:700] = (255, 0, 0)
    lines = [
        _line_at("Annual Report", 0.2, 0.04, 0.8, 0.08),
        _line_at("Revenue grew steadily", 0.1, 0.12, 0.9, 0.16),
        _line_at("axis label", 0.15, 0.45, 0.35, 0.48),  # inside the figure
        _line_at("The trend continued", 0.1, 0.72, 0.9, 0.76),
    ]
    layout = [
        elements.LayoutElement("Title", 0.99, ((0.15, 0.03), (0.85, 0.09))),
        elements.LayoutElement("Text", 0.98, ((0.08, 0.11), (0.92, 0.17))),
        elements.LayoutElement("Picture", 0.97, picture),
        elements.LayoutElement("Text", 0.98, ((0.08, 0.71), (0.92, 0.77))),
    ]
    if caption is not None:
        lines.append(_line_at(caption, 0.2, 0.63, 0.8, 0.66))
        layout.append(elements.LayoutElement("Caption", 0.96, ((0.18, 0.62), (0.82, 0.67))))
    return _page(lines, image=image, layout=layout)


def test_page_reading_order_with_figures():
    page = _figure_page()
    items, labels, _ = page_reading_order(page, include_figures=True)
    kinds = [type(item).__name__ for item in items]
    assert kinds.count("LayoutElement") == 1
    figure_idx = kinds.index("LayoutElement")
    assert labels[figure_idx] == "Picture"
    rendered = [item.render(line_break=" ") if isinstance(item, elements.Block) else None for item in items]
    assert rendered.index("Revenue grew steadily") < figure_idx
    assert figure_idx < rendered.index("axis label") < rendered.index("Figure 1 quarterly revenue")
    assert page.items_in_reading_order(include_figures=True) == items
    # Figures are only returned on request
    default_items, default_labels, _ = page_reading_order(page)
    assert default_items == [item for item in items if not isinstance(item, elements.LayoutElement)]
    assert len(default_labels) == len(default_items) and "Picture" not in default_labels[:1]
    assert page.items_in_reading_order() == default_items
    assert all(hasattr(item, "lines") or isinstance(item, elements.Table) for item in page.items_in_reading_order())
    # The cache holds the figures
    assert page_reading_order(page, include_figures=True)[0] == items
    plain = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), page.blocks, 0, (1000, 800))
    assert all(isinstance(item, elements.Block) for item in plain.items_in_reading_order(include_figures=True))


def test_page_export_images(tmp_path):
    page = _figure_page()
    # Placeholder by default, the text is kept
    markdown = page.export_as_markdown()
    assert "<!-- image -->" in markdown
    assert markdown.index("Revenue grew steadily") < markdown.index("<!-- image -->")
    assert markdown.index("<!-- image -->") < markdown.index("Figure 1 quarterly revenue")
    assert "axis label" in markdown
    assert "// image" in page.export_as_asciidoc()
    assert "<!-- image -->" in page.export_as_html()
    # No image at all, but the text is kept
    for fmt in ("markdown", "asciidoc", "html"):
        exported = getattr(page, f"export_as_{fmt}")(images="none")
        assert "image" not in exported and "base64" not in exported
        assert "axis label" in exported
        assert "Figure 1 quarterly revenue" in exported

    # Embedded: the caption becomes the alt text and the inner text is dropped
    embedded = page.export_as_markdown(images="embedded")
    assert "![Figure 1 quarterly revenue](data:image/png;base64," in embedded
    assert "axis label" not in embedded
    # The caption is also a visible italic line under the image
    assert embedded.count("Figure 1 quarterly revenue") == 2
    assert re.search(
        r"!\[Figure 1 quarterly revenue\]\(data:image/png;base64,[^)]+\)\n\n\*Figure 1 quarterly revenue\*", embedded
    )
    jpeg = FigureEncoder("embedded", image_format="jpeg")
    assert "data:image/jpeg;base64," in page.export_as_markdown(images=jpeg)
    asciidoc = page.export_as_asciidoc(images="embedded")
    assert ".Figure 1 quarterly revenue\nimage::data:image/png;base64," in asciidoc
    html = page.export_as_html(images="embedded")
    assert '<figure><img src="data:image/png;base64,' in html
    assert "<figcaption>Figure 1 quarterly revenue</figcaption></figure>" in html
    assert 'alt="Figure 1 quarterly revenue"' in html

    # Referenced: the crops are written to disk
    with pytest.raises(ValueError, match="image_dir"):
        page.export_as_markdown(images="referenced")
    encoder = FigureEncoder("referenced", image_dir=tmp_path / "page", path_prefix="assets/")
    markdown = page.export_as_markdown(images=encoder)
    assert re.search(r"!\[Figure 1 quarterly revenue\]\(assets/page1_figure1-[0-9a-f]{8}\.png\)", markdown)
    assert len(encoder.written) == 1 and encoder.written[0].name.startswith("page1_figure1-")
    crop = cv2.imread(str(encoder.written[0]))
    assert crop.shape[0] < page.dimensions[0] and crop.shape[1] < page.dimensions[1]
    assert crop[..., 2].mean() > 200  # OpenCV reads BGR

    # Documents pass the image options through to their pages
    second = _figure_page()
    second.page_idx = 1
    doc = elements.Document([page, second])
    assert doc.export_as_markdown().count("<!-- image -->") == 2
    assert doc.export_as_markdown(images="none").count("<!-- image -->") == 0
    encoder = FigureEncoder("referenced", image_dir=tmp_path / "doc")
    doc.export_as_html(images=encoder)
    assert len(encoder.written) == 2

    # Without a caption, the alt text is empty
    page.layout = [region for region in page.layout if region.type != "Caption"]
    page._reading_order_cache = None
    assert 'alt=""' in page.export_as_html(images="embedded")

    # The inner text is also dropped when each line lies in the figure, but not the box of the block they form
    lines = [
        _line_at("Body text above the chart spanning the page", 0.05, 0.05, 0.95, 0.09),
        _line_at("AXIS", 0.30, 0.185, 0.40, 0.225),
        _line_at("LABEL", 0.45, 0.20, 0.45 + 0.299 / 0.9, 0.24),
        _line_at("Body text below the chart spanning the page", 0.05, 0.70, 0.95, 0.74),
    ]
    page = _page(
        lines,
        image=np.full((100, 80, 3), 200, dtype=np.uint8),
        layout=[elements.LayoutElement("Picture", 0.9, ((0.20, 0.20), (0.60, 0.60)))],
    )
    markdown = page.export_as_markdown(images="embedded")
    assert "![" in markdown
    assert "AXIS" not in markdown and "LABEL" not in markdown


def test_page_export_images_fallbacks():
    # A page restored from JSON has no pixels: placeholders, and the inner text is kept
    restored = elements.Page.from_dict(_figure_page().export())
    markdown = restored.export_as_markdown(images="embedded")
    assert "<!-- image -->" in markdown
    assert "axis label" in markdown
    assert "Figure 1 quarterly revenue" in markdown

    # A figure without pixels falls back to a placeholder and keeps its text and caption
    class SkippingEncoder(FigureEncoder):
        def source(self, page, region, index):
            return None

    page = _figure_page()
    markdown = page.export_as_markdown(images=SkippingEncoder("embedded"))
    assert "<!-- image -->" in markdown
    assert "axis label" in markdown
    assert "Figure 1 quarterly revenue" in markdown
    # With its pixels, the inner text is dropped
    assert "axis label" not in page.export_as_markdown(images="embedded")

    # The plain text and JSON exports ignore the figures
    assert "image" not in page.render()
    assert page.render().startswith("Annual Report")
    assert TextExporter().export_page(page, images="embedded") == page.render()
    exported = page.export()
    assert len(exported["blocks"]) == 5
    assert len(exported["layout"]) == 5
    json.dumps(exported)


@pytest.mark.parametrize(
    "exporter, escape, caption, expected",
    [
        (MarkdownExporter, True, 'Fig [1], "a" <b>', ['![Fig \\[1\\], "a" \\<b\\>](data:image/png;base64,']),
        (MarkdownExporter, False, 'Fig [1], "a" <b>', ['![Fig \\[1\\], "a" <b>](data:image/png;base64,']),
        (
            AsciiDocExporter,
            True,
            'Fig [1], "a" <b>',
            ['.Fig &#91;1&#93;, "a" &#60;b&#62;\nimage::data:image/png;base64,', '["Fig [1], \\"a\\" <b>"]'],
        ),
        (AsciiDocExporter, True, "... continued", [".&#46;.. continued\nimage::data:image/png;base64,"]),
        (AsciiDocExporter, True, None, ["image::data:image/png;base64,", "[]\n\nThe trend continued"]),
        (
            HTMLExporter,
            True,
            'Fig [1], "a" <b>',
            ['alt="Fig [1], &quot;a&quot; &lt;b&gt;"', '<figcaption>Fig [1], "a" &lt;b&gt;</figcaption>'],
        ),
    ],
)
def test_page_export_figure_captions(exporter, escape, caption, expected):
    exported = exporter().export_page(_figure_page(caption=caption), escape=escape, images="embedded")
    assert all(part in exported for part in expected)


def test_page_export_caption_formatting():
    # The caption is a separate paragraph under the image, escaped like the other text
    for escape, caption, expected in (
        (True, "Figure 1: *bold* claim", "\n\n*Figure 1: \\*bold\\* claim*"),
        (False, "Figure 1: plain", "\n\n*Figure 1: plain*"),
    ):
        page = _figure_page(caption=caption)
        markdown = page.export_as_markdown(images="embedded", escape=escape)
        image_end = markdown.index(")", markdown.index("](data:image/png;base64,"))
        assert markdown[image_end + 1 :].startswith(expected)
        # No caption line without pixels
        assert "<!-- image -->\n\n*" not in page.export_as_markdown(images="placeholder", escape=escape)
    # No caption line without a caption
    assert "\n\n*" not in _figure_page(caption=None).export_as_markdown(images="embedded")

    # AsciiDoc: the caption is the block title (without the automatic "Figure N." prefix) and the alt text
    page = _figure_page(caption="Figure 1: {author} revenue")
    asciidoc = page.export_as_asciidoc(images="embedded")
    assert '[caption=""]\n.Figure 1: &#123;author&#125; revenue\nimage::data:image/png;base64,' in asciidoc
    assert '["Figure 1: \\{author\\} revenue"]' in asciidoc
    raw = page.export_as_asciidoc(images="embedded", escape=False)
    assert '[caption=""]\n.Figure 1: {author} revenue\n' in raw and '["Figure 1: {author} revenue"]' in raw
    assert "[caption=" not in _figure_page(caption=None).export_as_asciidoc(images="embedded")

    # A caption hyphenated over two lines is joined back
    page = _figure_page(caption=None)
    caption_lines = [_line_at("Figure 1: quarterly rev-", 0.2, 0.63, 0.8, 0.66), _line_at("enue", 0.2, 0.67, 0.4, 0.7)]
    page.blocks = [*page.blocks, elements.Block(lines=caption_lines)]
    page.layout = [*page.layout, elements.LayoutElement("Caption", 0.96, ((0.18, 0.62), (0.82, 0.705)))]
    assert "![Figure 1: quarterly revenue](data:image/png;base64," in page.export_as_markdown(images="embedded")
    assert "<figcaption>Figure 1: quarterly revenue</figcaption>" in page.export_as_html(images="embedded")


@pytest.mark.parametrize(
    "lines, expected",
    [
        (["Figure 1: examples across dif-", "ferent categories"], "Figure 1: examples across different categories"),
        (["the Encoder pro-", "duces features"], "the Encoder produces features"),
        (["models trained on DocLayNet-", "trained data"], "models trained on DocLayNet-trained data"),
        (["a state-of-the-", "art model"], "a state-of-the-art model"),
        (["ends with a dash -", "then more"], "ends with a dash -then more"),
        (["Section 2-", "Results"], "Section 2- Results"),
        (["one line"], "one line"),
        (["", "  padded  ", ""], "padded"),
        ([], ""),
    ],
)
def test_join_caption_lines(lines, expected):
    assert _join_caption_lines(lines) == expected


@pytest.mark.parametrize(
    "lines, layout, expected",
    [
        (
            [("Figure 1", 0.2, 0.25, 0.8, 0.28)],
            [("Caption", ((0.18, 0.24), (0.82, 0.29))), ("Picture", ((0.1, 0.3), (0.9, 0.6)))],
            "![Figure 1](...)\n\n*Figure 1*",
        ),
        (
            [("Figure 2", 0.2, 0.52, 0.8, 0.55)],
            [
                ("Picture", ((0.1, 0.1), (0.9, 0.4))),
                ("Caption", ((0.18, 0.51), (0.82, 0.56))),
                ("Picture", ((0.1, 0.58), (0.9, 0.9))),
            ],
            "![](...)\n\n![Figure 2](...)\n\n*Figure 2*",
        ),
        (
            [("Figure A", 0.2, 0.26, 0.8, 0.29), ("Figure B", 0.2, 0.62, 0.8, 0.65)],
            [
                ("Caption", ((0.18, 0.255), (0.82, 0.295))),
                ("Picture", ((0.1, 0.3), (0.9, 0.6))),
                ("Caption", ((0.18, 0.615), (0.82, 0.655))),
            ],
            "![Figure A](...)\n\n*Figure A*\n\nFigure B",
        ),
        (
            [("Table 1", 0.2, 0.21, 0.8, 0.24), ("Figure 1", 0.2, 0.62, 0.8, 0.645)],
            [
                ("Table", ((0.1, 0.1), (0.9, 0.2))),
                ("Caption", ((0.18, 0.205), (0.82, 0.245))),
                ("Picture", ((0.1, 0.26), (0.9, 0.6))),
                ("Caption", ((0.18, 0.615), (0.82, 0.65))),
            ],
            "| A | B |\n| --- | --- |\n\nTable 1\n\n![Figure 1](...)\n\n*Figure 1*",
        ),
        (
            [("Figure 1: first line", 0.1, 0.62, 0.9, 0.645), ("second line", 0.1, 0.65, 0.9, 0.675)],
            [("Picture", ((0.1, 0.2), (0.9, 0.6))), ("Caption", ((0.08, 0.615), (0.92, 0.68)))],
            "![Figure 1: first line second line](...)\n\n*Figure 1: first line second line*",
        ),
        (
            [("Figure 1", 0.2, 0.63, 0.8, 0.66)],
            [("Picture", ((0.1, 0.2), (0.9, 0.8))), ("Caption", ((0.18, 0.62), (0.82, 0.67)))],
            "![Figure 1](...)\n\n*Figure 1*",
        ),
        (
            [("axis label", 0.3, 0.4, 0.5, 0.43), ("Figure 1", 0.2, 0.62, 0.8, 0.645)],
            [
                ("Picture", ((0.1, 0.2), (0.9, 0.6))),
                ("Text", ((0.28, 0.39), (0.52, 0.44))),
                ("Caption", ((0.18, 0.615), (0.82, 0.65))),
            ],
            "![Figure 1](...)\n\n*Figure 1*\n\naxis label",
        ),
        (
            [
                ("Figure 1: split", 0.1, 0.62, 0.45, 0.645),
                ("line", 0.5, 0.62, 0.9, 0.645),
                ("end", 0.1, 0.65, 0.9, 0.675),
            ],
            [("Picture", ((0.1, 0.2), (0.9, 0.6))), ("Caption", ((0.08, 0.615), (0.92, 0.68)))],
            "![Figure 1: split line end](...)\n\n*Figure 1: split line end*",
        ),
        (
            [
                ("Figure 1: first line", 0.1, 0.24, 0.9, 0.26),
                ("end", 0.1, 0.265, 0.25, 0.285),
                ("label", 0.1, 0.297, 0.2, 0.31),
            ],
            [("Caption", ((0.08, 0.235), (0.92, 0.29))), ("Picture", ((0.1, 0.3), (0.9, 0.6)))],
            "![Figure 1: first line end](...)\n\n*Figure 1: first line end*",
        ),
        (
            [
                ("Figure 1: first", 0.52, 0.259, 0.88, 0.279),
                ("second", 0.52, 0.284, 0.88, 0.304),
                *[(f"left {idx}", 0.06, 0.2 + 0.045 * idx, 0.46, 0.22 + 0.045 * idx) for idx in range(3)],
            ],
            [
                ("Picture", ((0.5, 0.136), (0.94, 0.249))),
                ("Caption", ((0.51, 0.254), (0.93, 0.309))),
                ("Picture", ((0.5, 0.33), (0.94, 0.507))),
            ],
            "left 0\n\nleft 1\n\nleft 2\n\n![Figure 1: first second](...)\n\n*Figure 1: first second*\n\n![](...)",
        ),
        (
            [("Figure 1", 0.2, 0.609, 0.8, 0.625), ("Table 1", 0.2, 0.755, 0.8, 0.77)],
            [
                ("Picture", ((0.1, 0.3), (0.9, 0.6))),
                ("Caption", ((0.18, 0.605), (0.82, 0.628))),
                ("Table", ((0.1, 0.63), (0.9, 0.75))),
                ("Caption", ((0.18, 0.752), (0.82, 0.773))),
            ],
            "![Figure 1](...)\n\n*Figure 1*\n\n| A | B |\n| --- | --- |\n\nTable 1",
        ),
        (
            [("axis A", 0.2, 0.2, 0.4, 0.23), ("Figure 2", 0.2, 0.62, 0.8, 0.645)],
            [
                ("Picture", ((0.1, 0.1), (0.9, 0.35))),
                ("Picture", ((0.1, 0.4), (0.9, 0.6))),
                ("Caption", ((0.18, 0.615), (0.82, 0.65))),
            ],
            "![](...)\n\n![Figure 2](...)\n\n*Figure 2*",
        ),
    ],
    ids=[
        "above",
        "closest_figure",
        "closest_caption",
        "table_caption",
        "multi_line_caption",
        "nested_caption",
        "text_region_in_figure",
        "split_caption_line",
        "text_at_figure_edge",
        "caption_between_figures",
        "table_with_own_caption",
        "stacked_figures",
    ],
)
@pytest.mark.parametrize("angle", [0, 8])
def test_page_export_figure_caption_pairing(lines, layout, expected, angle):
    def _geom(geometry):
        if not angle:
            return geometry
        pts = np.asarray(geometry, dtype=np.float32)
        pts = np.array([pts[0], [pts[1, 0], pts[0, 1]], pts[1], [pts[0, 0], pts[1, 1]]], dtype=np.float32)
        rad = np.deg2rad(angle)
        rotation = np.array([[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]], dtype=np.float32)
        return ((pts - 0.5) * (800, 1000) @ rotation / (800, 1000) + 0.5).astype(np.float32)

    lines = [
        elements.Line([
            elements.Word(word.value, 0.9, _geom(word.geometry), 0.9, word.crop_orientation)
            for word in _line_at(*line).words
        ])
        for line in lines
    ]
    tables = []
    for (x0, y0), (x1, y1) in [geometry for label, geometry in layout if label == "Table"]:
        cells = [
            elements.TableCell("A", 0.9, _geom(((x0, y0), ((x0 + x1) / 2, y1))), 0, 0, 0, 0),
            elements.TableCell("B", 0.9, _geom((((x0 + x1) / 2, y0), (x1, y1))), 0, 0, 1, 1),
        ]
        tables.append(elements.Table(cells, 1, 2, _geom(((x0, y0), (x1, y1))), 0.9))
    page = _page(
        lines,
        image=np.full((1000, 800, 3), 255, dtype=np.uint8),
        layout=[elements.LayoutElement(label, 0.9, _geom(geometry)) for label, geometry in layout],
        tables=tables,
    )
    assert re.sub(r"\(data:[^)]+\)", "(...)", page.export_as_markdown(images="embedded")) == expected


def test_page_export_figure_placement():
    # A figure beside a paragraph is exported after its last line
    lines = [_line_at("Wide title spanning the page", 0.1, 0.05, 0.9, 0.09)]
    # A 3-column author grid across the gutter: not detected as multi-column
    for row in range(4):
        y = 0.14 + row * 0.03
        lines += [_line_at(f"author{row}{col}", x, y, x + 0.18, y + 0.014) for col, x in enumerate((0.15, 0.41, 0.68))]
    ys = np.linspace(0.3, 0.64, 12)
    lines += [_line_at(f"body line {idx}", 0.08, y, 0.48, y + 0.014) for idx, y in enumerate(ys)]
    lines.append(_line_at("last line of the paragraph", 0.08, 0.662, 0.35, 0.676))
    lines.append(_line_at("Next section", 0.08, 0.70, 0.30, 0.712))
    layout = [
        elements.LayoutElement("Title", 0.9, ((0.09, 0.04), (0.91, 0.10))),
        elements.LayoutElement("Text", 0.9, ((0.07, 0.29), (0.49, 0.68))),
        elements.LayoutElement("Picture", 0.9, ((0.52, 0.31), (0.91, 0.667))),
        elements.LayoutElement("Section-header", 0.9, ((0.07, 0.695), (0.31, 0.715))),
    ]
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[310:667, 416:728] = 255
    markdown = _page(lines, image=image, layout=layout).export_as_markdown(images="embedded")
    assert (
        markdown.index("last line of the paragraph")
        < markdown.index("![](data:image/png")
        < markdown.index("Next section")
    )
    assert "body line 11\nlast line of the paragraph" in markdown
    # A second, overlapping region over the lines wrapping around the figure does not split the paragraph
    lines = [
        _line_at("one two three four five six", 0.05, 0.10, 0.90, 0.13),
        _line_at("seven eight nine ten eleven", 0.05, 0.14, 0.90, 0.17),
        _line_at("twelve thirteen fourteen fifteen", 0.05, 0.18, 0.90, 0.21),
        _line_at("sixteen seventeen", 0.05, 0.22, 0.50, 0.25),
        _line_at("eighteen nineteen", 0.05, 0.26, 0.50, 0.29),
        _line_at("twenty end.", 0.05, 0.30, 0.50, 0.33),
    ]
    layout = [
        elements.LayoutElement("Text", 0.90, ((0.04, 0.09), (0.91, 0.215))),
        elements.LayoutElement("Text", 0.59, ((0.04, 0.16), (0.51, 0.34))),
        elements.LayoutElement("Picture", 0.86, ((0.55, 0.22), (0.90, 0.34))),
    ]
    items, _, _ = page_reading_order(_page(lines, dims=(1810, 1280), layout=layout))
    assert len(items) == 1 and len(items[0].lines) == 6

    # A loose text region enclosing a figure does not push the figure after its last line
    lines = [_line_at(f"above {idx}", 0.1, 0.1 + idx * 0.04, 0.9, 0.13 + idx * 0.04) for idx in range(3)]
    lines += [_line_at(f"below {idx}", 0.1, 0.7 + idx * 0.04, 0.9, 0.73 + idx * 0.04) for idx in range(3)]
    layout = [
        elements.LayoutElement("Text", 0.9, ((0.08, 0.09), (0.92, 0.83))),
        elements.LayoutElement("Picture", 0.9, ((0.2, 0.3), (0.8, 0.6))),
    ]
    markdown = _page(lines, image=np.zeros((1000, 800, 3), dtype=np.uint8), layout=layout).export_as_markdown()
    assert markdown.index("above 2") < markdown.index("<!-- image -->") < markdown.index("below 0")

    # A caption whose last line is closer to the table of the other column than to its own figure
    image = np.full((1000, 800, 3), 255, dtype=np.uint8)
    image[115:330, 420:720] = (0, 0, 255)
    lines = [
        _line_at("Figure 5: Prediction performance of a", 0.52, 0.352, 0.91, 0.366),
        _line_at("network trained on increasing fractions", 0.52, 0.37, 0.91, 0.384),
        _line_at("significantly better predictions.", 0.52, 0.419, 0.73, 0.434),
        _line_at("Body text of the left column", 0.08, 0.47, 0.48, 0.49),
    ]
    cells = [
        elements.TableCell("A", 0.9, ((0.102, 0.248), (0.29, 0.443)), 0, 0, 0, 0),
        elements.TableCell("B", 0.9, ((0.29, 0.248), (0.477, 0.443)), 0, 0, 1, 1),
    ]
    layout = [
        elements.LayoutElement("Picture", 0.9, ((0.526, 0.115), (0.903, 0.33))),
        elements.LayoutElement("Caption", 0.9, ((0.515, 0.348), (0.918, 0.438))),
        elements.LayoutElement("Table", 0.9, ((0.1, 0.245), (0.48, 0.445))),
        elements.LayoutElement("Text", 0.9, ((0.07, 0.465), (0.49, 0.495))),
    ]
    page = _page(
        lines, image=image, layout=layout, tables=[elements.Table(cells, 1, 2, ((0.102, 0.248), (0.477, 0.443)), 0.9)]
    )
    caption = (
        "Figure 5: Prediction performance of a network trained on increasing fractions "
        "significantly better predictions."
    )
    assert f"<figcaption>{caption}</figcaption>" in page.export_as_html(images="embedded")
    # The whole caption is read right after its figure
    markdown = page.export_as_markdown(images="placeholder")
    figure, table = markdown.index("<!-- image -->"), markdown.index("| A | B |")
    assert figure < markdown.index("Figure 5") < markdown.index("significantly better") < table


def test_page_export_figures_in_page_furniture():
    # A logo in the page header is read with it, and its text is labeled as page furniture
    page = _figure_page()
    page.page[10:40, 20:120] = (0, 0, 255)
    page.blocks[0].lines.append(_line_at("ACME", 0.04, 0.015, 0.12, 0.035))
    page.layout = [
        *page.layout,
        elements.LayoutElement("Page-header", 0.9, ((0.0, 0.0), (0.2, 0.05))),
        elements.LayoutElement("Picture", 0.9, ((0.02, 0.01), (0.15, 0.04))),
    ]
    # With the furniture, the logo is a figure like any other
    embedded = page.export_as_markdown(images="embedded")
    assert embedded.count("![") == 2 and "ACME" not in embedded
    placeholder = page.export_as_markdown(images="placeholder")
    assert placeholder.count("<!-- image -->") == 2 and "ACME" in placeholder
    # Without the furniture, neither the logo nor its text
    for images in ("none", "placeholder", "embedded"):
        exported = page.export_as_markdown(images=images, include_furniture=False)
        assert "ACME" not in exported
        assert "Annual Report" in exported and "Figure 1 quarterly revenue" in exported
    assert page.export_as_markdown(images="embedded", include_furniture=False).count("![") == 1
    assert page.export_as_markdown(images="placeholder", include_furniture=False).count("<!-- image -->") == 1

    # Same with a page header spanning the page, with more text beside the logo
    page = _figure_page()
    page.page[10:40, 20:120] = (0, 0, 255)
    page.blocks[0].lines.append(_line_at("ACME", 0.04, 0.015, 0.12, 0.035))
    page.blocks[0].lines.append(_line_at("Quarterly bulletin", 0.3, 0.015, 0.6, 0.035))
    page.layout = [
        *page.layout,
        elements.LayoutElement("Page-header", 0.9, ((0.0, 0.0), (1.0, 0.05))),
        elements.LayoutElement("Picture", 0.9, ((0.02, 0.01), (0.15, 0.04))),
    ]
    items, labels, _ = page_reading_order(page, include_figures=True)
    rendered = [
        item.type if isinstance(item, elements.LayoutElement) else item.render(line_break=" ") for item in items
    ]
    logo = next(
        idx for idx, item in enumerate(items) if isinstance(item, elements.LayoutElement) and item.geometry[0][1] < 0.05
    )
    assert labels[logo] == "Page-header"
    assert labels[rendered.index("ACME")] == "Page-header"
    assert "Quarterly bulletin" in rendered
    embedded = page.export_as_markdown(images="embedded")
    assert embedded.count("![") == 2 and "ACME" not in embedded and "Quarterly bulletin" in embedded
    assert page.export_as_markdown(images="placeholder").count("<!-- image -->") == 2
    # They are all left out without the furniture
    for images in ("none", "placeholder", "embedded"):
        exported = page.export_as_markdown(images=images, include_furniture=False)
        assert "ACME" not in exported and "Quarterly bulletin" not in exported


@pytest.mark.parametrize("bottom, in_furniture", [(0.0967, True), (0.135, False)])
def test_page_export_figure_partly_in_page_furniture(bottom, in_furniture):
    # A chart 60% or 40% inside the page header: furniture only when at least half inside, with its text
    page = _figure_page()
    page.page[30 : int(bottom * 1000), 320:480] = (0, 0, 255)
    page.blocks[0].lines.append(_line_at("Quarterly bulletin", 0.62, 0.015, 0.9, 0.035))
    page.blocks[0].lines.append(_line_at("tick", 0.42, 0.075, 0.5, 0.09))  # below the header
    page.layout = [
        *page.layout,
        elements.LayoutElement("Page-header", 0.9, ((0.0, 0.0), (1.0, 0.07))),
        elements.LayoutElement("Picture", 0.9, ((0.4, 0.03), (0.6, bottom))),
    ]
    items, labels, _ = page_reading_order(page, include_figures=True)
    chart = next(idx for idx, item in enumerate(items) if isinstance(item, elements.LayoutElement))
    tick = next(idx for idx, item in enumerate(items) if isinstance(item, elements.Block) and "tick" in item.render())
    expected = "Page-header" if in_furniture else "Picture"
    assert labels[chart] == labels[tick] == expected
    assert tick == chart + 1
    assert labels[tick + 1] == "Title"

    for images, markers in (("placeholder", "<!-- image -->"), ("embedded", "![")):
        exported = page.export_as_markdown(images=images)
        assert exported.count(markers) == 2
        assert ("tick" in exported) is (images == "placeholder")
        exported = page.export_as_markdown(images=images, include_furniture=False)
        assert "Quarterly bulletin" not in exported
        assert exported.count(markers) == (1 if in_furniture else 2)
        assert ("tick" in exported) is (images == "placeholder" and not in_furniture)


@pytest.mark.parametrize(
    "picture",
    [
        ((0.12, 0.30), (0.88, 0.60)),
        ((0.12, 0.30), (0.88, 0.30), (0.88, 0.60), (0.12, 0.60)),
    ],
)
def test_page_export_as_xml_figures(picture):
    page = _figure_page(picture=picture)
    xml = page.export_as_xml()[0].decode()
    assert 'class="ocr_photo" id="figure_1"' in xml
    assert 'title="bbox 96 300 704 600"' in xml
    assert "ocr_photo" in xml.split('name="ocr-capabilities" content="')[1].split('"')[0]
    # The raw order also carries the figures
    assert 'class="ocr_photo"' in page.export_as_xml(reading_order=False)[0].decode()


def test_formula_exports():
    # A display formula between two paragraphs is read in the text flow, and rendered as display math
    lines = [_line_at(f"intro line {i} of the body", 0.1, 0.05 + 0.04 * i, 0.9, 0.08 + 0.04 * i) for i in range(3)]
    lines += [_line_at(f"outro line {i} of the body", 0.1, 0.40 + 0.04 * i, 0.9, 0.43 + 0.04 * i) for i in range(3)]
    formula = elements.Formula(r"\frac { a } { b } < c", 0.8, ((0.3, 0.22), (0.7, 0.32)), 0.9)
    layout = [
        elements.LayoutElement("Text", 0.9, ((0.08, 0.04), (0.92, 0.17))),
        elements.LayoutElement("Formula", 0.9, ((0.3, 0.22), (0.7, 0.32))),
        elements.LayoutElement("Text", 0.9, ((0.08, 0.39), (0.92, 0.52))),
    ]
    page = _page(lines, layout=layout, formulas=[formula])
    items, labels, _ = page_reading_order(page)
    assert [type(item).__name__ for item in items] == ["Block", "Formula", "Block"]
    assert labels[1] == "Formula"
    assert page.items_in_reading_order()[1] is formula

    # The LaTeX source is not escaped as Markdown / AsciiDoc text, but HTML-escaped in HTML
    assert "\n\n$$\n\\frac { a } { b } < c\n$$\n\n" in page.export_as_markdown()
    assert "\n\n[latexmath]\n++++\n\\frac { a } { b } < c\n++++\n\n" in page.export_as_asciidoc()
    assert '\n<div class="formula">$$\\frac { a } { b } &lt; c$$</div>\n' in page.export_as_html()
    assert "\n\n\\frac { a } { b } < c\n\n" in page.render()
    xml = page.export_as_xml()[0].decode()
    assert '<span class="ocr_math" id="formula_1" title="bbox 240 220 560 320; x_wconf 80">' in xml
    assert "ocr_math" in ET.fromstring(page.export_as_xml()[0]).find(".//{*}meta[@name='ocr-capabilities']").get(
        "content"
    )
    # Raw order: blocks, then tables, then formulas
    assert '<span class="ocr_math"' in page.export_as_xml(reading_order=False)[0].decode()

    # JSON round trip
    exported = page.export()
    assert exported["formulas"] == [formula.export()]
    reloaded = elements.Page.from_dict(json.loads(json.dumps(exported)))
    assert reloaded.formulas[0].value == formula.value and reloaded.formulas[0].objectness_score == 0.9
    assert reloaded.export_as_markdown() == page.export_as_markdown()

    # An empty formula is left out of the exports
    page = _page(lines, layout=layout, formulas=[elements.Formula("", 0.0, ((0.3, 0.22), (0.7, 0.32)))])
    assert "$$" not in page.export_as_markdown() and "formula" not in page.export_as_html()


def _styled_word(text, x0, **style):
    font_style = {
        attribute: {"value": style.get(attribute, default), "confidence": 0.9}
        for attribute, default in (
            ("bold", False),
            ("italic", False),
            ("underline", "none"),
            ("strikethrough", False),
            ("color", "black"),
            ("highlight", "none"),
            ("category", "serif"),
            ("family", style.get("family", "Lora")),
        )
    }
    return elements.Word(text, 0.95, ((x0, 0.1), (x0 + 0.08, 0.12)), 0.9, _ORIENTATION, font_style)


def _styled_page():
    words = [
        _styled_word("Total", 0.1, bold=True),
        _styled_word("amount", 0.2, bold=True),
        _styled_word("is", 0.3),
        _styled_word("*due*", 0.4, color="red", underline="double"),
        _styled_word("now", 0.5, italic=True, highlight="green"),
        _styled_word("x", 0.6, bold=True, italic=True, strikethrough=True, underline="single", highlight="yellow"),
        _styled_word("white", 0.7, color="white", family='Q"uo\\te'),
    ]
    return _page([elements.Line(words)])


def test_font_style_exports():
    page = _styled_page()
    # Runs of words sharing the same style are marked up once, the text is escaped inside the markup
    assert page.export_as_markdown() == (
        '**Total amount** is <u style="text-decoration-style: double">\\*due\\*</u> '
        '<mark style="background: green">*now*</mark> <mark><u>~~***x***~~</u></mark> white'
    )
    assert page.export_as_markdown(escape=False).startswith("**Total amount** is <u")
    assert page.export_as_html() == (
        "<p><strong>Total amount</strong> is "
        '<span style="color: red"><u style="text-decoration-style: double">*due*</u></span> '
        '<mark style="background: green"><em>now</em></mark> <mark><u><s><strong><em>x</em></strong></s></u></mark> '
        "white</p>"
    )
    assert page.export_as_asciidoc() == (
        "{empty}**Total amount** is [.underline.double-underline.red]#&#42;due&#42;# [.green-background]#__now__# "
        "[.underline.line-through.yellow-background]#**__x__**# white"
    )
    # Plain text is never styled
    assert page.export_as("text") == page.render() == "Total amount is *due* now x white"

    # hOCR: bold / italic words, closest font family
    words = ET.fromstring(page.export_as_xml()[0]).findall(".//{*}span[@class='ocrx_word']")
    assert [child.tag.split("}")[-1] for child in words[0]] == ["strong"]
    assert words[0][0].text == "Total" and 'x_font "Lora"' in words[0].get("title")
    assert [child.tag.split("}")[-1] for child in words[5]] == ["strong"]
    assert [child.tag.split("}")[-1] for child in words[5][0]] == ["em"] and words[5][0][0].text == "x"
    assert len(words[2]) == 0 and words[2].text == "is"
    assert words[6].get("title").endswith('x_font "Q\\"uo\\\\te"')

    # Without font style, the exports are unchanged
    plain = _page([_line_at("Total amount is due", 0.1, 0.1, 0.5, 0.12)])
    assert plain.export_as_markdown() == "Total amount is due"
    assert plain.export_as_html() == "<p>Total amount is due</p>"
    assert "x_font" not in plain.export_as_xml()[0].decode()
    assert ET.fromstring(plain.export_as_xml()[0]).find(".//{*}strong") is None

    # KIE
    prediction = elements.Prediction(
        "Total", 0.9, ((0.1, 0.1), (0.9, 0.2)), 0.9, _ORIENTATION, {"bold": {"value": True, "confidence": 0.9}}
    )
    kie_page = _kie_page({CLASS_NAME: [prediction]})
    assert kie_page.export_as_markdown() == f"**{CLASS_NAME}**\n\n- **Total**"
    assert "<li><strong>Total</strong></li>" in kie_page.export_as_html()
    xml_word = ET.fromstring(kie_page.export_as_xml()[0]).find(".//{*}span[@class='ocrx_word']")
    assert xml_word[0].tag.endswith("strong") and xml_word[0].text == "Total"


def test_font_style_exports_can_be_plain():
    # Detected font style left out of the markup: the exports of a page without font style
    page = _styled_page()
    plain_text = "Total amount is *due* now x white"
    assert page.export_as_markdown(font_style=False) == "Total amount is \\*due\\* now x white"
    assert page.export_as_asciidoc(font_style=False) == "Total amount is &#42;due&#42; now x white"
    assert page.export_as_html(font_style=False) == f"<p>{plain_text}</p>"
    assert page.export_as("md", font_style=False) == page.export_as_markdown(font_style=False)
    xml = page.export_as_xml(font_style=False)[0]
    assert "x_font" not in xml.decode() and ET.fromstring(xml).find(".//{*}strong") is None
    words = ET.fromstring(xml).findall(".//{*}span[@class='ocrx_word']")
    assert [word.text for word in words] == plain_text.split()
    # ... while the font style stays in the predictions
    assert page.export()["blocks"][0]["lines"][0]["words"][0]["font_style"]["bold"]["value"] is True

    # Documents pass the option to their pages
    document = elements.Document([page, page])
    assert "**" not in document.export_as_markdown(font_style=False)
    assert "<strong>" not in document.export_as_html(font_style=False)
    assert "**" not in document.export_as_asciidoc(font_style=False)
    assert all(ET.fromstring(xml).find(".//{*}strong") is None for xml, _ in document.export_as_xml(font_style=False))
    assert "**Total amount**" in document.export_as("markdown")

    # KIE
    prediction = elements.Prediction(
        "Total", 0.9, ((0.1, 0.1), (0.9, 0.2)), 0.9, _ORIENTATION, {"bold": {"value": True, "confidence": 0.9}}
    )
    kie_page = _kie_page({CLASS_NAME: [prediction]})
    assert kie_page.export_as_markdown(font_style=False) == f"**{CLASS_NAME}**\n\n- Total"
    assert "<li>Total</li>" in kie_page.export_as_html(font_style=False)
    assert "**" not in kie_page.export_as_asciidoc(font_style=False).split("\n", 1)[1]
    xml_word = ET.fromstring(kie_page.export_as_xml(font_style=False)[0]).find(".//{*}span[@class='ocrx_word']")
    assert len(xml_word) == 0 and xml_word.text == "Total"
