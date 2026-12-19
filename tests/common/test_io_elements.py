import json
import pickle
from xml.etree.ElementTree import ElementTree

import numpy as np
import pandas as pd
import pytest

from doctr.file_utils import CLASS_NAME
from doctr.io import elements


def _mock_words(size=(1.0, 1.0), offset=(0, 0), confidence=0.9, objectness_score=0.9):
    return [
        elements.Word(
            "hello",
            confidence,
            ((offset[0], offset[1]), (size[0] / 2 + offset[0], size[1] / 2 + offset[1])),
            objectness_score,
            {"value": 0, "confidence": None},
        ),
        elements.Word(
            "world",
            confidence,
            ((size[0] / 2 + offset[0], size[1] / 2 + offset[1]), (size[0] + offset[0], size[1] + offset[1])),
            objectness_score,
            {"value": 0, "confidence": None},
        ),
    ]


def _mock_artefacts(size=(1, 1), offset=(0, 0), confidence=0.8):
    sub_size = (size[0] / 2, size[1] / 2)
    return [
        elements.Artefact(
            "qr_code", confidence, ((offset[0], offset[1]), (sub_size[0] + offset[0], sub_size[1] + offset[1]))
        ),
        elements.Artefact(
            "qr_code",
            confidence,
            ((sub_size[0] + offset[0], sub_size[1] + offset[1]), (size[0] + offset[0], size[1] + offset[1])),
        ),
    ]


def _mock_layout():
    return [
        elements.LayoutElement("Title", 0.95, ((0.1, 0.05), (0.9, 0.15))),
        elements.LayoutElement("Text", 0.88, ((0.1, 0.2), (0.9, 0.9))),
    ]


def _mock_lines(size=(1, 1), offset=(0, 0)):
    sub_size = (size[0] / 2, size[1] / 2)
    return [
        elements.Line(_mock_words(size=sub_size, offset=offset)),
        elements.Line(_mock_words(size=sub_size, offset=(offset[0] + sub_size[0], offset[1] + sub_size[1]))),
    ]


def _mock_prediction(size=(1.0, 1.0), offset=(0, 0), confidence=0.9, objectness_score=0.9):
    return [
        elements.Prediction(
            "hello",
            confidence,
            ((offset[0], offset[1]), (size[0] / 2 + offset[0], size[1] / 2 + offset[1])),
            objectness_score,
            {"value": 0, "confidence": None},
        ),
        elements.Prediction(
            "world",
            confidence,
            ((size[0] / 2 + offset[0], size[1] / 2 + offset[1]), (size[0] + offset[0], size[1] + offset[1])),
            objectness_score,
            {"value": 0, "confidence": None},
        ),
    ]


def _mock_blocks(size=(1, 1), offset=(0, 0)):
    sub_size = (size[0] / 4, size[1] / 4)
    return [
        elements.Block(
            _mock_lines(size=sub_size, offset=offset),
            _mock_artefacts(size=sub_size, offset=(offset[0] + sub_size[0], offset[1] + sub_size[1])),
        ),
        elements.Block(
            _mock_lines(size=sub_size, offset=(offset[0] + 2 * sub_size[0], offset[1] + 2 * sub_size[1])),
            _mock_artefacts(size=sub_size, offset=(offset[0] + 3 * sub_size[0], offset[1] + 3 * sub_size[1])),
        ),
    ]


def _mock_pages(block_size=(1, 1), block_offset=(0, 0)):
    return [
        elements.Page(
            np.random.randint(0, 255, (300, 200, 3), dtype=np.uint8),
            _mock_blocks(block_size, block_offset),
            0,
            (300, 200),
            {"value": 0.0, "confidence": 1.0},
            {"value": "EN", "confidence": 0.8},
        ),
        elements.Page(
            np.random.randint(0, 255, (500, 1000, 3), dtype=np.uint8),
            _mock_blocks(block_size, block_offset),
            1,
            (500, 1000),
            {"value": 0.15, "confidence": 0.8},
            {"value": "FR", "confidence": 0.7},
        ),
    ]


def _mock_kie_pages(prediction_size=(1, 1), prediction_offset=(0, 0)):
    return [
        elements.KIEPage(
            np.random.randint(0, 255, (300, 200, 3), dtype=np.uint8),
            {CLASS_NAME: _mock_prediction(prediction_size, prediction_offset)},
            0,
            (300, 200),
            {"value": 0.0, "confidence": 1.0},
            {"value": "EN", "confidence": 0.8},
        ),
        elements.KIEPage(
            np.random.randint(0, 255, (500, 1000, 3), dtype=np.uint8),
            {CLASS_NAME: _mock_prediction(prediction_size, prediction_offset)},
            1,
            (500, 1000),
            {"value": 0.15, "confidence": 0.8},
            {"value": "FR", "confidence": 0.7},
        ),
    ]


def test_element():
    with pytest.raises(KeyError):
        elements.Element(sub_elements=[1])


def test_word():
    word_str = "hello"
    conf = 0.8
    objectness_score = 0.9
    geom = ((0, 0), (1, 1))
    crop_orientation = {"value": 0, "confidence": None}
    word = elements.Word(word_str, conf, geom, objectness_score, crop_orientation)

    # Attribute checks
    assert word.value == word_str
    assert word.confidence == conf
    assert word.geometry == geom
    assert word.objectness_score == objectness_score
    assert word.crop_orientation == crop_orientation

    # Render
    assert word.render() == word_str

    # Export
    assert word.export() == {
        "value": word_str,
        "confidence": conf,
        "geometry": geom,
        "objectness_score": objectness_score,
        "crop_orientation": crop_orientation,
        "font_style": None,
    }

    # Repr
    assert word.__repr__() == f"Word(value='hello', confidence={conf:.2})"

    # Class method
    state_dict = {
        "value": "there",
        "confidence": 0.1,
        "geometry": ((0, 0), (0.5, 0.5)),
        "objectness_score": objectness_score,
        "crop_orientation": crop_orientation,
    }
    # Exports of earlier versions have no font style
    word = elements.Word.from_dict(state_dict)
    assert word.export() == {**state_dict, "font_style": None}
    assert word.font_style is None and word.style("bold") is None

    # Font style
    font_style = {"bold": {"value": True, "confidence": 0.9}, "family": {"value": "Lato", "confidence": 0.6}}
    word = elements.Word(word_str, conf, geom, objectness_score, crop_orientation, font_style)
    assert word.font_style == font_style
    assert word.style("bold") is True and word.style("family") == "Lato" and word.style("italic") is None
    assert word.export()["font_style"] == font_style
    assert elements.Word.from_dict(word.export()).font_style == font_style


def test_line():
    geom = ((0, 0), (0.5, 0.5))
    objectness_score = 0.9
    words = _mock_words(size=geom[1], offset=geom[0])
    line = elements.Line(words)

    # Attribute checks
    assert len(line.words) == len(words)
    assert all(isinstance(w, elements.Word) for w in line.words)
    assert line.geometry == geom
    assert line.objectness_score == objectness_score

    # Render
    assert line.render() == "hello world"

    # Export
    assert line.export() == {
        "words": [w.export() for w in words],
        "geometry": geom,
        "objectness_score": objectness_score,
    }

    # Repr
    words_str = " " * 4 + ",\n    ".join(repr(word) for word in words) + ","
    assert line.__repr__() == f"Line(\n  (words): [\n{words_str}\n  ]\n)"

    # Ensure that words repr does't span on several lines when there are none
    assert repr(elements.Line([], ((0, 0), (1, 1)))) == "Line(\n  (words): []\n)"

    # from dict
    state_dict = {
        "words": [
            {
                "value": "there",
                "confidence": 0.1,
                "geometry": ((0, 0), (1.0, 1.0)),
                "objectness_score": objectness_score,
                "crop_orientation": {"value": 0, "confidence": None},
                "font_style": None,
            }
        ],
        "geometry": ((0, 0), (1.0, 1.0)),
        "objectness_score": objectness_score,
    }
    line = elements.Line.from_dict(state_dict)
    assert line.export() == state_dict

    # Without any word, the geometry can not be resolved
    with pytest.raises(ValueError, match="line without any word"):
        elements.Line([])


def test_artefact():
    artefact_type = "qr_code"
    conf = 0.8
    geom = ((0, 0), (1, 1))
    artefact = elements.Artefact(artefact_type, conf, geom)

    # Attribute checks
    assert artefact.type == artefact_type
    assert artefact.confidence == conf
    assert artefact.geometry == geom

    # Render
    assert artefact.render() == "<[QR_CODE]>"

    # Export
    assert artefact.export() == {"type": artefact_type, "confidence": conf, "geometry": geom}

    # Repr
    assert artefact.__repr__() == f"Artefact(type='{artefact_type}', confidence={conf:.2})"


def test_layout_element():
    layout_type = "Title"
    conf = 0.9
    geom = ((0, 0), (1, 1))
    region = elements.LayoutElement(layout_type, conf, geom)

    # Attribute checks
    assert region.type == layout_type
    assert region.confidence == conf
    assert region.geometry == geom

    # Render
    assert region.render() == "<[TITLE]>"

    # Export
    assert region.export() == {"type": layout_type, "confidence": conf, "geometry": geom}

    # Repr
    assert region.__repr__() == f"LayoutElement(type='{layout_type}', confidence={conf:.2})"

    # Class method
    state_dict = {"geometry": ((0, 0), (0.5, 0.5)), "type": "Table", "confidence": 0.7}
    region = elements.LayoutElement.from_dict(state_dict)
    assert region.export() == state_dict


def test_table_cell():
    geom = ((0.1, 0.1), (0.3, 0.2))
    cell = elements.TableCell(
        value="hello", confidence=0.9, geometry=geom, row_start=0, row_end=1, col_start=2, col_end=2
    )

    # Attribute checks
    assert cell.value == "hello"
    assert cell.confidence == 0.9
    assert cell.geometry == geom
    assert (cell.row_start, cell.row_end, cell.col_start, cell.col_end) == (0, 1, 2, 2)
    assert cell.row_span == 2 and cell.col_span == 1

    # Render
    assert cell.render() == "hello"

    # Export
    assert cell.export() == {
        "geometry": geom,
        "value": "hello",
        "confidence": 0.9,
        "row_start": 0,
        "row_end": 1,
        "col_start": 2,
        "col_end": 2,
        "objectness_score": None,
    }

    # Class method
    cell2 = elements.TableCell.from_dict(cell.export())
    assert cell2.export() == cell.export()

    # Score of the table structure model
    cell = elements.TableCell("hello", 0.9, geom, 0, 1, 2, 2, objectness_score=0.8)
    assert cell.objectness_score == 0.8
    assert cell.export()["objectness_score"] == 0.8
    assert elements.TableCell.from_dict(cell.export()).objectness_score == 0.8
    # Exports of earlier versions have no objectness_score
    legacy = {k: v for k, v in cell.export().items() if k != "objectness_score"}
    assert elements.TableCell.from_dict(legacy).objectness_score is None


def _mock_table():
    # 2 x 2 table
    cells = [
        elements.TableCell("Name", 0.9, ((0.1, 0.1), (0.3, 0.2)), 0, 0, 0, 0),
        elements.TableCell("Age", 0.9, ((0.3, 0.1), (0.5, 0.2)), 0, 0, 1, 1),
        elements.TableCell("Alice", 0.9, ((0.1, 0.2), (0.3, 0.3)), 1, 1, 0, 0),
        elements.TableCell("30", 0.9, ((0.3, 0.2), (0.5, 0.3)), 1, 1, 1, 1),
    ]
    return elements.Table(cells=cells, num_rows=2, num_cols=2, geometry=((0.1, 0.1), (0.5, 0.3)), confidence=0.9)


def test_table():
    table = _mock_table()

    # Attribute checks
    assert table.num_rows == 2 and table.num_cols == 2
    assert len(table.cells) == 4
    assert all(isinstance(c, elements.TableCell) for c in table.cells)

    # Grid + render
    assert table.to_grid() == [["Name", "Age"], ["Alice", "30"]]
    assert table.render() == "Name\tAge\nAlice\t30"

    # Pandas
    df = pd.DataFrame(table.to_grid())
    assert df.shape == (2, 2)
    assert df.values.tolist() == [["Name", "Age"], ["Alice", "30"]]
    # With a header row
    table_grid = table.to_grid()
    df_h = pd.DataFrame(table_grid[1:], columns=table_grid[0])
    assert list(df_h.columns) == ["Name", "Age"]
    assert df_h.values.tolist() == [["Alice", "30"]]

    # Spanning cell: value placed at top-left of its span, the rest left empty
    spanned = elements.Table(
        cells=[
            elements.TableCell("merged", 0.9, ((0.0, 0.0), (1.0, 0.5)), 0, 0, 0, 1),
            elements.TableCell("a", 0.9, ((0.0, 0.5), (0.5, 1.0)), 1, 1, 0, 0),
            elements.TableCell("b", 0.9, ((0.5, 0.5), (1.0, 1.0)), 1, 1, 1, 1),
        ],
        num_rows=2,
        num_cols=2,
        geometry=((0.0, 0.0), (1.0, 1.0)),
    )
    assert spanned.to_grid() == [["merged", ""], ["a", "b"]]

    # Cells sharing a position: an empty cell never hides a value and the values are joined
    colliding = elements.Table(
        cells=[
            elements.TableCell("Model", 0.9, ((0.0, 0.0), (0.5, 0.5)), 0, 0, 0, 0),
            elements.TableCell("", 0.9, ((0.0, 0.0), (0.5, 0.5)), 0, 0, 0, 0),
            elements.TableCell("x", 0.9, ((0.5, 0.0), (1.0, 0.5)), 0, 0, 1, 1),
            elements.TableCell("y", 0.9, ((0.5, 0.0), (1.0, 0.5)), 0, 0, 1, 1),
        ],
        num_rows=1,
        num_cols=2,
        geometry=((0.0, 0.0), (1.0, 0.5)),
    )
    assert colliding.to_grid() == [["Model", "x y"]]

    # Export
    exported = table.export()
    assert set(exported.keys()) == {"geometry", "num_rows", "num_cols", "confidence", "cells"}
    assert exported["cells"] == [c.export() for c in table.cells]

    # Class method round-trip
    assert elements.Table.from_dict(table.export()).export() == table.export()

    # Repr
    assert table.__repr__().startswith("Table(")


def test_prediction():
    prediction_str = "hello"
    conf = 0.8
    geom = ((0, 0), (1, 1))
    objectness_score = 0.9
    crop_orientation = {"value": 0, "confidence": None}
    prediction = elements.Prediction(prediction_str, conf, geom, objectness_score, crop_orientation)

    # Attribute checks
    assert prediction.value == prediction_str
    assert prediction.confidence == conf
    assert prediction.geometry == geom
    assert prediction.objectness_score == objectness_score
    assert prediction.crop_orientation == crop_orientation

    # Render
    assert prediction.render() == prediction_str

    # Export
    assert prediction.export() == {
        "value": prediction_str,
        "confidence": conf,
        "geometry": geom,
        "objectness_score": objectness_score,
        "crop_orientation": crop_orientation,
        "font_style": None,
    }

    # Repr
    assert prediction.__repr__() == f"Prediction(value='hello', confidence={conf:.2}, bounding_box={geom})"

    # Class method
    state_dict = {
        "value": "there",
        "confidence": 0.1,
        "geometry": ((0, 0), (0.5, 0.5)),
        "objectness_score": 0.9,
        "crop_orientation": crop_orientation,
    }
    prediction = elements.Prediction.from_dict(state_dict)
    assert prediction.export() == {**state_dict, "font_style": None}
    font_style = {"italic": {"value": True, "confidence": 0.9}}
    prediction = elements.Prediction.from_dict({**state_dict, "font_style": font_style})
    assert prediction.style("italic") is True and prediction.export()["font_style"] == font_style


def test_block():
    geom = ((0, 0), (1, 1))
    sub_size = (geom[1][0] / 2, geom[1][0] / 2)
    objectness_score = 0.9
    lines = _mock_lines(size=sub_size, offset=geom[0])
    artefacts = _mock_artefacts(size=sub_size, offset=sub_size)
    block = elements.Block(lines, artefacts)

    # Attribute checks
    assert len(block.lines) == len(lines)
    assert len(block.artefacts) == len(artefacts)
    assert all(isinstance(w, elements.Line) for w in block.lines)
    assert all(isinstance(a, elements.Artefact) for a in block.artefacts)
    assert block.geometry == geom

    # Render
    assert block.render() == "hello world\nhello world"

    # Export
    assert block.export() == {
        "lines": [line.export() for line in lines],
        "artefacts": [artefact.export() for artefact in artefacts],
        "geometry": geom,
        "objectness_score": objectness_score,
    }


def test_block_artefacts_only():
    artefacts = _mock_artefacts()
    block = elements.Block(artefacts=artefacts)
    assert block.lines == []
    assert block.geometry == ((0, 0), (1, 1))
    assert block.render() == ""

    # Without any line or artefact, the geometry can not be resolved
    for kwargs in ({}, {"lines": [], "artefacts": []}):
        with pytest.raises(ValueError, match="block without any line or artefact"):
            elements.Block(**kwargs)
    # The objectness score is the confidence of the artefacts, which keeps the export valid JSON
    assert block.objectness_score == 0.8
    json.loads(json.dumps(block.export(), allow_nan=False))


def test_block_rotated_lines_from_dict():
    # Rotated geometries read back from an export are nested lists, not numpy arrays
    polygon = [[0.1, 0.1], [0.4, 0.2], [0.35, 0.4], [0.05, 0.3]]
    word = elements.Word("hello", 0.9, polygon, 0.9, {"value": 0, "confidence": None})
    line = elements.Line.from_dict(elements.Line([word], geometry=polygon).export())
    assert isinstance(line.geometry, list)

    # The block geometry is resolved as a rotated box, not as a straight one
    block = elements.Block([line])
    assert np.asarray(block.geometry).shape == (4, 2)

    # Exporting a page loaded from a dict keeps the rotated block geometry
    page = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [elements.Block([line])], 0, (10, 10))
    exported = json.loads(json.dumps(page.export()))
    reloaded = elements.Page.from_dict(exported).export()
    assert np.asarray(reloaded["blocks"][0]["geometry"]).shape == (4, 2)
    np.testing.assert_allclose(reloaded["blocks"][0]["geometry"], exported["blocks"][0]["geometry"], atol=1e-6)


@pytest.mark.parametrize("element_kind", ["line", "block"])
@pytest.mark.parametrize("rotated_first", [True, False])
def test_mixed_word_geometries_enclose_straight_box(element_kind, rotated_first):
    upright_box = ((0.125, 0.125), (0.875, 0.875))
    diamond = np.array([[0.5, 0.375], [0.625, 0.5], [0.5, 0.625], [0.375, 0.5]])
    orientation = {"value": 0, "confidence": None}
    upright = elements.Word("upright", 0.9, upright_box, 0.9, orientation)
    rotated = elements.Word("rotated", 0.9, diamond, 0.9, orientation)
    words = [rotated, upright] if rotated_first else [upright, rotated]

    if element_kind == "line":
        enclosure = elements.Line(words)
    else:
        enclosure = elements.Block([elements.Line([word]) for word in words])

    # Keep the existing representation chosen by the first geometry.
    expected = (
        [(0.125, 0.125), (0.875, 0.125), (0.875, 0.875), (0.125, 0.875)]
        if rotated_first
        else upright_box
    )
    np.testing.assert_allclose(enclosure.geometry, expected, rtol=0, atol=1e-6)


def test_page():
    page = np.zeros((300, 200, 3), dtype=np.uint8)
    page_idx = 0
    page_size = (300, 200)
    orientation = {"value": 0.0, "confidence": 0.0}
    language = {"value": "EN", "confidence": 0.8}
    blocks = _mock_blocks()
    layout = _mock_layout()
    page = elements.Page(page, blocks, page_idx, page_size, orientation, language, layout=layout)

    # Attribute checks
    assert len(page.blocks) == len(blocks)
    assert all(isinstance(b, elements.Block) for b in page.blocks)
    assert len(page.layout) == len(layout)
    assert all(isinstance(r, elements.LayoutElement) for r in page.layout)
    assert isinstance(page.page, np.ndarray)
    assert page.page_idx == page_idx
    assert page.dimensions == page_size
    assert page.orientation == orientation
    assert page.language == language

    # Render
    assert page.render() == "hello world\n\nhello world\n\nhello world\n\nhello world"

    # Export - `reading_order=False` serializes the blocks exactly as stored
    assert page.export(reading_order=False) == {
        "blocks": [b.export() for b in blocks],
        "page_idx": page_idx,
        "dimensions": page_size,
        "orientation": orientation,
        "language": language,
        "layout": [r.export() for r in layout],
        "tables": [],
        "formulas": [],
    }
    assert json.dumps(page.export()) and json.dumps(page.export(reading_order=False))

    # Export XML
    xml_bytes, xml_tree = page.export_as_xml()
    assert isinstance(xml_bytes, (bytes, bytearray)) and isinstance(xml_tree, ElementTree)
    # The detected language must be exported instead of being hardcoded to "en"
    assert xml_tree.getroot().get("xml:lang") == "EN"
    # hOCR title properties must be single-spaced
    titles = [el.get("title") for el in xml_tree.iter() if el.get("title") is not None]
    assert any(title.startswith("bbox ") for title in titles)
    assert all("  " not in title for title in titles)
    # Without a detected language, the export must fall back to "en"
    fallback_page = elements.Page(np.zeros((300, 200, 3), dtype=np.uint8), blocks, page_idx, page_size, orientation)
    assert fallback_page.export_as_xml()[1].getroot().get("xml:lang") == "en"

    # Repr
    assert "\n".join(repr(page).split("\n")[:2]) == f"Page(\n  dimensions={page_size!r}"

    # Show
    page.show(block=False)

    # Synthesize
    img = page.synthesize()
    assert isinstance(img, np.ndarray)
    assert img.shape == (*page_size, 3)


def test_page_without_layout():
    # Backward compatibility: layout defaults to an empty list
    page = np.zeros((300, 200, 3), dtype=np.uint8)
    page = elements.Page(page, _mock_blocks(), 0, (300, 200))

    assert page.layout == []
    assert page.export()["layout"] == []


def test_kiepage():
    page = np.zeros((300, 200, 3), dtype=np.uint8)
    page_idx = 0
    page_size = (300, 200)
    orientation = {"value": 0.0, "confidence": 0.0}
    language = {"value": "EN", "confidence": 0.8}
    predictions = {CLASS_NAME: _mock_prediction()}
    layout = _mock_layout()
    kie_page = elements.KIEPage(page, predictions, page_idx, page_size, orientation, language, layout=layout)

    # Attribute checks
    assert len(kie_page.predictions) == len(predictions)
    assert all(isinstance(b, elements.Prediction) for b in kie_page.predictions[CLASS_NAME])
    assert len(kie_page.layout) == len(layout)
    assert all(isinstance(r, elements.LayoutElement) for r in kie_page.layout)
    assert isinstance(kie_page.page, np.ndarray)
    assert kie_page.page_idx == page_idx
    assert kie_page.dimensions == page_size
    assert kie_page.orientation == orientation
    assert kie_page.language == language

    # Render
    assert kie_page.render() == "words: hello\n\nwords: world"

    # Export
    assert kie_page.export() == {
        "predictions": {CLASS_NAME: [b.export() for b in predictions[CLASS_NAME]]},
        "page_idx": page_idx,
        "dimensions": page_size,
        "orientation": orientation,
        "language": language,
        "layout": [r.export() for r in layout],
    }

    # Export XML
    xml_bytes, xml_tree = kie_page.export_as_xml()
    assert isinstance(xml_bytes, (bytes, bytearray)) and isinstance(xml_tree, ElementTree)
    # The detected language must be exported instead of being hardcoded to "en"
    assert xml_tree.getroot().get("xml:lang") == "EN"
    # hOCR title properties must be single-spaced
    titles = [el.get("title") for el in xml_tree.iter() if el.get("title") is not None]
    assert any(title.startswith("bbox ") for title in titles)
    assert all("  " not in title for title in titles)
    # Without a detected language, the export must fall back to "en"
    fallback_page = elements.KIEPage(
        np.zeros((300, 200, 3), dtype=np.uint8), predictions, page_idx, page_size, orientation
    )
    assert fallback_page.export_as_xml()[1].getroot().get("xml:lang") == "en"

    # Repr
    assert "\n".join(repr(kie_page).split("\n")[:2]) == f"KIEPage(\n  dimensions={page_size!r}"

    # Show
    kie_page.show(block=False)

    # Synthesize
    img = kie_page.synthesize()
    assert isinstance(img, np.ndarray)
    assert img.shape == (*page_size, 3)


def _legacy_page(page_cls, image, children):
    """Rebuild a page the way a previous release pickled it: its image stored as a plain `page` attribute"""
    page = page_cls(image, children, 0, image.shape[:2], {"value": 0.0, "confidence": None}, None)
    state = dict(page.__dict__)
    state["page"] = state.pop("_page")
    legacy = page_cls.__new__(page_cls)
    legacy.__dict__.update(state)
    return legacy


@pytest.mark.parametrize(
    "page_cls, children",
    [(elements.Page, []), (elements.KIEPage, {CLASS_NAME: []})],
)
def test_page_legacy_pickle(page_cls, children):
    image = np.random.randint(0, 255, (30, 20, 3), dtype=np.uint8)
    legacy = _legacy_page(page_cls, image, children)
    # what `pickle` stores for such a page: the `page` entry of its instance dict, no `_page`
    assert "page" in legacy.__reduce_ex__(4)[2]
    assert "_page" not in legacy.__reduce_ex__(4)[2]

    restored = pickle.loads(pickle.dumps(legacy))
    assert np.array_equal(restored.page, image)
    assert restored.synthesize().shape == (*image.shape[:2], 3)

    # setting the image afterwards replaces the legacy entry
    new_image = np.zeros_like(image)
    restored.page = new_image
    assert "page" not in restored.__dict__
    assert restored.page is new_image
    assert np.array_equal(pickle.loads(pickle.dumps(restored)).page, new_image)

    # a page without any image still behaves like a missing attribute
    empty = page_cls.__new__(page_cls)
    assert not hasattr(empty, "page")


def test_document():
    pages = _mock_pages()
    doc = elements.Document(pages)

    # Attribute checks
    assert len(doc.pages) == len(pages)
    assert all(isinstance(p, elements.Page) for p in doc.pages)

    # Render
    page_export = "hello world\n\nhello world\n\nhello world\n\nhello world"
    assert doc.render() == f"{page_export}\n\n\n\n{page_export}"

    # Export
    assert doc.export() == {"pages": [p.export() for p in pages]}
    assert json.dumps(doc.export())  # a full document export can be written to a JSON file as is

    # Export XML
    xml_output = doc.export_as_xml()
    assert isinstance(xml_output, list) and len(xml_output) == len(pages)
    # Check that the XML is well-formed in hOCR format
    for xml_bytes, xml_tree in xml_output:
        assert isinstance(xml_bytes, bytes)
        assert isinstance(xml_tree, ElementTree)
        root = xml_tree.getroot()
        assert root.tag == "html"
        assert root[0].tag == "head"
        assert root[1].tag == "body"
        assert root[1][0].tag == "div" and root[1][0].attrib["class"] == "ocr_page"
        for block in root[1][0]:
            assert block.tag == "div" and block.attrib["class"] == "ocr_carea"
            assert block[0].tag == "p" and block[0].attrib["class"] == "ocr_par"
            for line in block[0]:
                assert line.tag == "span" and line.attrib["class"] == "ocr_line"
                for word in line:
                    assert word.tag == "span" and word.attrib["class"] == "ocrx_word"

    # Show
    doc.show(block=False)

    # Synthesize
    img_list = doc.synthesize()
    assert isinstance(img_list, list) and len(img_list) == len(pages)


def test_kie_document():
    pages = _mock_kie_pages()
    doc = elements.KIEDocument(pages)

    # Attribute checks
    assert len(doc.pages) == len(pages)
    assert all(isinstance(p, elements.KIEPage) for p in doc.pages)

    # Render
    page_export = "words: hello\n\nwords: world"
    assert doc.render() == f"{page_export}\n\n\n\n{page_export}"

    # Export
    assert doc.export() == {"pages": [p.export() for p in pages]}

    # Export XML
    xml_output = doc.export_as_xml()
    assert isinstance(xml_output, list) and len(xml_output) == len(pages)
    # Check that the XML is well-formed in hOCR format
    for page, (xml_bytes, xml_tree) in zip(pages, xml_output):
        assert isinstance(xml_bytes, bytes)
        assert isinstance(xml_tree, ElementTree)
        root = xml_tree.getroot()
        assert root.tag == "html"
        assert root[0].tag == "head"
        assert root[1].tag == "body"
        assert len(root[1]) == 1 and root[1][0].tag == "div" and root[1][0].attrib["class"] == "ocr_page"
        # Every prediction is nested in the page, not appended next to it
        assert len(root[1][0]) == sum(len(preds) for preds in page.predictions.values())
        for block in root[1][0]:
            assert block.tag == "div" and block.attrib["class"] == "ocr_carea"
            assert block[0].tag == "p" and block[0].attrib["class"] == "ocr_par"
            for line in block[0]:
                assert line.tag == "span" and line.attrib["class"] == "ocr_line"
                for word in line:
                    assert word.tag == "span" and word.attrib["class"] == "ocrx_word"

    # Show
    doc.show(block=False)

    # Synthesize
    img_list = doc.synthesize()
    assert isinstance(img_list, list) and len(img_list) == len(pages)


def test_element_is_abstract():
    with pytest.raises(NotImplementedError):
        elements.Element.from_dict({})
    with pytest.raises(NotImplementedError):
        elements.Element().render()
    with pytest.raises(KeyError):
        elements.Element(unknown_child=[])


def test_artefact_from_dict_round_trip():
    artefact = elements.Artefact("qr_code", 0.8, ((0.1, 0.1), (0.2, 0.2)))
    assert elements.Artefact.from_dict(artefact.export()).export() == artefact.export()
    # Artefacts survive a Block round trip
    block = _mock_blocks()[0]
    assert elements.Block.from_dict(block.export()).export() == block.export()


def test_page_from_dict_restores_the_image():
    page = _mock_pages()[0]
    exported = page.export()
    # The page image is not part of the export, so a placeholder is used unless it is passed back
    restored = elements.Page.from_dict(exported)
    assert isinstance(restored, elements.Page) and restored.page.shape == (0, 0, 3)
    assert restored.export() == exported
    restored = elements.Page.from_dict(exported, page=page.page)
    assert np.array_equal(restored.page, page.page)
    assert elements.Page.from_dict(json.loads(json.dumps(exported))).render() == restored.render()
    # A page restored from a JSON file can still be displayed
    elements.Page.from_dict(json.loads(json.dumps(exported)), page=page.page).show(block=False)


def test_kie_page_and_kie_document_from_dict():
    kie_page = _mock_kie_pages()[0]
    exported = kie_page.export()
    restored = elements.KIEPage.from_dict(exported)
    assert isinstance(restored, elements.KIEPage) and restored.page.shape == (0, 0, 3)
    assert restored.export() == exported
    assert np.array_equal(elements.KIEPage.from_dict(exported, page=kie_page.page).page, kie_page.page)

    # A KIEDocument must rebuild KIEPage objects, not plain Page ones
    doc = elements.KIEDocument(_mock_kie_pages())
    restored_doc = elements.KIEDocument.from_dict(doc.export())
    assert isinstance(restored_doc, elements.KIEDocument)
    assert all(isinstance(page, elements.KIEPage) for page in restored_doc.pages)
    assert restored_doc.export() == doc.export()
    assert restored_doc.render() == doc.render()
    # The page images can be handed back positionally, page by page
    images = [page.page for page in doc.pages]
    restored_doc = elements.KIEDocument.from_dict(doc.export(), pages=images)
    assert all(np.array_equal(page.page, image) for page, image in zip(restored_doc.pages, images))

    # plain Document keeps rebuilding Page objects
    plain = elements.Document(_mock_pages())
    restored_plain = elements.Document.from_dict(plain.export())
    assert all(isinstance(page, elements.Page) for page in restored_plain.pages)
    assert restored_plain.export() == plain.export()


def test_formula():
    geometry = ((0.2, 0.3), (0.6, 0.4))
    formula = elements.Formula(r"x ^ { 2 }", 0.75, geometry, objectness_score=0.9)
    assert formula.value == r"x ^ { 2 }" and formula.confidence == 0.75 and formula.geometry == geometry
    assert formula.render() == r"x ^ { 2 }"
    assert repr(formula) == "Formula(value='x ^ { 2 }', confidence=0.75)"
    exported = formula.export()
    assert exported == {"geometry": geometry, "value": "x ^ { 2 }", "confidence": 0.75, "objectness_score": 0.9}
    assert elements.Formula.from_dict(exported).export() == exported
    # Exports without objectness score
    reloaded = elements.Formula.from_dict({k: v for k, v in exported.items() if k != "objectness_score"})
    assert reloaded.objectness_score is None

    page = elements.Page(np.zeros((10, 10, 3), dtype=np.uint8), [], 0, (10, 10), formulas=[formula])
    assert page.formulas == [formula]
    assert elements.Page.from_dict(page.export()).formulas[0].export() == exported
    # Exports of earlier versions have no formulas
    assert elements.Page.from_dict({k: v for k, v in page.export().items() if k != "formulas"}).formulas == []
