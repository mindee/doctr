import json

import numpy as np
import pytest
from test_io_elements import _mock_kie_pages, _mock_layout, _mock_pages

from doctr.utils import visualization


def test_visualize_page():
    pages = _mock_pages()
    image = np.ones((300, 200, 3))
    visualization.visualize_page(pages[0].export(), image, words_only=False)
    visualization.visualize_page(pages[0].export(), image, words_only=True, interactive=False)

    # with detected layout regions
    page_export = pages[0].export()
    page_export["layout"] = [region.export() for region in _mock_layout()]
    visualization.visualize_page(page_export, image, words_only=False, display_layout=True)
    visualization.visualize_page(page_export, image, words_only=False, display_layout=True, interactive=False)
    visualization.visualize_page(page_export, image, words_only=False, display_layout=False, interactive=False)

    with pytest.raises(ValueError):
        visualization.create_obj_patch([1, 2], (100, 100))
    with pytest.raises(ValueError):
        visualization.create_obj_patch((1, 2), (100, 100))
    with pytest.raises(ValueError):
        visualization.create_obj_patch((1, 2, 3, 4, 5), (100, 100))


def test_visualize_json_exports():
    # A page export read back from a JSON file stores the geometries as lists instead of tuples
    image = np.ones((300, 200, 3))
    page_export = _mock_pages()[0].export()
    page_export["layout"] = [region.export() for region in _mock_layout()]
    page_export["blocks"][0]["lines"][0]["words"][0]["geometry"] = ((0.1, 0.1), (0.4, 0.1), (0.4, 0.2), (0.1, 0.2))
    json_export = json.loads(json.dumps(page_export))
    for interactive in (True, False):
        visualization.visualize_page(json_export, image, words_only=False, interactive=interactive)
        fig = visualization.visualize_page(page_export, image, words_only=False, interactive=interactive)
        json_fig = visualization.visualize_page(json_export, image, words_only=False, interactive=interactive)
        assert len(json_fig.axes[0].patches) == len(fig.axes[0].patches)
        assert [text.get_text() for text in json_fig.axes[0].texts] == [text.get_text() for text in fig.axes[0].texts]

    kie_export = json.loads(json.dumps(_mock_kie_pages()[0].export()))
    fig = visualization.visualize_kie_page(kie_export, image, interactive=False, add_labels=True)
    assert [text.get_text() for text in fig.axes[0].texts] == ["hello", "world"]

    with pytest.raises(ValueError):
        visualization.create_obj_patch([[0.1, 0.1], [0.2]], (100, 100))


def test_visualize_page_tables_and_formulas():
    # The text of the tables and formulas is not part of the blocks
    image = np.ones((100, 200, 3))
    cells = [
        {"value": value, "confidence": 0.9, "geometry": ((x, 0.1), (x + 0.4, 0.3))}
        for x, value in ((0.1, "Total"), (0.5, ""))
    ]
    page = {
        "dimensions": (100, 200),
        "blocks": [],
        "tables": [{"geometry": ((0.1, 0.1), (0.9, 0.3)), "cells": cells}],
        "formulas": [{"value": "a ^ { 2 }", "confidence": 0.8, "geometry": ((0.3, 0.5), (0.7, 0.7))}],
    }
    words = ["Total (confidence: 90.00%)", "a ^ { 2 } (confidence: 80.00%)"]

    fig = visualization.visualize_page(page, image, interactive=False)
    assert [patch.get_label() for patch in fig.axes[0].patches] == words
    assert [text.get_text() for text in fig.axes[0].texts] == ["Total", "a ^ { 2 }"]
    # The table and its empty cell are only outlined with the other elements
    fig = visualization.visualize_page(page, image, words_only=False, interactive=False, add_labels=False)
    assert [patch.get_label() for patch in fig.axes[0].patches] == [
        "table",
        words[0],
        " (confidence: 90.00%)",
        words[1],
    ]
    # Every element can be hovered in an interactive plot
    fig = visualization.visualize_page(page, image, words_only=False)
    assert len(fig.axes[0].patches) == 4
    # Dollar signs are not read as math
    cells[0]["value"] = "$5_{ to $6"
    fig = visualization.visualize_page(page, image, interactive=False)
    fig.canvas.draw()


def test_polygon_patch_keeps_geometry():
    geometry = np.array([[0.1, 0.1], [0.4, 0.1], [0.4, 0.2], [0.1, 0.2]])
    patch = visualization.create_obj_patch(geometry, (100, 200))
    np.testing.assert_allclose(patch.get_xy()[:4], [[20, 10], [80, 10], [80, 20], [20, 20]])
    # The relative geometry passed in is not scaled in place
    np.testing.assert_allclose(geometry, [[0.1, 0.1], [0.4, 0.1], [0.4, 0.2], [0.1, 0.2]])
    patch = visualization.polygon_patch(geometry, (100, 200), preserve_aspect_ratio=True)
    np.testing.assert_allclose(patch.get_xy()[:4], [[20, 20], [80, 20], [80, 40], [20, 40]])


def test_visualize_kie_page():
    pages = _mock_kie_pages()
    image = np.ones((300, 200, 3))
    visualization.visualize_kie_page(pages[0].export(), image, words_only=False)
    visualization.visualize_kie_page(pages[0].export(), image, words_only=True, interactive=False)

    # with detected layout regions
    page_export = pages[0].export()
    page_export["layout"] = [region.export() for region in _mock_layout()]
    visualization.visualize_kie_page(page_export, image, words_only=False, display_layout=True)
    visualization.visualize_kie_page(page_export, image, words_only=False, display_layout=False, interactive=False)

    # static plots label each prediction when add_labels is set
    fig = visualization.visualize_kie_page(pages[0].export(), image, interactive=False, add_labels=True)
    assert [text.get_text() for text in fig.axes[0].texts] == ["hello", "world"]
    fig = visualization.visualize_kie_page(pages[0].export(), image, interactive=False, add_labels=False)
    assert len(fig.axes[0].texts) == 0


@pytest.mark.parametrize("num_colors", [0, 1, 3, 161, 175])
def test_get_colors(num_colors):
    colors = visualization.get_colors(num_colors)
    assert len(colors) == num_colors
    assert all(len(color) == 3 and all(0 <= c <= 1 for c in color) for color in colors)


def test_draw_boxes():
    image = np.ones((256, 256, 3), dtype=np.float32)
    boxes = [
        [0.1, 0.1, 0.2, 0.2],
        [0.15, 0.15, 0.19, 0.2],  # to suppress
        [0.5, 0.5, 0.6, 0.55],
        [0.55, 0.5, 0.7, 0.55],  # to suppress
    ]
    visualization.draw_boxes(boxes=np.array(boxes), image=image, block=False)
