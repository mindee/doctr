import numpy as np
import pytest

from doctr.models.detection.differentiable_binarization.base import DBPostProcessor
from doctr.models.detection.fast.base import FASTPostProcessor
from doctr.models.detection.linknet.base import LinkNetPostProcessor


def test_dbpostprocessor():
    postprocessor = DBPostProcessor(assume_straight_pages=True)
    r_postprocessor = DBPostProcessor(assume_straight_pages=False)
    with pytest.raises(AssertionError):
        postprocessor(np.random.rand(2, 512, 512).astype(np.float32))
    mock_batch = np.random.rand(2, 512, 512, 1).astype(np.float32)
    out = postprocessor(mock_batch)
    r_out = r_postprocessor(mock_batch)
    # Batch composition
    assert isinstance(out, list)
    assert len(out) == 2
    assert all(isinstance(sample, list) and all(isinstance(v, np.ndarray) for v in sample) for sample in out)
    assert all(all(v.shape[1] == 5 for v in sample) for sample in out)
    assert all(all(v.shape[1] == 5 and v.shape[2] == 2 for v in sample) for sample in r_out)
    # Relative coords
    assert all(all(np.all(np.logical_and(v[:, :4] >= 0, v[:, :4] <= 1)) for v in sample) for sample in out)
    assert all(all(np.all(np.logical_and(v[:, :4] >= 0, v[:, :4] <= 1)) for v in sample) for sample in r_out)
    # Repr
    assert repr(postprocessor) == "DBPostProcessor(bin_thresh=0.3, box_thresh=0.1)"
    # Edge case when the expanded points of the polygon has two lists
    issue_points = np.array(
        [
            [869, 561],
            [923, 581],
            [925, 595],
            [915, 583],
            [889, 583],
            [905, 593],
            [882, 601],
            [901, 595],
            [904, 604],
            [876, 608],
            [915, 614],
            [911, 605],
            [925, 601],
            [930, 616],
            [911, 617],
            [900, 636],
            [931, 637],
            [904, 649],
            [932, 649],
            [932, 628],
            [918, 627],
            [934, 624],
            [935, 573],
            [909, 569],
            [934, 562],
        ],
        dtype=np.int32,
    )
    out = postprocessor.polygon_to_box(issue_points)
    r_out = r_postprocessor.polygon_to_box(issue_points)
    assert isinstance(out, tuple) and len(out) == 4
    assert isinstance(r_out, np.ndarray) and r_out.shape == (4, 2)


@pytest.mark.parametrize("processor", [DBPostProcessor, FASTPostProcessor, LinkNetPostProcessor])
def test_box_score_bounds(processor):
    pred = np.arange(30, dtype=np.float32).reshape(5, 6)
    points = np.array([[1.2, 1.7], [3.1, 1.7], [3.1, 3.2], [1.2, 3.2]])
    # Straight boxes round outwards. Polygons use integer pixel coordinates.
    assert processor.box_score(pred, points) == pred[1:5, 1:5].mean()
    assert processor.box_score(pred, points, assume_straight_pages=False) == pred[1:4, 1:4].mean()
    assert processor.box_score(pred, points - 10) == pred[0, 0]
    assert processor.box_score(pred, points + 10) == pred[-1, -1]
    assert processor.box_score(pred, points + 10, assume_straight_pages=False) == 0.0


@pytest.mark.parametrize("processor", [DBPostProcessor, FASTPostProcessor, LinkNetPostProcessor])
@pytest.mark.parametrize(("w", "h"), [(2, 3), (3, 2)])
def test_straight_box_too_small(processor, w, h):
    bitmap = np.ones((h, w), dtype=np.uint8)
    pred = bitmap.astype(np.float32)
    boxes = processor().bitmap_to_boxes(pred, bitmap)
    assert boxes.shape == (0, 5)
    assert boxes.dtype == pred.dtype


@pytest.mark.parametrize("processor", [DBPostProcessor, FASTPostProcessor, LinkNetPostProcessor])
def test_rotated_box_preserves_contour(processor):
    bitmap = np.zeros((32, 48), dtype=np.uint8)
    for row in range(8, 20):
        bitmap[row, row : row + 8] = 1
    # Discard a component with a span of only one pixel along the short axis.
    bitmap[24:26, 10:28] = 1
    pred = bitmap.astype(np.float32)
    postprocessor = processor(assume_straight_pages=False)
    boxes = postprocessor.bitmap_to_boxes(pred, bitmap)
    assert boxes.shape == (1, 5, 2)
    # The four vertices must retain the slant, and the score must exclude the background.
    assert np.unique(boxes[0, :4, 0]).size > 2
    assert boxes[0, 4, 1] == 1


@pytest.mark.parametrize("processor", [DBPostProcessor, FASTPostProcessor, LinkNetPostProcessor])
@pytest.mark.parametrize("slanted", [False, True])
def test_rotated_box_is_centered(processor, slanted):
    height, width = 64, 96
    bitmap = np.zeros((height, width), dtype=np.uint8)
    for row in range(20, 33):
        # Same number of pixels on both sides of the center of the component
        start = 30 + (row - 20 if slanted else 0)
        bitmap[row, start : start + 25] = 1
    postprocessor = processor(assume_straight_pages=False)
    boxes = postprocessor.bitmap_to_boxes(bitmap.astype(np.float32), bitmap)
    assert boxes.shape == (1, 5, 2)
    # Pixel i covers [i, i + 1]
    center = [(30 + 55 + (12 if slanted else 0)) / 2, (20 + 33) / 2]
    np.testing.assert_allclose(boxes[0, :4].mean(axis=0) * [width, height], center, atol=1e-2)

    # Turning the map by 180 degrees turns the box by 180 degrees
    turned = bitmap[::-1, ::-1].copy()
    turned_boxes = postprocessor.bitmap_to_boxes(turned.astype(np.float32), turned)
    np.testing.assert_allclose(turned_boxes[0, :4], 1 - boxes[0, [2, 3, 0, 1]], atol=1e-4)


def test_db_straight_box_score_threshold():
    bitmap = np.zeros((8, 8), dtype=np.uint8)
    bitmap[1:4, 1:4] = 1
    pred = bitmap.astype(np.float32)
    # The 3x3 component is scored over a 4x4 window, including the bottom and right margins.
    boxes = DBPostProcessor(box_thresh=9 / 16).bitmap_to_boxes(pred, bitmap)
    np.testing.assert_array_equal(boxes, [[0, 0, 6 / 8, 6 / 8, 9 / 16]])
    assert DBPostProcessor(box_thresh=0.57).bitmap_to_boxes(pred, bitmap).shape == (0, 5)


def test_linknet_postprocessor():
    postprocessor = LinkNetPostProcessor()
    r_postprocessor = LinkNetPostProcessor(assume_straight_pages=False)
    with pytest.raises(AssertionError):
        postprocessor(np.random.rand(2, 512, 512).astype(np.float32))
    mock_batch = np.random.rand(2, 512, 512, 1).astype(np.float32)
    out = postprocessor(mock_batch)
    r_out = r_postprocessor(mock_batch)
    # Batch composition
    assert isinstance(out, list)
    assert len(out) == 2
    assert all(isinstance(sample, list) and all(isinstance(v, np.ndarray) for v in sample) for sample in out)
    assert all(all(v.shape[1] == 5 for v in sample) for sample in out)
    assert all(all(v.shape[1] == 5 and v.shape[2] == 2 for v in sample) for sample in r_out)
    # Relative coords
    assert all(all(np.all(np.logical_and(v[:4] >= 0, v[:4] <= 1)) for v in sample) for sample in out)


def test_fast_postprocessor():
    postprocessor = FASTPostProcessor()
    r_postprocessor = FASTPostProcessor(assume_straight_pages=False)
    with pytest.raises(AssertionError):
        postprocessor(np.random.rand(2, 512, 512).astype(np.float32))
    mock_batch = np.random.rand(2, 512, 512, 1).astype(np.float32)
    out = postprocessor(mock_batch)
    r_out = r_postprocessor(mock_batch)
    # Batch composition
    assert isinstance(out, list)
    assert len(out) == 2
    assert all(isinstance(sample, list) and all(isinstance(v, np.ndarray) for v in sample) for sample in out)
    assert all(all(v.shape[1] == 5 for v in sample) for sample in out)
    assert all(all(v.shape[1] == 5 and v.shape[2] == 2 for v in sample) for sample in r_out)
    # Relative coords
    assert all(all(np.all(np.logical_and(v[:4] >= 0, v[:4] <= 1)) for v in sample) for sample in out)


@pytest.mark.parametrize("postprocessor_cls", [DBPostProcessor, LinkNetPostProcessor, FASTPostProcessor])
@pytest.mark.parametrize("assume_straight_pages", [True, False])
def test_polygon_to_box_degenerate(postprocessor_cls, assume_straight_pages):
    # A polygon without area cannot be expanded into a box
    line = np.array([[0, 0], [10, 0], [20, 0]], dtype=np.int32)
    assert postprocessor_cls(assume_straight_pages=assume_straight_pages).polygon_to_box(line) is None
