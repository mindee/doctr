import numpy as np
import pytest
import torch

from doctr.models.detection._utils import _remove_padding
from doctr.transforms import Resize
from doctr.utils import Sample


def _attach_score(loc_pred: np.ndarray, score: float = 0.8) -> np.ndarray:
    """Attach a box score to a prediction.

    Straight pages: (N, 4) -> (N, 5) by appending a score column.
    Non-straight pages: (N, 4, 2) -> (N, 5, 2) by appending a trailing (0, score) row,
    matching the format produced by the detection post-processors.
    """
    if loc_pred.ndim == 2:  # straight pages
        scores = np.full((loc_pred.shape[0], 1), score, dtype=loc_pred.dtype)
        return np.concatenate([loc_pred, scores], axis=1)
    # non-straight pages
    score_rows = np.tile(np.array([[[0.0, score]]], dtype=loc_pred.dtype), (loc_pred.shape[0], 1, 1))
    return np.concatenate([loc_pred, score_rows], axis=1)


@pytest.mark.parametrize("pages", [[np.zeros((1000, 1000))], [np.zeros((1000, 2000))], [np.zeros((2000, 1000))]])
@pytest.mark.parametrize("preserve_aspect_ratio", [True, False])
@pytest.mark.parametrize("symmetric_pad", [True, False])
@pytest.mark.parametrize("assume_straight_pages", [True, False])
# with_score=True  -> (N, 5) / (N, 5, 2): the box score must be preserved untouched by padding removal
# with_score=False -> (N, 4) / (N, 4, 2): every coordinate is a real point and must be rectified
@pytest.mark.parametrize("with_score", [True, False])
def test_remove_padding(pages, preserve_aspect_ratio, symmetric_pad, assume_straight_pages, with_score):
    h, w = pages[0].shape
    # straight pages test cases
    if assume_straight_pages:
        loc_preds = [{"words": np.array([[0.7, 0.1, 0.7, 0.2]])}]
        if h == w or not preserve_aspect_ratio:
            expected = loc_preds
        else:
            if symmetric_pad:
                if h > w:
                    expected = [{"words": np.array([[0.9, 0.1, 0.9, 0.2]])}]
                else:
                    expected = [{"words": np.array([[0.7, 0.0, 0.7, 0.0]])}]
            else:
                if h > w:
                    expected = [{"words": np.array([[1.0, 0.1, 1.0, 0.2]])}]
                else:
                    expected = [{"words": np.array([[0.7, 0.2, 0.7, 0.4]])}]
    # non-straight pages test cases
    else:
        loc_preds = [{"words": np.array([[[0.9, 0.1], [0.9, 0.2], [0.8, 0.2], [0.8, 0.2]]])}]
        if h == w or not preserve_aspect_ratio:
            expected = loc_preds
        else:
            if symmetric_pad:
                if h > w:
                    expected = [{"words": np.array([[[1.0, 0.1], [1.0, 0.2], [1.0, 0.2], [1.0, 0.2]]])}]
                else:
                    expected = [{"words": np.array([[[0.9, 0.0], [0.9, 0.0], [0.8, 0.0], [0.8, 0.0]]])}]
            else:
                if h > w:
                    expected = [{"words": np.array([[[1.0, 0.1], [1.0, 0.2], [1.0, 0.2], [1.0, 0.2]]])}]
                else:
                    expected = [{"words": np.array([[[0.9, 0.2], [0.9, 0.4], [0.8, 0.4], [0.8, 0.4]]])}]

    # Optionally attach the box score; it must survive padding removal unchanged
    if with_score:
        loc_preds = [{k: _attach_score(v) for k, v in d.items()} for d in loc_preds]
        expected = [{k: _attach_score(v) for k, v in d.items()} for d in expected]

    resize = Resize((64, 64), preserve_aspect_ratio=preserve_aspect_ratio, symmetric_pad=symmetric_pad)
    result = _remove_padding(pages, loc_preds, resize)
    for res, exp in zip(result, expected):
        assert np.allclose(res["words"], exp["words"])


@pytest.mark.parametrize("size", [(64, 64), (64, 128), (128, 64)])
@pytest.mark.parametrize("symmetric_pad", [True, False])
@pytest.mark.parametrize("pad", [True, False])
def test_remove_padding_inverts_resize(size, symmetric_pad, pad):
    # On a 64 x 64 canvas a 40 x 100 page takes up 25 rows, leaving 39 rows of padding.
    pages = [np.zeros(shape, dtype=np.uint8) for shape in [(40, 100), (100, 40), (64, 128)]]
    resize = Resize(size, preserve_aspect_ratio=True, symmetric_pad=symmetric_pad, pad=pad)
    boxes = np.array([[0.125, 0.25, 0.75, 0.875]], dtype=np.float32)
    preds = []
    for page in pages:
        sample = resize(Sample(image=torch.from_numpy(page)[None], target=boxes))
        preds.append({"words": _attach_score(sample.target)})
    for pred in _remove_padding(pages, preds, resize):
        np.testing.assert_allclose(pred["words"], _attach_score(boxes), atol=1e-6)


def test_remove_padding_does_not_mutate_input():
    # Calling twice on the same predictions must not dilate the coordinates twice
    pages = [np.zeros((1200, 800, 3))]
    polygons = np.array([[[0.4, 0.4], [0.6, 0.4], [0.6, 0.5], [0.4, 0.5]]], dtype=np.float32)
    model_frame = polygons.copy()
    loc_preds = [{"words": polygons}]

    resize = Resize((64, 64), preserve_aspect_ratio=True, symmetric_pad=True)
    first = _remove_padding(pages, loc_preds, resize)
    # the caller's arrays are left untouched
    assert np.array_equal(loc_preds[0]["words"], model_frame)
    # and a second call over the same input yields the same result (idempotent)
    second = _remove_padding(pages, loc_preds, resize)
    assert np.allclose(first[0]["words"], second[0]["words"])
