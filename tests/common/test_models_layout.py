import numpy as np
import pytest

from doctr.models.layout.lw_detr.base import LWDETRPostProcessor


def test_lwdetr_postprocessor():
    postprocessor = LWDETRPostProcessor(
        num_classes=5,
        score_thresh=0.2,
        iou_thresh=0.5,
        topk=50,
        assume_straight_pages=True,
    )

    r_postprocessor = LWDETRPostProcessor(
        num_classes=5,
        score_thresh=0.2,
        iou_thresh=0.5,
        topk=50,
        assume_straight_pages=False,
    )

    # Input validation
    with pytest.raises(Exception):
        postprocessor(np.random.rand(2, 20, 5).astype(np.float32), np.random.rand(2, 20, 5).astype(np.float32))

    # Forward pass
    batch_size, num_queries = 2, 20
    logits = np.random.randn(batch_size, num_queries, 6).astype(np.float32)
    boxes = np.random.rand(batch_size, num_queries, 6).astype(np.float32)

    out = postprocessor(logits, boxes)
    r_out = r_postprocessor(logits, boxes)

    # Batch composition
    assert isinstance(out, list)
    assert len(out) == batch_size

    assert isinstance(r_out, list)
    assert len(r_out) == batch_size

    assert all(isinstance(sample, tuple) and len(sample) == 3 for sample in out)

    assert all(isinstance(sample, tuple) and len(sample) == 3 for sample in r_out)

    labels, bboxes, scores = out[0]
    r_labels, r_bboxes, r_scores = r_out[0]

    assert isinstance(labels, list)
    assert isinstance(scores, list)
    assert isinstance(bboxes, np.ndarray)

    # straight pages: (K, 4)
    assert bboxes.ndim == 2
    assert bboxes.shape[1] == 4

    # rotated pages: (K, 4, 2)
    assert isinstance(r_bboxes, np.ndarray)
    assert r_bboxes.ndim == 3
    assert r_bboxes.shape[2] == 2

    # Score / label validity
    assert all(isinstance(s, float) for s in scores)
    assert all(s >= 0 for s in scores)
    assert len(labels) == len(scores)


@pytest.mark.parametrize("assume_straight_pages", [True, False])
@pytest.mark.parametrize(
    "box, duplicate, num_kept",
    [
        # Boxes of the size of a page number
        [(0.5, 0.95, 0.02, 0.012), (0.5, 0.95, 0.021, 0.011), 1],  # IoU = 0.88
        [(0.5, 0.95, 0.016, 0.01), (0.501, 0.95, 0.016, 0.011), 1],  # IoU = 0.81
        [(0.5, 0.95, 0.02, 0.012), (0.515, 0.95, 0.02, 0.012), 2],  # IoU = 0.14
        # A paragraph
        [(0.5, 0.5, 0.6, 0.1), (0.5, 0.5, 0.61, 0.11), 1],  # IoU = 0.89
    ],
)
def test_lwdetr_postprocessor_small_boxes(assume_straight_pages, box, duplicate, num_kept):
    postprocessor = LWDETRPostProcessor(num_classes=1, assume_straight_pages=assume_straight_pages)
    logits = np.array([[[3.0], [2.0]]], dtype=np.float32)
    # (cx, cy, w, h, sin, cos)
    boxes = np.array([[(*box, 0, 1), (*duplicate, 0, 1)]], dtype=np.float32)

    labels, bboxes, scores = postprocessor(logits, boxes)[0]

    assert len(labels) == len(bboxes) == len(scores) == num_kept
