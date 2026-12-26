# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


import numpy as np

from doctr.transforms import Resize

__all__ = ["_remove_padding"]


def _remove_padding(
    pages: list[np.ndarray],
    loc_preds: list[dict[str, np.ndarray]],
    resize: Resize,
) -> list[dict[str, np.ndarray]]:
    """Map canvas-relative localization predictions back to page-relative coordinates.

    Args:
        pages: list of pages
        loc_preds: per-page predictions, straight boxes (N, 4) or polygons (N, 4, 2), optionally with a score
            in the fifth column or point
        resize: the resize transform used to prepare the pages

    Returns:
        the localization predictions without padding
    """
    if not resize.preserve_aspect_ratio or not resize.pad:
        return loc_preds

    rectified_preds = []
    h, w = resize.size
    for page, page_preds in zip(pages, loc_preds):
        # Use the same integer size and offsets as the preprocessor, including on rectangular canvases.
        (height, width), (left, _, top, _) = resize._size_and_padding(*page.shape[:2])
        rectified_page_preds = {}
        for key, pred in page_preds.items():
            boxes = pred.copy()
            # View the two or four corners as (x, y) pairs, leaving any score untouched.
            corners = boxes[:, :4].reshape(-1, 2, 2) if boxes.ndim == 2 else boxes[:, :4]
            corners[:] = (corners * (w, h) - (left, top)) / (width, height)
            np.clip(corners, 0, 1, out=corners)
            rectified_page_preds[key] = boxes
        rectified_preds.append(rectified_page_preds)
    return rectified_preds
