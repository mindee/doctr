# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


from collections.abc import Callable
from typing import Any

import torch

from doctr.models import kie_predictor, ocr_predictor

from .schemas import DetectionIn, KIEIn, OCRIn, RecognitionIn


def _move_to_device(predictor: Callable) -> Callable:
    """Move the predictor to the desired device

    Args:
        predictor: the predictor to move

    Returns:
        Callable: the predictor moved to the desired device
    """
    return predictor.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def _set_thresholds(predictor: Any, bin_thresh: float | None, box_thresh: float | None) -> None:
    """Override the post-processing thresholds of the detection model

    Args:
        predictor: the predictor to update
        bin_thresh: the binarization threshold of the segmentation map (None to keep the value of the architecture)
        box_thresh: the minimal objectness score of a box (None to keep the value of the architecture)
    """
    postprocessor = predictor.det_predictor.model.postprocessor
    if bin_thresh is not None:
        postprocessor.bin_thresh = bin_thresh
    if box_thresh is not None:
        postprocessor.box_thresh = box_thresh


def init_predictor(request: KIEIn | OCRIn | RecognitionIn | DetectionIn) -> Callable:
    """Initialize the predictor based on the request

    Args:
        request: input request

    Returns:
        Callable: the predictor
    """
    params = request.model_dump()
    bin_thresh = params.pop("bin_thresh", None)
    box_thresh = params.pop("box_thresh", None)
    if isinstance(request, (OCRIn, RecognitionIn, DetectionIn)):
        predictor = ocr_predictor(pretrained=True, **params)
        _set_thresholds(predictor, bin_thresh, box_thresh)
        if isinstance(request, DetectionIn):
            return _move_to_device(predictor.det_predictor)
        elif isinstance(request, RecognitionIn):
            return _move_to_device(predictor.reco_predictor)
        return _move_to_device(predictor)
    elif isinstance(request, KIEIn):
        predictor = kie_predictor(pretrained=True, **params)
        _set_thresholds(predictor, bin_thresh, box_thresh)
        return _move_to_device(predictor)
