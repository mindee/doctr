# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from typing import Any

from doctr.models.utils import _CompiledModule

from .. import table_structure
from ..preprocessor import PreProcessor
from .lynxtsr import LynxTSR
from .predictor import TablePredictor

__all__ = ["table_predictor"]

ARCHS: list[str] = ["tablecenternet", "lynxtsr"]


def _predictor(arch: Any, pretrained: bool, assume_straight_pages: bool = False, **kwargs: Any) -> TablePredictor:
    if isinstance(arch, str):
        if arch not in ARCHS:
            raise ValueError(f"unknown architecture '{arch}'")
        # Each architecture has its own default: only forward the value when it is given
        backbone_kwargs = {k: v for k, v in kwargs.items() if k == "pretrained_backbone"}
        _model = table_structure.__dict__[arch](
            pretrained=pretrained, assume_straight_pages=assume_straight_pages, **backbone_kwargs
        )
    else:
        allowed_archs = [table_structure.TableCenterNet, table_structure.LynxTSR, _CompiledModule]
        if not isinstance(arch, tuple(allowed_archs)):
            raise ValueError(f"unknown architecture: {type(arch)}")
        _model = arch
        _model.assume_straight_pages = assume_straight_pages
        _model.postprocessor.assume_straight_pages = assume_straight_pages

    kwargs.pop("pretrained_backbone", None)
    kwargs["mean"] = kwargs.get("mean", _model.cfg["mean"])
    kwargs["std"] = kwargs.get("std", _model.cfg["std"])
    kwargs["batch_size"] = kwargs.get("batch_size", 2)
    kwargs.setdefault("preserve_aspect_ratio", True)
    kwargs.setdefault("symmetric_pad", True)
    if isinstance(getattr(_model, "_orig_mod", _model), LynxTSR):
        # LynxTSR reads its table at the top left of the canvas, with its aspect ratio
        kwargs.update(preserve_aspect_ratio=True, symmetric_pad=False)
    chunk_size = kwargs.pop("chunk_size", 32)
    pre_processor = PreProcessor(_model.cfg["input_shape"][1:], **kwargs)
    predictor = TablePredictor(
        pre_processor,
        _model,
        chunk_size=chunk_size,
    )
    return predictor


def table_predictor(
    arch: Any = "tablecenternet",
    pretrained: bool = False,
    assume_straight_pages: bool = False,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    batch_size: int = 2,
    **kwargs: Any,
) -> TablePredictor:
    """Table structure recognition architecture.

    >>> import numpy as np
    >>> from doctr.models import table_predictor
    >>> model = table_predictor(arch='tablecenternet', pretrained=True)
    >>> input_page = (255 * np.random.rand(600, 800, 3)).astype(np.uint8)
    >>> out = model([input_page])

    Args:
        arch: name of the architecture or model itself to use (e.g. 'tablecenternet')
        pretrained: If True, returns a model pre-trained on a table structure recognition dataset
        assume_straight_pages: if True, fit straight boxes to the detected cells
        preserve_aspect_ratio: if True, pad the input document image to preserve the aspect ratio before
            running the model on it
        symmetric_pad: if True, pad the image symmetrically instead of padding at the bottom-right (LynxTSR always
            reads its table at the top left)
        batch_size: number of samples the model processes in parallel
        chunk_size: maximum number of table images decoded and processed at once (32 by default): longer inputs and
            lazy page sources (cf. `DocumentFile.from_images(..., lazy=True)`) are processed chunk by chunk
        **kwargs: optional keyword arguments passed to the architecture

    Returns:
        Table structure recognition predictor
    """
    return _predictor(
        arch=arch,
        pretrained=pretrained,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        batch_size=batch_size,
        **kwargs,
    )
