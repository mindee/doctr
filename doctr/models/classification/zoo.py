# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from typing import Any

from torch import nn

from doctr.models.utils import _CompiledModule

from .. import classification
from ..preprocessor import PreProcessor
from .predictor import FontStylePredictor, OrientationPredictor

__all__ = ["crop_orientation_predictor", "page_orientation_predictor", "font_style_predictor"]

ARCHS: list[str] = [
    "magc_resnet31",
    "mobilenet_v3_small",
    "mobilenet_v3_small_r",
    "mobilenet_v3_large",
    "mobilenet_v3_large_r",
    "resnet18",
    "resnet31",
    "resnet34",
    "resnet50",
    "resnet34_wide",
    "textnet_tiny",
    "textnet_small",
    "textnet_base",
    "vgg16_bn_r",
    "vit_s",
    "vit_b",
    "vip_tiny",
    "vip_base",
    "vit_det_s",
    "vit_det_m",
    "starnet_s3",
    "hgnetv2_b4",
    "pplcnet_x1_0",
]

ORIENTATION_ARCHS: list[str] = ["mobilenet_v3_small_crop_orientation", "mobilenet_v3_small_page_orientation"]

FONT_STYLE_ARCHS: list[str] = ["mobilenet_v3_small_font_style"]


def _orientation_predictor(
    arch: Any, pretrained: bool, model_type: str, disabled: bool = False, **kwargs: Any
) -> OrientationPredictor:
    if disabled:
        # Case where the orientation predictor is disabled
        return OrientationPredictor(None, None, chunk_size=kwargs.get("chunk_size", 32))

    if isinstance(arch, str):
        if arch not in ORIENTATION_ARCHS:
            raise ValueError(f"unknown architecture '{arch}'")

        # Load directly classifier from backbone
        _model = classification.__dict__[arch](pretrained=pretrained)
    else:
        # Adding the type for torch compiled models to the allowed architectures
        allowed_archs = [classification.MobileNetV3, _CompiledModule]

        if not isinstance(arch, tuple(allowed_archs)):
            raise ValueError(f"unknown architecture: {type(arch)}")
        _model = arch

    kwargs["mean"] = kwargs.get("mean", _model.cfg["mean"])
    kwargs["std"] = kwargs.get("std", _model.cfg["std"])
    kwargs["batch_size"] = kwargs.get("batch_size", 128 if model_type == "crop" else 4)
    # Crops are much smaller than pages: many more of them fit in memory at once
    chunk_size = kwargs.pop("chunk_size", 1024 if model_type == "crop" else 32)
    input_shape = _model.cfg["input_shape"][1:]
    predictor = OrientationPredictor(
        PreProcessor(input_shape, preserve_aspect_ratio=True, symmetric_pad=True, **kwargs),
        _model,
        chunk_size=chunk_size,
    )
    return predictor


def crop_orientation_predictor(
    arch: Any = "mobilenet_v3_small_crop_orientation", pretrained: bool = False, batch_size: int = 128, **kwargs: Any
) -> OrientationPredictor:
    """Crop orientation classification architecture.

    >>> import numpy as np
    >>> from doctr.models import crop_orientation_predictor
    >>> model = crop_orientation_predictor(arch='mobilenet_v3_small_crop_orientation', pretrained=True)
    >>> input_crop = (255 * np.random.rand(256, 256, 3)).astype(np.uint8)
    >>> out = model([input_crop])

    Args:
        arch: name of the architecture to use (e.g. 'mobilenet_v3_small_crop_orientation')
        pretrained: If True, returns a model pre-trained on our recognition crops dataset
        batch_size: number of samples the model processes in parallel
        chunk_size: maximum number of crops decoded and processed at once (1024 by default): longer inputs and
            lazy page sources (cf. `DocumentFile.from_images(..., lazy=True)`) are processed chunk by chunk
        **kwargs: keyword arguments to be passed to the OrientationPredictor

    Returns:
        OrientationPredictor
    """
    return _orientation_predictor(arch=arch, pretrained=pretrained, batch_size=batch_size, model_type="crop", **kwargs)


def page_orientation_predictor(
    arch: Any = "mobilenet_v3_small_page_orientation", pretrained: bool = False, batch_size: int = 4, **kwargs: Any
) -> OrientationPredictor:
    """Page orientation classification architecture.

    >>> import numpy as np
    >>> from doctr.models import page_orientation_predictor
    >>> model = page_orientation_predictor(arch='mobilenet_v3_small_page_orientation', pretrained=True)
    >>> input_page = (255 * np.random.rand(512, 512, 3)).astype(np.uint8)
    >>> out = model([input_page])

    Args:
        arch: name of the architecture to use (e.g. 'mobilenet_v3_small_page_orientation')
        pretrained: If True, returns a model pre-trained on our recognition crops dataset
        batch_size: number of samples the model processes in parallel
        chunk_size: maximum number of pages decoded and processed at once (32 by default): longer inputs and
            lazy page sources (cf. `DocumentFile.from_images(..., lazy=True)`) are processed chunk by chunk
        **kwargs: keyword arguments to be passed to the OrientationPredictor

    Returns:
        OrientationPredictor
    """
    return _orientation_predictor(arch=arch, pretrained=pretrained, batch_size=batch_size, model_type="page", **kwargs)


def font_style_predictor(
    arch: Any = "mobilenet_v3_small_font_style", pretrained: bool = False, batch_size: int = 128, **kwargs: Any
) -> FontStylePredictor:
    """Font style classification of word crops: bold, italic, underline, strikethrough, text and highlight colors,
    handwriting, font category and closest font family.

    >>> import numpy as np
    >>> from doctr.models import font_style_predictor
    >>> model = font_style_predictor(arch='mobilenet_v3_small_font_style', pretrained=True)
    >>> input_crop = (255 * np.random.rand(32, 128, 3)).astype(np.uint8)
    >>> out = model([input_crop])

    Args:
        arch: name of the architecture to use (e.g. 'mobilenet_v3_small_font_style'), or a classification model
            whose `cfg["classes"]` maps each style attribute to its classes (e.g. trained with
            `references/classification/train_font_style.py`)
        pretrained: If True, returns a model pre-trained on our font style dataset
        batch_size: number of samples the model processes in parallel
        chunk_size: maximum number of crops decoded and processed at once (1024 by default): longer inputs are
            processed chunk by chunk
        margin: margin added by the OCR predictor on each side of a word box to crop it for this model, relative to
            the short side of the box (by default, the `crop_margin` of the model configuration)
        **kwargs: keyword arguments to be passed to the FontStylePredictor

    Returns:
        FontStylePredictor
    """
    if isinstance(arch, str):
        if arch not in FONT_STYLE_ARCHS:
            raise ValueError(f"unknown architecture '{arch}'")
        _model = classification.__dict__[arch](pretrained=pretrained)
    else:
        if not isinstance(arch, (nn.Module, _CompiledModule)):
            raise ValueError(f"unknown architecture: {type(arch)}")
        _model = arch

    kwargs["mean"] = kwargs.get("mean", _model.cfg["mean"])
    kwargs["std"] = kwargs.get("std", _model.cfg["std"])
    chunk_size = kwargs.pop("chunk_size", 1024)
    # The margin around the word boxes the model was trained with
    margin = kwargs.pop("margin", _model.cfg.get("crop_margin", 0.0))
    input_shape = _model.cfg["input_shape"][1:]
    return FontStylePredictor(
        PreProcessor(input_shape, batch_size=batch_size, preserve_aspect_ratio=True, symmetric_pad=True, **kwargs),
        _model,
        chunk_size=chunk_size,
        margin=margin,
    )
