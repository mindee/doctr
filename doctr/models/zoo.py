# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from typing import Any

from ._utils import ConfidenceAggregation, _resolve_confidence_aggregation
from .detection.zoo import detection_predictor
from .formula.zoo import formula_predictor
from .kie_predictor import KIEPredictor
from .layout.zoo import layout_predictor
from .predictor import OCRPredictor
from .predictor._parallel import PageWorkerWarning
from .recognition.zoo import recognition_predictor
from .table_structure.zoo import table_predictor

__all__ = ["ocr_predictor", "kie_predictor", "PageWorkerWarning"]


def _predictor(
    det_arch: Any,
    reco_arch: Any,
    pretrained: bool,
    pretrained_backbone: bool = True,
    assume_straight_pages: bool = True,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    det_bs: int = 2,
    reco_bs: int = 128,
    detect_orientation: bool = False,
    straighten_pages: bool = False,
    detect_language: bool = False,
    detect_font_style: bool = False,
    detect_layout: bool = False,
    layout_arch: Any = "lw_detr_s",
    ignore_regions: list[str] | None = None,
    detect_tables: bool = False,
    table_arch: Any = "tablecenternet",
    detect_formulas: bool = False,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs,
) -> OCRPredictor:
    if confidence_aggregation is not None:
        # Fail before building the models
        _resolve_confidence_aggregation(confidence_aggregation)

    # Detection
    det_predictor = detection_predictor(
        det_arch,
        pretrained=pretrained,
        pretrained_backbone=pretrained_backbone,
        batch_size=det_bs,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
    )

    # Recognition
    reco_predictor = recognition_predictor(
        reco_arch,
        pretrained=pretrained,
        pretrained_backbone=pretrained_backbone,
        batch_size=reco_bs,
        confidence_aggregation=confidence_aggregation,
    )

    # Layout - required for table and formula recognition, so build it whenever one of them is requested
    layout_pred = (
        layout_predictor(
            layout_arch,
            pretrained=pretrained,
            assume_straight_pages=assume_straight_pages,
            preserve_aspect_ratio=preserve_aspect_ratio,
            symmetric_pad=symmetric_pad,
            batch_size=det_bs,
        )
        if (detect_layout or detect_tables or detect_formulas)
        else None
    )

    # Table structure - optional, applied on the cropped table regions found by the layout model
    table_pred = (
        table_predictor(
            table_arch,
            pretrained=pretrained,
            assume_straight_pages=assume_straight_pages,
            preserve_aspect_ratio=preserve_aspect_ratio,
            symmetric_pad=symmetric_pad,
            batch_size=det_bs,
        )
        if detect_tables
        else None
    )

    # Formula recognition - optional, applied on the cropped formula regions found by the layout model
    formula_pred = (
        formula_predictor(
            "formulanet",
            pretrained=pretrained,
            pretrained_backbone=pretrained_backbone,
        )
        if detect_formulas
        else None
    )

    return OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        detect_orientation=detect_orientation,
        straighten_pages=straighten_pages,
        detect_language=detect_language,
        detect_font_style=detect_font_style,
        layout_predictor=layout_pred,
        table_predictor=table_pred,
        formula_predictor=formula_pred,
        ignore_regions=ignore_regions,
        **kwargs,
    )


def ocr_predictor(
    det_arch: Any = "fast_base",
    reco_arch: Any = "crnn_vgg16_bn",
    pretrained: bool = False,
    pretrained_backbone: bool = True,
    assume_straight_pages: bool = True,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    export_as_straight_boxes: bool = False,
    detect_orientation: bool = False,
    straighten_pages: bool = False,
    detect_language: bool = False,
    detect_font_style: bool = False,
    detect_layout: bool = False,
    layout_arch: Any = "lw_detr_s",
    ignore_regions: list[str] | None = None,
    detect_tables: bool = False,
    table_arch: Any = "tablecenternet",
    detect_formulas: bool = False,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs: Any,
) -> OCRPredictor:
    """End-to-end OCR architecture using one model for localization, and another for text recognition.

    >>> import numpy as np
    >>> from doctr.models import ocr_predictor
    >>> model = ocr_predictor('db_resnet50', 'crnn_vgg16_bn', pretrained=True)
    >>> input_page = (255 * np.random.rand(600, 800, 3)).astype(np.uint8)
    >>> out = model([input_page])

    Args:
        det_arch: name of the detection architecture or the model itself to use
            (e.g. 'db_resnet50', 'db_mobilenet_v3_large')
        reco_arch: name of the recognition architecture or the model itself to use
            (e.g. 'crnn_vgg16_bn', 'sar_resnet31')
        pretrained: If True, returns a model pre-trained on our OCR dataset
        pretrained_backbone: If True, returns a model with a pretrained backbone
        assume_straight_pages: if True, speeds up the inference by assuming you only pass straight pages
            without rotated textual elements.
        preserve_aspect_ratio: If True, pad the input document image to preserve the aspect ratio before
            running the detection model on it.
        symmetric_pad: if True, pad the image symmetrically instead of padding at the bottom-right.
        export_as_straight_boxes: when assume_straight_pages is set to False, export final predictions
            (potentially rotated) as straight bounding boxes.
        detect_orientation: if True, the estimated general page orientation will be added to the predictions for each
            page. Doing so will slightly deteriorate the overall latency.
        straighten_pages: if True, estimates the page general orientation
            based on the segmentation map median line orientation.
            Then, rotates page before passing it again to the deep learning detection module.
            Doing so will improve performances for documents with page-uniform rotations.
        detect_language: if True, the language prediction will be added to the predictions for each
            page. Doing so will slightly deteriorate the overall latency.
        detect_font_style: if True, the font style of each word (bold, italic, underline, strikethrough, colors, font
            category, handwriting and closest font family) is classified and added to the predictions. Doing so will
            slightly deteriorate the overall latency.
        detect_layout: if True, a layout detection model is run on each page and the detected regions are attached
            to each page.
            Doing so will slightly deteriorate the overall latency.
        layout_arch: name of the layout architecture or the model itself to use.
        ignore_regions: optional list of layout class names to ignore during detection/recognition. If provided, the
            layout model will be used to locate the regions of the specified classes, and these regions will
            be masked out (filled with black) before passing the pages to the detection/recognition modules.
        detect_tables: if True, table regions found by the layout model are cropped and passed to a table
            structure model. Words falling inside a detected table are regrouped into a structured table
            (accessible via `page.tables`) and removed from the regular text output. This enables the layout
            model and slightly deteriorates the overall latency.
        table_arch: name of the table structure architecture or the model itself to use (e.g. 'tablecenternet',
            'lynxtsr'), with `detect_tables`
        detect_formulas: if True, formula regions found by the layout model are masked out of the text detection,
            cropped and read as LaTeX by a formula recognition model (accessible via `page.formulas`, and exported as
            display math, e.g. `$$...$$` in Markdown). This enables the layout model and deteriorates the overall
            latency.
        confidence_aggregation: aggregation method of the character probabilities of the recognition model into the
            word confidence: "mean", "min", "max", "median", "geometric_mean", "harmonic_mean" or a Python callable
            taking the 1D array of probabilities and returning a float. If None (default), the method of the
            recognition model is kept ("min" for CRNN, VIPTR, SAR and MASTER, "mean" for ViTSTR and PARSeq).
            A recognition model instance passed as `reco_arch` is modified.
        kwargs: keyword args of `OCRPredictor` (e.g. `page_chunk_size`, the maximum number of pages of a lazy
            page source processed at once)

    Returns:
        OCR predictor
    """
    return _predictor(
        det_arch,
        reco_arch,
        pretrained,
        pretrained_backbone=pretrained_backbone,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        export_as_straight_boxes=export_as_straight_boxes,
        detect_orientation=detect_orientation,
        straighten_pages=straighten_pages,
        detect_language=detect_language,
        detect_font_style=detect_font_style,
        detect_layout=detect_layout,
        layout_arch=layout_arch,
        detect_tables=detect_tables,
        table_arch=table_arch,
        detect_formulas=detect_formulas,
        ignore_regions=ignore_regions,
        confidence_aggregation=confidence_aggregation,
        **kwargs,
    )


def _kie_predictor(
    det_arch: Any,
    reco_arch: Any,
    pretrained: bool,
    pretrained_backbone: bool = True,
    assume_straight_pages: bool = True,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    det_bs: int = 2,
    reco_bs: int = 128,
    detect_orientation: bool = False,
    straighten_pages: bool = False,
    detect_language: bool = False,
    detect_font_style: bool = False,
    detect_layout: bool = False,
    layout_arch: Any = "lw_detr_s",
    ignore_regions: list[str] | None = None,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs,
) -> KIEPredictor:
    if confidence_aggregation is not None:
        # Fail before building the models
        _resolve_confidence_aggregation(confidence_aggregation)

    # Detection
    det_predictor = detection_predictor(
        det_arch,
        pretrained=pretrained,
        pretrained_backbone=pretrained_backbone,
        batch_size=det_bs,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
    )

    # Recognition
    reco_predictor = recognition_predictor(
        reco_arch,
        pretrained=pretrained,
        pretrained_backbone=pretrained_backbone,
        batch_size=reco_bs,
        confidence_aggregation=confidence_aggregation,
    )

    # Layout - optional
    layout_pred = (
        layout_predictor(
            layout_arch,
            pretrained=pretrained,
            assume_straight_pages=assume_straight_pages,
            preserve_aspect_ratio=preserve_aspect_ratio,
            symmetric_pad=symmetric_pad,
            batch_size=det_bs,
        )
        if detect_layout
        else None
    )

    return KIEPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        detect_orientation=detect_orientation,
        straighten_pages=straighten_pages,
        detect_language=detect_language,
        detect_font_style=detect_font_style,
        layout_predictor=layout_pred,
        ignore_regions=ignore_regions,
        **kwargs,
    )


def kie_predictor(
    det_arch: Any = "fast_base",
    reco_arch: Any = "crnn_vgg16_bn",
    pretrained: bool = False,
    pretrained_backbone: bool = True,
    assume_straight_pages: bool = True,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    export_as_straight_boxes: bool = False,
    detect_orientation: bool = False,
    straighten_pages: bool = False,
    detect_language: bool = False,
    detect_font_style: bool = False,
    detect_layout: bool = False,
    layout_arch: Any = "lw_detr_s",
    ignore_regions: list[str] | None = None,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs: Any,
) -> KIEPredictor:
    """End-to-end KIE architecture using one model for localization, and another for text recognition.

    >>> import numpy as np
    >>> from doctr.models import kie_predictor
    >>> model = kie_predictor('db_resnet50', 'crnn_vgg16_bn', pretrained=True)
    >>> input_page = (255 * np.random.rand(600, 800, 3)).astype(np.uint8)
    >>> out = model([input_page])

    Args:
        det_arch: name of the detection architecture or the model itself to use
            (e.g. 'db_resnet50', 'db_mobilenet_v3_large')
        reco_arch: name of the recognition architecture or the model itself to use
            (e.g. 'crnn_vgg16_bn', 'sar_resnet31')
        pretrained: If True, returns a model pre-trained on our OCR dataset
        pretrained_backbone: If True, returns a model with a pretrained backbone
        assume_straight_pages: if True, speeds up the inference by assuming you only pass straight pages
            without rotated textual elements.
        preserve_aspect_ratio: If True, pad the input document image to preserve the aspect ratio before
            running the detection model on it.
        symmetric_pad: if True, pad the image symmetrically instead of padding at the bottom-right.
        export_as_straight_boxes: when assume_straight_pages is set to False, export final predictions
            (potentially rotated) as straight bounding boxes.
        detect_orientation: if True, the estimated general page orientation will be added to the predictions for each
            page. Doing so will slightly deteriorate the overall latency.
        straighten_pages: if True, estimates the page general orientation
            based on the segmentation map median line orientation.
            Then, rotates page before passing it again to the deep learning detection module.
            Doing so will improve performances for documents with page-uniform rotations.
        detect_language: if True, the language prediction will be added to the predictions for each
            page. Doing so will slightly deteriorate the overall latency.
        detect_font_style: if True, the font style of each word (bold, italic, underline, strikethrough, colors, font
            category, handwriting and closest font family) is classified and added to the predictions. Doing so will
            slightly deteriorate the overall latency.
        detect_layout: if True, a layout detection model is run on each page and the detected regions are attached
            to each page.
            Doing so will slightly deteriorate the overall latency.
        layout_arch: name of the layout architecture or the model itself to use.
        ignore_regions: optional list of layout class names to ignore during detection/recognition. If provided, the
            layout model will be used to locate the regions of the specified classes, and these regions will
            be masked out (filled with black) before passing the pages to the detection/recognition modules.
        confidence_aggregation: aggregation method of the character probabilities of the recognition model into the
            word confidence: "mean", "min", "max", "median", "geometric_mean", "harmonic_mean" or a Python callable
            taking the 1D array of probabilities and returning a float. If None (default), the method of the
            recognition model is kept ("min" for CRNN, VIPTR, SAR and MASTER, "mean" for ViTSTR and PARSeq).
            A recognition model instance passed as `reco_arch` is modified.
        kwargs: keyword args of `OCRPredictor` (e.g. `page_chunk_size`, the maximum number of pages of a lazy
            page source processed at once)

    Returns:
        KIE predictor
    """
    return _kie_predictor(
        det_arch,
        reco_arch,
        pretrained,
        pretrained_backbone=pretrained_backbone,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        export_as_straight_boxes=export_as_straight_boxes,
        detect_orientation=detect_orientation,
        straighten_pages=straighten_pages,
        detect_language=detect_language,
        detect_font_style=detect_font_style,
        detect_layout=detect_layout,
        layout_arch=layout_arch,
        ignore_regions=ignore_regions,
        confidence_aggregation=confidence_aggregation,
        **kwargs,
    )
