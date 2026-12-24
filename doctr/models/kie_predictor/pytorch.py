# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from doctr.io.elements import Document, KIEDocument
from doctr.models._utils import get_language, invert_data_structure
from doctr.models.detection.predictor import DetectionPredictor
from doctr.models.layout.predictor import LayoutPredictor
from doctr.models.recognition.predictor import RecognitionPredictor
from doctr.utils.geometry import detach_scores

from .base import _KIEPredictor

__all__ = ["KIEPredictor"]


class KIEPredictor(nn.Module, _KIEPredictor):
    """Implements an object able to localize and identify text elements in a set of documents

    Args:
        det_predictor: detection module
        reco_predictor: recognition module
        assume_straight_pages: if True, speeds up the inference by assuming you only pass straight pages
            without rotated textual elements.
        straighten_pages: if True, estimates the page general orientation based on the median line orientation.
            Then, rotates page before passing it to the deep learning modules. The final predictions will be remapped
            accordingly. Doing so will improve performances for documents with page-uniform rotations.
        detect_orientation: if True, the estimated general page orientation will be added to the predictions for each
            page. Doing so will slightly deteriorate the overall latency.
        detect_language: if True, the language prediction will be added to the predictions for each
            page. Doing so will slightly deteriorate the overall latency.
        detect_font_style: if True, the font style of each word (bold, italic, underline, strikethrough, colors, font
            category, handwriting and closest font family) is classified and added to the predictions. Doing so will
            slightly deteriorate the overall latency.
        preserve_original_coords: if True and straighten_pages is True, bounding boxes are mapped back to the
            original page coordinates. Useful for redaction and annotation.
        layout_predictor: optional layout detection module
        page_chunk_size: maximum pages per chunk (32 by default) for lazy page sources, iterators, :meth:`stream`
            and calls with page workers. By default, a direct call processes lists and tuples in one pass.
        **kwargs: keyword args of `DocumentBuilder`
    """

    def __init__(
        self,
        det_predictor: DetectionPredictor,
        reco_predictor: RecognitionPredictor,
        assume_straight_pages: bool = True,
        straighten_pages: bool = False,
        preserve_aspect_ratio: bool = True,
        symmetric_pad: bool = True,
        detect_orientation: bool = False,
        detect_language: bool = False,
        detect_font_style: bool = False,
        preserve_original_coords: bool = False,
        layout_predictor: LayoutPredictor | None = None,
        **kwargs: Any,
    ) -> None:
        nn.Module.__init__(self)
        self.det_predictor = det_predictor.eval()
        self.reco_predictor = reco_predictor.eval()
        _KIEPredictor.__init__(
            self,
            assume_straight_pages,
            straighten_pages,
            preserve_aspect_ratio,
            symmetric_pad,
            detect_orientation,
            preserve_original_coords=preserve_original_coords,
            detect_font_style=detect_font_style,
            **kwargs,
        )
        self.detect_orientation = detect_orientation
        self.detect_language = detect_language
        self.layout_predictor = layout_predictor.eval() if layout_predictor is not None else None

    @torch.inference_mode()
    def forward(
        self,
        pages: Sequence[np.ndarray] | Iterable[np.ndarray],
        *,
        workers: int = 0,
        **kwargs: Any,
    ) -> Document:
        """Predict on a document

        Args:
            pages: a list of pages (numpy arrays of shape H x W x C), a lazy page source
                (cf. `DocumentFile.from_pdf(..., lazy=True)`) or any iterable of pages
            workers: maximum number of CPU processes for page preparation and postprocessing (experimental).
                The models stay in the calling process. Values 0 (default) and 1 start no workers.
                For nonempty inputs of known size, docTR warns if there are fewer chunks than requested workers.
                A single known chunk runs locally.
                With two or more workers, even lists are split into chunks, which can change recognition batches.
            **kwargs: keyword arguments forwarded to the sub-predictors, and `on_error` for lazy page sources
                (cf. :meth:`stream`): "skip" leaves out the pages that cannot be read instead of raising an error

        Returns:
            the predicted document
        """
        return self._run(pages, workers=workers, **kwargs)

    @torch.inference_mode()
    def _predict_pages(
        self,
        pages: list[np.ndarray],
        **kwargs: Any,
    ) -> Document:
        if len(pages) == 0:
            return KIEDocument(pages=[])

        # Dimension check
        if any(page.ndim != 3 for page in pages):
            raise ValueError("incorrect input shape: all pages are expected to be multi-channel 2D images.")

        origin_page_shapes = [page.shape[:2] for page in pages]

        if not self.straighten_pages:
            # Detect layout regions on the pages
            regions = self.layout_predictor(pages, **kwargs) if self.layout_predictor is not None else None
            det_pages = self._mask_regions(pages, regions)
        else:
            det_pages = pages

        # Localize text elements (segmentation maps are only materialized when actually consumed)
        if self.detect_orientation or self.straighten_pages:
            loc_preds, out_maps = self.det_predictor(det_pages, return_maps=True, **kwargs)
            bin_thresh = kwargs.get("bin_thresh", getattr(self.det_predictor.model.postprocessor, "bin_thresh", 0.3))
            seg_maps = [
                ((np.expand_dims(np.amax(out_map, axis=-1), axis=-1) > bin_thresh).astype(np.uint8) * 255)
                for out_map in out_maps
            ]
        else:
            loc_preds = self.det_predictor(det_pages, **kwargs)

        # Detect document rotation and rotate pages
        if self.detect_orientation:
            general_pages_orientations, origin_pages_orientations = self._get_orientations(pages, seg_maps)
            orientations = [
                {"value": orientation_page, "confidence": None} for orientation_page in origin_pages_orientations
            ]
        else:
            orientations = None
            general_pages_orientations = None
            origin_pages_orientations = None
        if self.straighten_pages:
            _orig_shapes = origin_page_shapes
            _orig_pages = list(pages)
            pages, m_invs = self._straighten_pages(
                pages, seg_maps, general_pages_orientations, origin_pages_orientations
            )
            # update page shapes after straightening
            origin_page_shapes = [page.shape[:2] for page in pages]
            _straight_shapes = origin_page_shapes

            # Detect layout regions on the pages
            regions = self.layout_predictor(pages, **kwargs) if self.layout_predictor is not None else None
            det_pages = self._mask_regions(pages, regions)

            # Forward again to get predictions on straight pages
            loc_preds = self._detect_straightened(loc_preds, _orig_pages, pages, det_pages, **kwargs)

        dict_loc_preds: dict[str, list[np.ndarray]] = invert_data_structure(loc_preds)

        # Detach objectness scores from loc_preds
        objectness_scores = {}
        for class_name, det_preds in dict_loc_preds.items():
            _loc_preds, _scores = detach_scores(det_preds)
            dict_loc_preds[class_name] = _loc_preds
            objectness_scores[class_name] = _scores

        # Apply hooks to loc_preds if any, before the crops are extracted so that the hooked boxes are read
        if self.hooks:
            # Pass a copy, so that a hook modifying its input in place does not alter the reference
            hooked_preds: Any = {class_name: list(preds) for class_name, preds in dict_loc_preds.items()}
            for hook in self.hooks:
                hooked_preds = hook(hooked_preds)
            if not isinstance(hooked_preds, dict) or set(hooked_preds) != set(dict_loc_preds):
                raise ValueError(
                    "hooks of the KIE predictor must return a dict with the same classes as their input: "
                    f"{sorted(dict_loc_preds)}"
                )
            for class_name in dict_loc_preds.keys():
                dict_loc_preds[class_name], objectness_scores[class_name] = self._align_hook_output(
                    dict_loc_preds[class_name], hooked_preds[class_name], objectness_scores[class_name]
                )

        # Crop images
        crops = {}
        for class_name in dict_loc_preds.keys():
            crops[class_name], dict_loc_preds[class_name], objectness_scores[class_name] = self._prepare_crops(
                pages,
                dict_loc_preds[class_name],
                objectness_scores[class_name],
                assume_straight_pages=self.assume_straight_pages,
                assume_horizontal=self._page_orientation_disabled,
            )

        # The word boxes before rectification, from which the font style crops are extracted
        crop_loc_preds = dict(dict_loc_preds)
        orientation_idxs: dict[str, Any] = dict.fromkeys(dict_loc_preds)
        # Rectify crop orientation
        crop_orientations: Any = {}
        if not self.assume_straight_pages:
            for class_name in dict_loc_preds.keys():
                (
                    crops[class_name],
                    dict_loc_preds[class_name],
                    word_orientations,
                    orientation_idxs[class_name],
                ) = self._rectify_crops(crops[class_name], dict_loc_preds[class_name])
                crop_orientations[class_name] = [
                    {"value": orientation[0], "confidence": orientation[1]} for orientation in word_orientations
                ]

        # Identify character sequences
        word_preds = {
            k: self.reco_predictor([crop for page_crops in crop_value for crop in page_crops], **kwargs)
            for k, crop_value in crops.items()
        }
        if not crop_orientations:
            crop_orientations = {k: [{"value": 0, "confidence": None} for _ in word_preds[k]] for k in word_preds}

        boxes: dict = {}
        text_preds: dict = {}
        word_crop_orientations: dict = {}
        for class_name in dict_loc_preds.keys():
            boxes[class_name], text_preds[class_name], word_crop_orientations[class_name] = self._process_predictions(
                dict_loc_preds[class_name], word_preds[class_name], crop_orientations[class_name]
            )

        boxes_per_page: list[dict] = invert_data_structure(boxes)
        objectness_scores_per_page: list[dict] = invert_data_structure(objectness_scores)
        text_preds_per_page: list[dict] = invert_data_structure(text_preds)
        crop_orientations_per_page: list[dict] = invert_data_structure(word_crop_orientations)
        # Classify the font style of the (rectified) crops of each class
        font_styles_per_page: list[dict] | None = None
        if self.font_style_predictor is not None:
            font_styles: dict[str, list[Any]] = {
                class_name: self._predict_font_styles(pages, crop_loc_preds[class_name], orientation_idxs[class_name])
                or []
                for class_name in crops
            }
            font_styles_per_page = invert_data_structure(font_styles) or None

        if self.detect_language:
            languages = [get_language(self.get_text(text_pred)) for text_pred in text_preds_per_page]
            languages_dict = [{"value": lang[0], "confidence": lang[1]} for lang in languages]
        else:
            languages_dict = None

        out = self.doc_builder(
            pages,
            boxes_per_page,
            objectness_scores_per_page,
            text_preds_per_page,
            origin_page_shapes,
            crop_orientations_per_page,
            orientations,
            languages_dict,
            regions,
            font_styles=font_styles_per_page,
        )

        # manipulate the already built Document to restore the original pages / shapes and geometries
        if self.straighten_pages and self.preserve_original_coords:
            out = self._remap_to_original_coords(out, _orig_shapes, _straight_shapes, m_invs, _orig_pages)
        return out

    @staticmethod
    def get_text(text_pred: dict) -> str:
        text = []
        for value in text_pred.values():
            text += [item[0] for item in value]

        return " ".join(text)
