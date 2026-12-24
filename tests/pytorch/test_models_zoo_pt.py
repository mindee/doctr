import json
import logging
import multiprocessing as mp
import os
import pickle
import sys
import threading
import time
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest
import torch
from langdetect import DetectorFactory
from torch import nn
from torchvision.transforms import v2

from doctr import models
from doctr.file_utils import CLASS_NAME
from doctr.io import (
    ConcatSource,
    Document,
    DocumentFile,
    FigureEncoder,
    ImageSource,
    PageDecodeError,
    crop_layout_region,
)
from doctr.io.elements import KIEDocument, KIEPage, LayoutElement, Page, Table
from doctr.models import detection, layout, recognition
from doctr.models.classification import mobilenet_v3_small_crop_orientation, mobilenet_v3_small_page_orientation
from doctr.models.classification.zoo import crop_orientation_predictor, page_orientation_predictor
from doctr.models.detection.predictor import DetectionPredictor
from doctr.models.detection.zoo import detection_predictor
from doctr.models.kie_predictor import KIEPredictor
from doctr.models.layout.predictor import LayoutPredictor
from doctr.models.layout.zoo import layout_predictor
from doctr.models.predictor import OCRPredictor, _parallel
from doctr.models.preprocessor import PreProcessor
from doctr.models.recognition.crnn.pytorch import CTCPostProcessor
from doctr.models.recognition.predictor import RecognitionPredictor
from doctr.models.recognition.zoo import recognition_predictor
from doctr.models.table_structure import LynxTSR, TableCenterNet
from doctr.models.table_structure.predictor import TablePredictor
from doctr.models.table_structure.zoo import table_predictor


# Create a dummy callback
class _DummyCallback:
    def __call__(self, loc_preds):
        return loc_preds


@pytest.mark.parametrize(
    "assume_straight_pages, straighten_pages, disable_page_orientation, disable_crop_orientation",
    [
        [True, False, False, False],
        [False, False, True, True],
        [True, True, False, False],
        [False, True, True, True],
        [True, False, True, False],
    ],
)
def test_ocrpredictor(
    mock_pdf, mock_vocab, assume_straight_pages, straighten_pages, disable_page_orientation, disable_crop_orientation
):
    det_bsize = 4
    det_predictor = DetectionPredictor(
        PreProcessor(output_size=(512, 512), batch_size=det_bsize),
        detection.db_mobilenet_v3_large(
            pretrained=False,
            pretrained_backbone=False,
            assume_straight_pages=assume_straight_pages,
        ),
    )

    assert not det_predictor.model.training

    reco_bsize = 32
    reco_predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=reco_bsize, preserve_aspect_ratio=True),
        recognition.crnn_vgg16_bn(pretrained=False, pretrained_backbone=False, vocab=mock_vocab),
    )

    assert not reco_predictor.model.training

    doc = DocumentFile.from_pdf(mock_pdf)

    predictor = OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=assume_straight_pages,
        straighten_pages=straighten_pages,
        detect_orientation=True,
        detect_language=True,
        resolve_blocks=True,
        resolve_lines=True,
        disable_page_orientation=disable_page_orientation,
        disable_crop_orientation=disable_crop_orientation,
    )

    assert (
        predictor._page_orientation_disabled if disable_page_orientation else not predictor._page_orientation_disabled
    )
    assert (
        predictor._crop_orientation_disabled if disable_crop_orientation else not predictor._crop_orientation_disabled
    )

    if assume_straight_pages:
        assert predictor.crop_orientation_predictor is None
        if predictor.detect_orientation or predictor.straighten_pages:
            assert isinstance(predictor.page_orientation_predictor, nn.Module)
        else:
            assert predictor.page_orientation_predictor is None
    else:
        assert isinstance(predictor.crop_orientation_predictor, nn.Module)
        assert isinstance(predictor.page_orientation_predictor, nn.Module)

    out = predictor(doc)
    assert isinstance(out, Document)
    assert len(out.pages) == 2
    # Dimension check
    with pytest.raises(ValueError):
        input_page = (255 * np.random.rand(1, 256, 512, 3)).astype(np.uint8)
        _ = predictor([input_page])

    orientation = 0
    assert out.pages[0].orientation["value"] == orientation

    # Test with custom orientation models
    custom_crop_orientation_model = mobilenet_v3_small_crop_orientation(pretrained=True)
    custom_page_orientation_model = mobilenet_v3_small_page_orientation(pretrained=True)

    if assume_straight_pages:
        if predictor.detect_orientation or predictor.straighten_pages:
            # Overwrite the default orientation models
            predictor.crop_orientation_predictor = crop_orientation_predictor(custom_crop_orientation_model)
            predictor.page_orientation_predictor = page_orientation_predictor(custom_page_orientation_model)
    else:
        # Overwrite the default orientation models
        predictor.crop_orientation_predictor = crop_orientation_predictor(custom_crop_orientation_model)
        predictor.page_orientation_predictor = page_orientation_predictor(custom_page_orientation_model)

    out = predictor(doc)
    orientation = 0
    assert out.pages[0].orientation["value"] == orientation


def test_predictors_on_empty_batch(mock_vocab):
    det_predictor = DetectionPredictor(
        PreProcessor(output_size=(512, 512), batch_size=2),
        detection.db_mobilenet_v3_large(pretrained=False, pretrained_backbone=False, assume_straight_pages=True),
    )
    reco_predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=32, preserve_aspect_ratio=True),
        recognition.crnn_vgg16_bn(pretrained=False, pretrained_backbone=False, vocab=mock_vocab),
    )

    # Detection keeps the shape its `return_maps` contract promises.
    assert det_predictor([]) == []
    assert det_predictor([], return_maps=True) == ([], [])

    # The recognition predictor already behaved; asserted here so the three
    # stay consistent if one of them is touched again.
    assert reco_predictor([]) == []

    for predictor, expected_type in (
        (OCRPredictor(det_predictor, reco_predictor, assume_straight_pages=True), Document),
        (KIEPredictor(det_predictor, reco_predictor, assume_straight_pages=True), KIEDocument),
    ):
        out = predictor([])
        # Exact type, not isinstance: KIEDocument subclasses Document, so an
        # isinstance check would not notice the KIE path degrading to the base
        # class and dropping the per-class prediction shape.
        assert type(out) is expected_type
        assert out.pages == []
        assert out.export() == {"pages": []}


@pytest.mark.parametrize("assume_straight_pages", [True, False])
@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
def test_predictors_keep_objectness_scores_aligned(predictor_cls, assume_straight_pages):
    # The middle box lies on the right border of the page and has no width: its crop is empty,
    # so it is dropped before recognition
    if assume_straight_pages:
        boxes = np.array(
            [[0.1, 0.1, 0.3, 0.2, 0.9], [1.0, 0.5, 1.0, 0.6, 0.1], [0.5, 0.1, 0.7, 0.2, 0.8]],
            dtype=np.float32,
        )
    else:
        # Polygons with the objectness score in the last row
        boxes = np.array(
            [
                [[0.1, 0.1], [0.3, 0.1], [0.3, 0.2], [0.1, 0.2], [0.9, 0.9]],
                [[1.0, 0.5], [1.0, 0.5], [1.0, 0.6], [1.0, 0.6], [0.1, 0.1]],
                [[0.5, 0.1], [0.7, 0.1], [0.7, 0.2], [0.5, 0.2], [0.8, 0.8]],
            ],
            dtype=np.float32,
        )

    class _FixedDetPredictor(nn.Module):
        def forward(self, pages, **kwargs):
            return [{CLASS_NAME: boxes.copy()} for _ in pages]

    class _DummyRecoPredictor(nn.Module):
        def forward(self, crops, **kwargs):
            return [(f"word{idx}", 1.0) for idx in range(len(crops))]

    # Without page orientation, rotated boxes are cropped with `assume_horizontal=True`
    predictor = predictor_cls(
        _FixedDetPredictor(),
        _DummyRecoPredictor(),
        assume_straight_pages=assume_straight_pages,
        disable_page_orientation=True,
        disable_crop_orientation=True,
    )
    page = predictor([np.full((100, 200, 3), 255, dtype=np.uint8)]).pages[0]
    if predictor_cls is KIEPredictor:
        words = page.predictions[CLASS_NAME]
    else:
        words = [word for block in page.blocks for line in block.lines for word in line.words]

    # Each remaining word keeps the objectness score of its own box
    assert [word.geometry[0][0] for word in words] == pytest.approx([0.1, 0.5])
    assert [word.objectness_score for word in words] == pytest.approx([0.9, 0.8])


@pytest.mark.parametrize("assume_straight_pages", [True, False])
@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
def test_predictors_font_style(predictor_cls, assume_straight_pages):
    # Boxes of different widths: the font style stub reads back the width of each crop
    boxes = np.array([[0.1, 0.1, 0.3, 0.2, 0.9], [0.5, 0.5, 0.6, 0.6, 0.8], [0.1, 0.7, 0.9, 0.8, 0.7]], np.float32)
    if not assume_straight_pages:
        boxes = np.array(
            [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [s, s]] for x0, y0, x1, y1, s in boxes], dtype=np.float32
        )

    class _FixedDetPredictor(nn.Module):
        def forward(self, pages, **kwargs):
            return [{CLASS_NAME: boxes.copy()} for _ in pages]

    class _DummyRecoPredictor(nn.Module):
        def forward(self, crops, **kwargs):
            return [(f"word{idx}", 1.0) for idx in range(len(crops))]

    class _WidthFontStylePredictor(nn.Module):
        def forward(self, crops):
            return [{"bold": {"value": crop.shape[1], "confidence": 1.0}} for crop in crops]

    kwargs = dict(
        assume_straight_pages=assume_straight_pages, disable_page_orientation=True, disable_crop_orientation=True
    )
    page_img = np.full((100, 200, 3), 255, dtype=np.uint8)

    predictor = predictor_cls(_FixedDetPredictor(), _DummyRecoPredictor(), **kwargs)
    assert predictor.font_style_predictor is None
    page = predictor([page_img]).pages[0]
    words = page.predictions[CLASS_NAME] if predictor_cls is KIEPredictor else page.blocks[0].lines[0].words
    assert all(word.font_style is None for word in words)

    predictor = predictor_cls(_FixedDetPredictor(), _DummyRecoPredictor(), detect_font_style=True, **kwargs)
    assert isinstance(predictor.font_style_predictor, models.classification.predictor.FontStylePredictor)
    predictor.font_style_predictor = _WidthFontStylePredictor()
    out = predictor([page_img, page_img])
    for page in out.pages:
        if predictor_cls is KIEPredictor:
            words = page.predictions[CLASS_NAME]
        else:
            words = [word for block in page.blocks for line in block.lines for word in line.words]
        assert len(words) == 3
        # Each word gets the font style of its own crop
        for word in words:
            geometry = np.asarray(word.geometry)
            assert word.style("bold") == pytest.approx(200 * (geometry[:, 0].max() - geometry[:, 0].min()), abs=2)


@pytest.mark.parametrize("assume_straight_pages", [True, False])
@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
def test_predictors_font_style_margin(predictor_cls, assume_straight_pages):
    # A dark line right under the box of the word: only a crop with a margin sees it
    page_img = np.full((100, 200, 3), 255, dtype=np.uint8)
    page_img[22:24, 20:60] = 0
    boxes = np.array([[0.1, 0.1, 0.3, 0.2, 0.9]], np.float32)
    if not assume_straight_pages:
        boxes = np.array([[[0.1, 0.1], [0.3, 0.1], [0.3, 0.2], [0.1, 0.2], [0.9, 0.9]]], dtype=np.float32)

    class _FixedDetPredictor(nn.Module):
        def forward(self, pages, **kwargs):
            return [{CLASS_NAME: boxes.copy()} for _ in pages]

    class _DummyRecoPredictor(nn.Module):
        def forward(self, crops, **kwargs):
            # the recognition crops stay tight
            assert all(crop.min() == 255 for crop in crops)
            return [("word", 1.0) for _ in crops]

    class _DarkFontStylePredictor(nn.Module):
        margin = 0.0

        def forward(self, crops):
            return [{"underline": {"value": bool(crop.min() < 128), "confidence": 1.0}} for crop in crops]

    predictor = predictor_cls(
        _FixedDetPredictor(),
        _DummyRecoPredictor(),
        assume_straight_pages=assume_straight_pages,
        disable_page_orientation=True,
        disable_crop_orientation=True,
        detect_font_style=True,
    )
    predictor.font_style_predictor = _DarkFontStylePredictor()
    for margin, expected in ((0.0, False), (0.3, True)):
        predictor.font_style_predictor.margin = margin
        page = predictor([page_img]).pages[0]
        words = page.predictions[CLASS_NAME] if predictor_cls is KIEPredictor else page.blocks[0].lines[0].words
        assert [word.style("underline") for word in words] == [expected]


@pytest.mark.parametrize("assume_straight_pages", [True, False])
@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
def test_predictors_hooks_run_before_cropping(predictor_cls, assume_straight_pages):
    # Each box covers a region of the page filled with its own gray level, read back by the recognition stub
    levels = [10, 100, 200]
    page = np.full((100, 200, 3), 255, dtype=np.uint8)
    straight_boxes = [[0.1, 0.1, 0.3, 0.2], [0.4, 0.1, 0.6, 0.2], [0.7, 0.1, 0.9, 0.2]]
    for (xmin, ymin, xmax, ymax), level in zip(straight_boxes, levels):
        page[int(ymin * 100) : int(ymax * 100), int(xmin * 200) : int(xmax * 200)] = level
    scores = [0.9, 0.8, 0.7]
    if assume_straight_pages:
        boxes = np.array([[*box, score] for box, score in zip(straight_boxes, scores)], dtype=np.float32)
    else:
        boxes = np.array(
            [
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [score, score]]
                for (x0, y0, x1, y1), score in zip(straight_boxes, scores)
            ],
            dtype=np.float32,
        )

    class _FixedDetPredictor(nn.Module):
        def forward(self, pages, **kwargs):
            return [{CLASS_NAME: boxes.copy()} for _ in pages]

    class _GrayLevelRecoPredictor(nn.Module):
        def forward(self, crops, **kwargs):
            return [(str(int(np.median(crop))), 1.0) for crop in crops]

    predictor = predictor_cls(
        _FixedDetPredictor(),
        _GrayLevelRecoPredictor(),
        assume_straight_pages=assume_straight_pages,
        disable_page_orientation=True,
        disable_crop_orientation=True,
    )

    def _words(out):
        page_out = out.pages[0]
        if predictor_cls is KIEPredictor:
            return page_out.predictions[CLASS_NAME]
        return [word for block in page_out.blocks for line in block.lines for word in line.words]

    # A hook removing the first box: only the other boxes are read, each with its own text and score
    if predictor_cls is KIEPredictor:
        predictor.add_hook(lambda preds: {name: [p[1:] for p in pages] for name, pages in preds.items()})
    else:
        predictor.add_hook(lambda preds: [p[1:] for p in preds])
    words = sorted(_words(predictor([page])), key=lambda word: np.asarray(word.geometry)[..., 0].min())
    assert [word.value for word in words] == ["100", "200"]
    assert [word.objectness_score for word in words] == pytest.approx([0.8, 0.7])

    # Hooks run in order: the second one only keeps the box of the third region
    if predictor_cls is KIEPredictor:
        predictor.add_hook(lambda preds: {name: [p[1:] for p in pages] for name, pages in preds.items()})
    else:
        predictor.add_hook(lambda preds: [p[1:] for p in preds])
    assert [word.value for word in _words(predictor([page]))] == ["200"]

    # Invalid outputs are reported
    predictor.hooks = [lambda preds: preds[0] if isinstance(preds, list) else list(preds.values())]
    with pytest.raises(ValueError):
        predictor([page])


def test_ocrpredictor_layout(mock_pdf, mock_vocab, mock_payslip):
    det_predictor = DetectionPredictor(
        PreProcessor(output_size=(512, 512), batch_size=2),
        detection.db_mobilenet_v3_large(pretrained=False, pretrained_backbone=False, assume_straight_pages=True),
    )
    reco_predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=32, preserve_aspect_ratio=True),
        recognition.crnn_vgg16_bn(pretrained=False, pretrained_backbone=False, vocab=mock_vocab),
    )
    layout_pred = layout_predictor("lw_detr_s", pretrained=False)

    doc = DocumentFile.from_pdf(mock_pdf)

    # Without a layout predictor -> pages carry an empty layout
    predictor = OCRPredictor(det_predictor, reco_predictor, ignore_regions=["Picture", "Formula"])
    assert predictor.layout_predictor is None
    out = predictor(doc)
    assert all(page.layout == [] for page in out.pages)
    assert all(page.export()["layout"] == [] for page in out.pages)

    # With a layout predictor -> detected regions are attached to every page
    predictor = OCRPredictor(
        det_predictor, reco_predictor, layout_predictor=layout_pred, ignore_regions=["Picture", "Formula"]
    )
    assert isinstance(predictor.layout_predictor, LayoutPredictor)
    out = predictor(doc)
    assert isinstance(out, Document)
    for page in out.pages:
        assert isinstance(page.layout, list)
        assert all(isinstance(region, LayoutElement) for region in page.layout)
        # the layout is exported alongside the page
        exported = page.export()
        assert "layout" in exported
        assert exported["layout"] == [region.export() for region in page.layout]

    doc = DocumentFile.from_images(mock_payslip)

    det_predictor = detection_predictor(
        "fast_base",
        pretrained=True,
        batch_size=2,
        assume_straight_pages=True,
        symmetric_pad=True,
        preserve_aspect_ratio=False,
    )
    reco_predictor = recognition_predictor("crnn_vgg16_bn", pretrained=True, batch_size=128)

    predictor = OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=True,
        straighten_pages=True,
        preserve_aspect_ratio=False,
        resolve_blocks=True,
        resolve_lines=True,
    )

    out = predictor(doc)

    assert out.pages[0].blocks[0].lines[0].words[0].value == "Mr."
    geometry_mr = np.array([[0.1083984375, 0.0634765625], [0.1494140625, 0.0859375]])
    assert np.allclose(np.array(out.pages[0].blocks[0].lines[0].words[0].geometry), geometry_mr, rtol=0.05)

    assert out.pages[0].blocks[1].lines[0].words[-1].value == "revised"
    geometry_revised = np.array([[0.7548828125, 0.126953125], [0.8388671875, 0.1484375]])
    assert np.allclose(np.array(out.pages[0].blocks[1].lines[0].words[-1].geometry), geometry_revised, rtol=0.05)

    det_predictor = detection_predictor(
        "fast_base",
        pretrained=True,
        batch_size=2,
        assume_straight_pages=True,
        preserve_aspect_ratio=True,
        symmetric_pad=True,
    )

    predictor = OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=True,
        straighten_pages=True,
        preserve_aspect_ratio=True,
        symmetric_pad=True,
        resolve_blocks=True,
        resolve_lines=True,
        ignore_regions=["Picture", "Formula"],
    )
    # test hooks
    predictor.add_hook(_DummyCallback())

    out = predictor(doc)

    assert out.pages[0].blocks[0].lines[0].words[0].value == "Mr."


def test_ocrpredictor_tables(mock_pdf, mock_vocab):
    det_predictor = DetectionPredictor(
        PreProcessor(output_size=(512, 512), batch_size=2),
        detection.db_mobilenet_v3_large(pretrained=False, pretrained_backbone=False, assume_straight_pages=True),
    )
    reco_predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=32, preserve_aspect_ratio=True),
        recognition.crnn_vgg16_bn(pretrained=False, pretrained_backbone=False, vocab=mock_vocab),
    )
    layout_pred = layout_predictor("lw_detr_s", pretrained=False)
    table_pred = table_predictor("tablecenternet", pretrained=False)

    # A table predictor requires a layout predictor (tables are located with the layout model)
    with pytest.raises(ValueError):
        OCRPredictor(det_predictor, reco_predictor, table_predictor=table_pred)

    doc = DocumentFile.from_pdf(mock_pdf)

    # Without a table predictor -> pages carry an empty list of tables
    predictor = OCRPredictor(det_predictor, reco_predictor)
    assert predictor.table_predictor is None
    out = predictor(doc)
    assert all(page.tables == [] for page in out.pages)
    assert all(page.export()["tables"] == [] for page in out.pages)

    # With layout + table predictors -> structured tables are attached and exported
    predictor = OCRPredictor(det_predictor, reco_predictor, layout_predictor=layout_pred, table_predictor=table_pred)
    assert isinstance(predictor.layout_predictor, LayoutPredictor)
    assert isinstance(predictor.table_predictor, TablePredictor)
    out = predictor(doc)
    assert isinstance(out, Document)
    for page in out.pages:
        assert isinstance(page.tables, list)
        assert all(isinstance(t, Table) for t in page.tables)
        exported = page.export()
        assert "tables" in exported
        assert exported["tables"] == [t.export() for t in page.tables]


def test_ocrpredictor_tables_factory():
    # The factory exposes a single `detect_tables` flag, which also enables the layout model
    predictor = models.ocr_predictor("db_mobilenet_v3_large", "crnn_vgg16_bn", pretrained=False, detect_tables=True)
    assert isinstance(predictor.table_predictor, TablePredictor)
    assert isinstance(predictor.table_predictor.model, TableCenterNet)
    assert isinstance(predictor.layout_predictor, LayoutPredictor)

    # The table model is chosen by name, LynxTSR with its own canvas
    predictor = models.ocr_predictor(
        "db_mobilenet_v3_large", "crnn_vgg16_bn", pretrained=False, detect_tables=True, table_arch="lynxtsr"
    )
    assert isinstance(predictor.table_predictor.model, LynxTSR)
    assert not predictor.table_predictor.pre_processor.resize.symmetric_pad

    # No tables by default
    predictor = models.ocr_predictor("db_mobilenet_v3_large", "crnn_vgg16_bn", pretrained=False)
    assert predictor.table_predictor is None


def _custom_aggregation(scores):
    return float(np.percentile(scores, 25))


@pytest.mark.parametrize(
    "confidence_aggregation, expected",
    [
        # Default method of the recognition model
        [None, "min"],
        ["mean", "mean"],
        ["geometric_mean", "geometric_mean"],
        [_custom_aggregation, _custom_aggregation],
    ],
)
def test_ocr_predictor_confidence_aggregation(confidence_aggregation, expected):
    for factory in (models.ocr_predictor, models.kie_predictor):
        predictor = factory(
            "db_mobilenet_v3_large",
            "crnn_mobilenet_v3_small",
            pretrained=False,
            pretrained_backbone=False,
            confidence_aggregation=confidence_aggregation,
        )
        assert predictor.reco_predictor.model.postprocessor.confidence_aggregation == expected
        # The split crops keep their own aggregation
        assert predictor.reco_predictor.split_confidence_aggregation == "min"


def test_ocr_predictor_confidence_aggregation_model_instances(mock_payslip):
    reco_model = recognition.parseq(pretrained=True)
    predictor = models.ocr_predictor(
        detection.db_mobilenet_v3_large(pretrained=True), reco_model, confidence_aggregation="min"
    )
    assert reco_model.postprocessor.confidence_aggregation == "min"
    # None keeps the method of the model
    assert models.ocr_predictor("db_mobilenet_v3_large", reco_model).reco_predictor.model is reco_model
    assert reco_model.postprocessor.confidence_aggregation == "min"

    # End-to-end: the word confidences follow the aggregation method set on the recognition model
    doc = DocumentFile.from_images(mock_payslip)

    def word_confidences(method):
        reco_model.postprocessor.confidence_aggregation = method
        out = predictor(doc)
        return np.array([w.confidence for b in out.pages[0].blocks for line in b.lines for w in line.words])

    min_confs, max_confs = word_confidences("min"), word_confidences("max")
    mean_confs = word_confidences("mean")
    assert min_confs.size > 0
    assert np.all((min_confs >= 0) & (max_confs <= 1))
    assert np.all(min_confs <= mean_confs + 1e-6) and np.all(mean_confs <= max_confs + 1e-6)
    # The method is applied: at least one word has an uncertain character
    assert np.any(min_confs < max_confs - 1e-3)


def test_recognition_predictor_confidence_aggregation():
    # Architecture names
    reco_predictor = recognition_predictor("parseq", pretrained=False, confidence_aggregation="min")
    assert reco_predictor.model.postprocessor.confidence_aggregation == "min"
    # Model instances are modified
    reco_model = recognition.crnn_mobilenet_v3_small(pretrained=False, pretrained_backbone=False)
    assert recognition_predictor(reco_model, confidence_aggregation=np.median).model is reco_model
    assert reco_model.postprocessor.confidence_aggregation is np.median
    # None keeps the method of the model
    assert recognition_predictor(reco_model).model.postprocessor.confidence_aggregation is np.median
    with pytest.raises(ValueError, match="Unknown confidence aggregation"):
        recognition_predictor("crnn_mobilenet_v3_small", pretrained=False, confidence_aggregation="average")


@pytest.mark.parametrize(
    "detect_layout, detect_tables",
    [
        [False, False],
        [True, False],
        [False, True],
        [True, True],
    ],
)
def test_ocr_predictor_figures(mock_figure_page, tmp_path, detect_layout, detect_tables):
    predictor = models.ocr_predictor(pretrained=True, detect_layout=detect_layout, detect_tables=detect_tables)
    page = predictor(DocumentFile.from_images(mock_figure_page)).pages[0]
    exports = {images: page.export_as_markdown(images=images) for images in ("none", "placeholder", "embedded")}
    encoder = FigureEncoder("referenced", image_dir=tmp_path, path_prefix="assets")
    referenced = page.export_as_markdown(images=encoder)
    xml = page.export_as_xml()[0].decode()

    if not (detect_layout or detect_tables):
        # Without layout, the image modes change nothing
        assert page.layout == []
        assert len({*exports.values(), referenced}) == 1
        assert encoder.written == [] and 'class="ocr_photo"' not in xml
        return

    # The layout model (also run for the tables) finds the photograph
    figures = [item for item in page.items_in_reading_order(include_figures=True) if isinstance(item, LayoutElement)]
    assert [figure.type for figure in figures] == ["Picture"]
    assert page.tables == []
    assert xml.count('class="ocr_photo"') == 1
    assert exports["placeholder"].count("<!-- image -->") == 1
    assert exports["placeholder"].replace("<!-- image -->\n\n", "") == exports["none"]
    # With its pixels, the caption is the alt text and a line below the image
    caption = next(part for part in exports["none"].split("\n\n") if part.startswith("Figure 1"))
    assert exports["embedded"].count("](data:image/png;base64,") == 1
    assert f"![{caption}](data:image/png;base64," in exports["embedded"]
    assert exports["embedded"].count(caption) == 2
    assert f"![{caption}](assets/{encoder.written[0].name})\n\n*{caption}*" in referenced
    crop = cv2.imread(str(encoder.written[0]))
    assert abs(crop.shape[0] - 500) < 25 and abs(crop.shape[1] - 800) < 40
    assert exports["embedded"].split("\n\n")[:2] == exports["none"].split("\n\n")[:2]
    assert exports["embedded"].split("\n\n")[-1] == exports["none"].split("\n\n")[-1]


def test_ocr_predictor_figures_ignore_regions(mock_figure_page):
    # Ignored regions are only masked for the text detection: the figure keeps its pixels
    predictor = models.ocr_predictor(pretrained=True, detect_layout=True, ignore_regions=["Picture"])
    page = predictor(DocumentFile.from_images(mock_figure_page)).pages[0]
    figure = next(region for region in page.layout if region.type == "Picture")
    crop = crop_layout_region(page.page, figure.geometry)
    assert crop is not None and crop.any()
    assert page.export_as_markdown(images="embedded").count("](data:image/png;base64,") == 1


def test_trained_ocr_predictor(mock_pdf, mock_vocab, mock_payslip):
    det_predictor = DetectionPredictor(
        PreProcessor(output_size=(512, 512), batch_size=2),
        detection.db_mobilenet_v3_large(pretrained=False, pretrained_backbone=False, assume_straight_pages=True),
    )
    reco_predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=32, preserve_aspect_ratio=True),
        recognition.crnn_vgg16_bn(pretrained=False, pretrained_backbone=False, vocab=mock_vocab),
    )
    layout_pred = layout_predictor("lw_detr_s", pretrained=True)

    doc = DocumentFile.from_pdf(mock_pdf)

    # Without a layout predictor -> pages carry an empty layout
    predictor = OCRPredictor(det_predictor, reco_predictor)
    assert predictor.layout_predictor is None
    out = predictor(doc)
    assert all(page.layout == [] for page in out.pages)
    assert all(page.export()["layout"] == [] for page in out.pages)

    # With a layout predictor -> detected regions are attached to every page
    predictor = OCRPredictor(det_predictor, reco_predictor, layout_predictor=layout_pred)
    assert isinstance(predictor.layout_predictor, LayoutPredictor)
    out = predictor(doc)
    assert isinstance(out, Document)
    for page in out.pages:
        assert isinstance(page.layout, list)
        assert all(isinstance(region, LayoutElement) for region in page.layout)
        # the layout is exported alongside the page
        exported = page.export()
        assert "layout" in exported
        assert exported["layout"] == [region.export() for region in page.layout]

    # Test KIE
    predictor = KIEPredictor(det_predictor, reco_predictor, layout_predictor=layout_pred)
    assert isinstance(predictor.layout_predictor, LayoutPredictor)
    out = predictor(doc)
    assert isinstance(out, KIEDocument)
    for page in out.pages:
        assert isinstance(page.layout, list)
        assert all(isinstance(region, LayoutElement) for region in page.layout)
        assert page.export()["layout"] == [region.export() for region in page.layout]

    doc = DocumentFile.from_images(mock_payslip)

    det_predictor = detection_predictor(
        "fast_base",
        pretrained=True,
        batch_size=2,
        assume_straight_pages=True,
        symmetric_pad=True,
        preserve_aspect_ratio=False,
    )
    reco_predictor = recognition_predictor("crnn_vgg16_bn", pretrained=True, batch_size=128)

    predictor = OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=True,
        straighten_pages=True,
        preserve_aspect_ratio=False,
        resolve_blocks=True,
        resolve_lines=True,
    )

    out = predictor(doc)

    assert out.pages[0].blocks[0].lines[0].words[0].value == "Mr."
    geometry_mr = np.array([[0.1083984375, 0.0634765625], [0.1494140625, 0.0859375]])
    assert np.allclose(np.array(out.pages[0].blocks[0].lines[0].words[0].geometry), geometry_mr, rtol=0.05)

    assert out.pages[0].blocks[1].lines[0].words[-1].value == "revised"
    geometry_revised = np.array([[0.7548828125, 0.126953125], [0.8388671875, 0.1484375]])
    assert np.allclose(np.array(out.pages[0].blocks[1].lines[0].words[-1].geometry), geometry_revised, rtol=0.05)

    det_predictor = detection_predictor(
        "fast_base",
        pretrained=True,
        batch_size=2,
        assume_straight_pages=True,
        preserve_aspect_ratio=True,
        symmetric_pad=True,
    )

    predictor = OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=True,
        straighten_pages=True,
        preserve_aspect_ratio=True,
        symmetric_pad=True,
        resolve_blocks=True,
        resolve_lines=True,
    )
    # test hooks
    predictor.add_hook(_DummyCallback())

    out = predictor(doc)

    assert out.pages[0].blocks[0].lines[0].words[0].value == "Mr."


@pytest.mark.parametrize(
    "assume_straight_pages, straighten_pages, disable_page_orientation, disable_crop_orientation",
    [
        [True, False, False, False],
        [False, False, True, True],
        [True, True, False, False],
        [False, True, True, True],
        [True, False, True, False],
    ],
)
def test_kiepredictor(
    mock_pdf, mock_vocab, assume_straight_pages, straighten_pages, disable_page_orientation, disable_crop_orientation
):
    det_bsize = 4
    det_predictor = DetectionPredictor(
        PreProcessor(output_size=(512, 512), batch_size=det_bsize),
        detection.db_mobilenet_v3_large(
            pretrained=False,
            pretrained_backbone=False,
            assume_straight_pages=assume_straight_pages,
        ),
    )

    assert not det_predictor.model.training

    reco_bsize = 32
    reco_predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=reco_bsize, preserve_aspect_ratio=True),
        recognition.crnn_vgg16_bn(pretrained=False, pretrained_backbone=False, vocab=mock_vocab),
    )

    assert not reco_predictor.model.training

    doc = DocumentFile.from_pdf(mock_pdf)

    predictor = KIEPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=assume_straight_pages,
        straighten_pages=straighten_pages,
        detect_orientation=True,
        detect_language=True,
        resolve_blocks=True,
        resolve_lines=True,
        disable_page_orientation=disable_page_orientation,
        disable_crop_orientation=disable_crop_orientation,
    )

    assert (
        predictor._page_orientation_disabled if disable_page_orientation else not predictor._page_orientation_disabled
    )
    assert (
        predictor._crop_orientation_disabled if disable_crop_orientation else not predictor._crop_orientation_disabled
    )

    if assume_straight_pages:
        assert predictor.crop_orientation_predictor is None
        if predictor.detect_orientation or predictor.straighten_pages:
            assert isinstance(predictor.page_orientation_predictor, nn.Module)
        else:
            assert predictor.page_orientation_predictor is None
    else:
        assert isinstance(predictor.crop_orientation_predictor, nn.Module)
        assert isinstance(predictor.page_orientation_predictor, nn.Module)

    out = predictor(doc)
    assert isinstance(out, Document)
    assert len(out.pages) == 2
    # Dimension check
    with pytest.raises(ValueError):
        input_page = (255 * np.random.rand(1, 256, 512, 3)).astype(np.uint8)
        _ = predictor([input_page])

    orientation = 0
    assert out.pages[0].orientation["value"] == orientation

    # Test with custom orientation models
    custom_crop_orientation_model = mobilenet_v3_small_crop_orientation(pretrained=True)
    custom_page_orientation_model = mobilenet_v3_small_page_orientation(pretrained=True)

    if assume_straight_pages:
        if predictor.detect_orientation or predictor.straighten_pages:
            # Overwrite the default orientation models
            predictor.crop_orientation_predictor = crop_orientation_predictor(custom_crop_orientation_model)
            predictor.page_orientation_predictor = page_orientation_predictor(custom_page_orientation_model)
    else:
        # Overwrite the default orientation models
        predictor.crop_orientation_predictor = crop_orientation_predictor(custom_crop_orientation_model)
        predictor.page_orientation_predictor = page_orientation_predictor(custom_page_orientation_model)

    out = predictor(doc)
    orientation = 0
    assert out.pages[0].orientation["value"] == orientation


def test_trained_kie_predictor(mock_payslip):
    doc = DocumentFile.from_images(mock_payslip)

    det_predictor = detection_predictor(
        "fast_base",
        pretrained=True,
        batch_size=2,
        assume_straight_pages=True,
        symmetric_pad=True,
        preserve_aspect_ratio=False,
    )
    reco_predictor = recognition_predictor("crnn_vgg16_bn", pretrained=True, batch_size=128)

    predictor = KIEPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=True,
        straighten_pages=True,
        preserve_aspect_ratio=False,
        resolve_blocks=True,
        resolve_lines=True,
    )
    # test hooks
    predictor.add_hook(_DummyCallback())

    out = predictor(doc)

    assert isinstance(out, KIEDocument)
    assert out.pages[0].predictions[CLASS_NAME][0].value == "Mr."
    geometry_mr = np.array([[0.1083984375, 0.0634765625], [0.1494140625, 0.0859375]])
    assert np.allclose(np.array(out.pages[0].predictions[CLASS_NAME][0].geometry), geometry_mr, rtol=0.05)

    assert out.pages[0].predictions[CLASS_NAME][3].value == "revised"
    geometry_revised = np.array([[0.7548828125, 0.126953125], [0.8388671875, 0.1484375]])
    assert np.allclose(np.array(out.pages[0].predictions[CLASS_NAME][3].geometry), geometry_revised, rtol=0.05)

    det_predictor = detection_predictor(
        "fast_base",
        pretrained=True,
        batch_size=2,
        assume_straight_pages=True,
        preserve_aspect_ratio=True,
        symmetric_pad=True,
    )

    predictor = KIEPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=True,
        straighten_pages=True,
        preserve_aspect_ratio=True,
        symmetric_pad=True,
        resolve_blocks=True,
        resolve_lines=True,
    )

    out = predictor(doc)

    assert isinstance(out, KIEDocument)
    assert out.pages[0].predictions[CLASS_NAME][0].value == "Mr."


def _test_predictor(predictor):
    # Output checks
    assert isinstance(predictor, OCRPredictor)

    doc = [np.zeros((512, 512, 3), dtype=np.uint8)]
    out = predictor(doc)
    # Document
    assert isinstance(out, Document)

    # The input doc has 1 page
    assert len(out.pages) == 1
    # Dimension check
    with pytest.raises(ValueError):
        input_page = (255 * np.random.rand(1, 256, 512, 3)).astype(np.uint8)
        _ = predictor([input_page])


def _test_kiepredictor(predictor):
    # Output checks
    assert isinstance(predictor, KIEPredictor)

    doc = [np.zeros((512, 512, 3), dtype=np.uint8)]
    out = predictor(doc)
    # Document
    assert isinstance(out, KIEDocument)

    # The input doc has 1 page
    assert len(out.pages) == 1
    # Dimension check
    with pytest.raises(ValueError):
        input_page = (255 * np.random.rand(1, 256, 512, 3)).astype(np.uint8)
        _ = predictor([input_page])


@pytest.mark.parametrize(
    "det_arch, reco_arch",
    [
        ["db_mobilenet_v3_large", "crnn_mobilenet_v3_large"],
    ],
)
def test_zoo_models(det_arch, reco_arch):
    # Model
    predictor = models.ocr_predictor(det_arch, reco_arch, pretrained=True)
    _test_predictor(predictor)

    # passing model instance directly
    det_model = detection.__dict__[det_arch](pretrained=True)
    reco_model = recognition.__dict__[reco_arch](pretrained=True)
    predictor = models.ocr_predictor(det_model, reco_model)
    _test_predictor(predictor)

    # passing recognition model as detection model
    with pytest.raises(ValueError):
        models.ocr_predictor(det_arch=reco_model, pretrained=True)

    # passing detection model as recognition model
    with pytest.raises(ValueError):
        models.ocr_predictor(reco_arch=det_model, pretrained=True)

    # KIE predictor
    predictor = models.kie_predictor(det_arch, reco_arch, pretrained=True)
    _test_kiepredictor(predictor)

    # passing model instance directly
    det_model = detection.__dict__[det_arch](pretrained=True)
    reco_model = recognition.__dict__[reco_arch](pretrained=True)
    predictor = models.kie_predictor(det_model, reco_model)
    _test_kiepredictor(predictor)

    # passing recognition model as detection model
    with pytest.raises(ValueError):
        models.kie_predictor(det_arch=reco_model, pretrained=True)

    # passing detection model as recognition model
    with pytest.raises(ValueError):
        models.kie_predictor(reco_arch=det_model, pretrained=True)

    # Layout-aware OCR predictor via the factory (detect_layout flag)
    predictor = models.ocr_predictor(det_arch, reco_arch, pretrained=True, detect_layout=True)
    assert isinstance(predictor.layout_predictor, LayoutPredictor)
    _test_predictor(predictor)

    # passing a (fine-tuned) layout model instance, like det/reco
    layout_model = layout.lw_detr_s(pretrained=False)
    predictor = models.ocr_predictor(det_arch, reco_arch, pretrained=True, detect_layout=True, layout_arch=layout_model)
    assert isinstance(predictor.layout_predictor, LayoutPredictor)
    assert predictor.layout_predictor.model is layout_model

    # disabled by default
    predictor = models.ocr_predictor(det_arch, reco_arch, pretrained=True)
    assert predictor.layout_predictor is None

    # Layout-aware KIE predictor via the factory
    predictor = models.kie_predictor(det_arch, reco_arch, pretrained=True, detect_layout=True)
    assert isinstance(predictor.layout_predictor, LayoutPredictor)
    _test_kiepredictor(predictor)


def test_ocr_predictor_straighten_with_preserve_original_coords(mock_tilted_payslip):
    doc = DocumentFile.from_images(mock_tilted_payslip)
    det_predictor = detection_predictor(
        "fast_base",
        pretrained=True,
        batch_size=2,
        assume_straight_pages=False,
        symmetric_pad=True,
        preserve_aspect_ratio=False,
    )
    reco_predictor = recognition_predictor("crnn_vgg16_bn", pretrained=True, batch_size=128)
    predictor_on = OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=False,
        straighten_pages=True,
        detect_orientation=True,
        preserve_aspect_ratio=False,
        resolve_blocks=True,
        resolve_lines=True,
        preserve_original_coords=True,
    )
    predictor_off = OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=False,
        straighten_pages=True,
        detect_orientation=True,
        preserve_aspect_ratio=False,
        resolve_blocks=True,
        resolve_lines=True,
        preserve_original_coords=False,
    )
    out_on = predictor_on(doc)
    out_off = predictor_off(doc)
    assert len(out_on.pages[0].blocks) > 0
    assert len(out_off.pages[0].blocks) > 0
    geoms_on = [
        np.array(w.geometry).reshape(-1, 2).tolist()
        for block in out_on.pages[0].blocks
        for line in block.lines
        for w in line.words
    ]
    geoms_off = [
        np.array(w.geometry).reshape(-1, 2).tolist()
        for block in out_off.pages[0].blocks
        for line in block.lines
        for w in line.words
    ]
    assert geoms_on != geoms_off
    assert any(w.value == "Mr." for block in out_on.pages[0].blocks for line in block.lines for w in line.words)
    assert out_on.pages[0].page.shape[:2] == out_on.pages[0].dimensions
    assert out_on.pages[0].page.shape[:2] == doc[0].shape[:2]


def test_kie_predictor_straighten_with_preserve_original_coords(mock_tilted_payslip):
    doc = DocumentFile.from_images(mock_tilted_payslip)
    det_predictor = detection_predictor(
        "fast_base",
        pretrained=True,
        batch_size=2,
        assume_straight_pages=False,
        symmetric_pad=True,
        preserve_aspect_ratio=False,
    )
    reco_predictor = recognition_predictor("crnn_vgg16_bn", pretrained=True, batch_size=128)
    predictor_on = KIEPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=False,
        straighten_pages=True,
        detect_orientation=True,
        preserve_aspect_ratio=False,
        resolve_blocks=True,
        resolve_lines=True,
        preserve_original_coords=True,
    )
    predictor_off = KIEPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=False,
        straighten_pages=True,
        detect_orientation=True,
        preserve_aspect_ratio=False,
        resolve_blocks=True,
        resolve_lines=True,
        preserve_original_coords=False,
    )
    out_on = predictor_on(doc)
    out_off = predictor_off(doc)
    assert len(out_on.pages[0].predictions[CLASS_NAME]) > 0
    assert len(out_off.pages[0].predictions[CLASS_NAME]) > 0
    geoms_on = [np.array(p.geometry).reshape(-1, 2).tolist() for p in out_on.pages[0].predictions[CLASS_NAME]]
    geoms_off = [np.array(p.geometry).reshape(-1, 2).tolist() for p in out_off.pages[0].predictions[CLASS_NAME]]
    assert geoms_on != geoms_off
    assert out_on.pages[0].page.shape[:2] == out_on.pages[0].dimensions
    assert out_on.pages[0].page.shape[:2] == doc[0].shape[:2]


# Long documents: chunking, streaming & lazy page sources


class _ValueDetPredictor(nn.Module):
    """Fake detection: one box per page, and records the number of pages of each call"""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, pages, **kwargs):
        self.calls.append(len(pages))
        return [{CLASS_NAME: np.array([[0.1, 0.1, 0.9, 0.9, 0.9]], dtype=np.float32)} for _ in pages]


class _ValueRecoPredictor(nn.Module):
    """Fake recognition: reads the gray level of the crop, which identifies the page"""

    def forward(self, crops, **kwargs):
        return [(str(round(float(crop.mean()))), 1.0) for crop in crops]


def _page_words(page):
    if isinstance(page, KIEPage):
        return [word.value for word in page.predictions[CLASS_NAME]]
    return [word.value for block in page.blocks for line in block.lines for word in line.words]


def _value_pages(num_pages):
    return [np.full((60 + idx, 80, 3), 10 * idx, dtype=np.uint8) for idx in range(num_pages)]


def _value_predictor(predictor_cls, **kwargs):
    return predictor_cls(_ValueDetPredictor(), _ValueRecoPredictor(), assume_straight_pages=True, **kwargs)


@pytest.mark.parametrize(
    "predictor_cls, doc_cls",
    [(OCRPredictor, Document), (KIEPredictor, KIEDocument)],
)
def test_predictors_chunk_long_inputs(predictor_cls, doc_cls):
    pages = _value_pages(7)
    predictor = _value_predictor(predictor_cls, page_chunk_size=3)
    hook_calls = []

    def _count_pages(loc_preds):
        # the KIE predictor passes one list of pages per class
        hook_calls.append(len(next(iter(loc_preds.values())) if isinstance(loc_preds, dict) else loc_preds))
        return loc_preds

    predictor.add_hook(_count_pages)

    # lists & tuples of pages are in memory already: they are processed in a single pass, as before, so that hooks
    # receive all the pages at once
    out = predictor(pages)
    assert type(out) is doc_cls
    assert predictor.det_predictor.calls == [7]
    assert hook_calls == [7]
    assert [page.page_idx for page in out.pages] == list(range(7))
    assert [_page_words(page) for page in out.pages] == [[str(10 * idx)] for idx in range(7)]
    assert [page.dimensions for page in out.pages] == [page.shape[:2] for page in pages]
    # in-memory pages are referenced as-is
    assert all(page.page is image for page, image in zip(out.pages, pages))
    assert predictor(tuple(pages)).export() == out.export()
    assert predictor(np.stack([np.zeros((60, 80, 3), dtype=np.uint8)] * 4)).pages[3].page_idx == 3

    # iterators (e.g. a generator) are processed by chunks of at most 3 pages, the results being identical to a
    # single pass: hooks are then called once per chunk
    predictor.det_predictor.calls.clear()
    hook_calls.clear()
    assert predictor(page for page in pages).export() == out.export()
    assert predictor.det_predictor.calls == [3, 3, 1]
    assert hook_calls == [3, 3, 1]
    # and so are lists passed to `stream`
    hook_calls.clear()
    assert [page.export() for page in predictor.stream(pages)] == [page.export() for page in out.pages]
    assert hook_calls == [3, 3, 1]


@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
def test_predictors_stream(predictor_cls):
    pages = _value_pages(5)
    predictor = _value_predictor(predictor_cls, page_chunk_size=4)

    stream = predictor.stream(pages, page_chunk_size=2, prefetch_pages=False)
    first = next(stream)
    # results are yielded as soon as their chunk is processed
    assert predictor.det_predictor.calls == [2]
    assert (first.page_idx, _page_words(first)) == (0, ["0"])
    rest = list(stream)
    assert [page.page_idx for page in rest] == [1, 2, 3, 4]
    assert predictor.det_predictor.calls == [2, 2, 1]

    # same results with prefetching, and the predictor default chunk size
    predictor.det_predictor.calls.clear()
    streamed = list(predictor.stream(iter(pages)))
    assert predictor.det_predictor.calls == [4, 1]
    assert [page.export() for page in streamed] == [page.export() for page in [first, *rest]]
    assert list(predictor.stream([])) == []


@pytest.mark.parametrize(
    "predictor_cls, doc_cls",
    [(OCRPredictor, Document), (KIEPredictor, KIEDocument)],
)
def test_predictors_lazy_source(tmp_path, caplog, predictor_cls, doc_cls):
    pages = _value_pages(5)
    for idx, page in enumerate(pages):
        cv2.imwrite(str(tmp_path / f"page_{idx}.png"), page)
    source = DocumentFile.from_images(tmp_path, lazy=True)

    predictor = _value_predictor(predictor_cls, page_chunk_size=2)
    out = predictor(source)
    assert type(out) is doc_cls
    assert predictor.det_predictor.calls == [2, 2, 1]
    assert out.export() == _value_predictor(predictor_cls)(pages).export()

    # the predictions only keep a reference to their page, decoded again on access
    assert all(type(page._page).__name__ == "_SourcePage" for page in out.pages)
    assert all(np.array_equal(page.page, image) for page, image in zip(out.pages, pages))
    assert type(predictor(source[:0])) is doc_cls
    # the reference points to the file of the page only: a prediction pickles without the rest of the document
    assert [page._page.source.files for page in out.pages] == [[file] for file in source.files]
    restored = pickle.loads(pickle.dumps(out.pages[3]))
    assert np.array_equal(restored.page, pages[3])

    # in a concatenation, the pages of an in-memory list keep their image, the others reference their own input
    in_memory = _value_pages(2)
    out = predictor(ConcatSource([in_memory, source]))
    assert [page.page_idx for page in out.pages] == list(range(7))
    assert all(page.page is image for page, image in zip(out.pages[:2], in_memory))
    assert [page._page.source.files for page in out.pages[2:]] == [[file] for file in source.files]
    # pickling a page of the lazy part leaves the in-memory pages out
    assert len(pickle.dumps(out.pages[2])) < len(pickle.dumps(in_memory[0]))

    # a page that cannot be decoded (valid header, corrupted content) is only detected while processing
    (tmp_path / "page_2.png").write_bytes((tmp_path / "page_0.png").read_bytes()[:60])
    source = DocumentFile.from_images(tmp_path, lazy=True)
    stream = predictor.stream(source)
    # the error is raised at its position, once the pages before it are yielded (even within the same chunk)
    assert [next(stream).page_idx for _ in range(2)] == [0, 1]
    with pytest.raises(PageDecodeError, match="page_2.png"):
        next(stream)
    with pytest.raises(PageDecodeError, match="page_2.png"):
        predictor(source)
    # or skipped: the other pages keep their index in the input, and their results
    skipped = []
    out = predictor(source, on_error=lambda page_idx, error: skipped.append((page_idx, type(error))))
    assert type(out) is doc_cls
    assert [page.page_idx for page in out.pages] == [0, 1, 3, 4]
    assert skipped == [(2, PageDecodeError)]
    expected = _value_predictor(predictor_cls)(pages).export()["pages"]
    assert [page.export() for page in out.pages] == [expected[idx] for idx in (0, 1, 3, 4)]
    assert all(np.array_equal(page.page, pages[page.page_idx]) for page in out.pages)
    # with a warning, in slices of the source as well
    with caplog.at_level(logging.WARNING, logger="doctr"):
        assert [page.page_idx for page in predictor.stream(source[1:], on_error="skip")] == [0, 2, 3]
    assert "page_2.png" in caplog.text
    with pytest.raises(ValueError, match="on_error"):
        next(predictor.stream(source, on_error="ignore"))
    with pytest.raises(ValueError, match="on_error"):
        predictor(pages, on_error="ignore")


def test_predictors_stream_early_exit_stops_decoding():
    """Stopping a stream early does not wait for the next chunk to be fully decoded in the background"""
    pages = _value_pages(4)
    decoded = []
    closed = threading.Event()

    def _slow_pages():
        try:
            for idx in range(1000):
                time.sleep(0.02)
                decoded.append(idx)
                yield pages[idx % len(pages)]
        finally:
            closed.set()

    predictor = _value_predictor(OCRPredictor, page_chunk_size=8)
    stream = predictor.stream(_slow_pages())
    first = next(stream)
    assert first.page_idx == 0
    stream.close()
    # the first chunk (8 pages), plus at most the pages decoded ahead before the stop
    assert len(decoded) < 16
    # no page is decoded after the stream is closed, and the input is closed
    count = len(decoded)
    time.sleep(0.1)
    assert len(decoded) == count
    assert closed.is_set()
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("doctr-prefetch")]


def test_predictors_prefetch_only_lazy_inputs(tmp_path, monkeypatch):
    """In-memory inputs are chunked directly: only lazy sources and iterators are prefetched in a background thread"""
    from doctr.utils import multithreading

    calls = []
    _prefetch = multithreading.prefetch

    def _recording_prefetch(seq, enabled=True):
        calls.append(enabled)
        return _prefetch(seq, enabled=enabled)

    # `stream` consumes its input through `prefetch_chunks`
    monkeypatch.setattr(multithreading, "prefetch", _recording_prefetch)

    pages = _value_pages(5)
    for idx, page in enumerate(pages):
        cv2.imwrite(str(tmp_path / f"page_{idx}.png"), page)
    predictor = _value_predictor(OCRPredictor, page_chunk_size=2)
    expected = _value_predictor(OCRPredictor)(pages).export()

    for in_memory in (pages, tuple(pages)):
        # processed in a single pass
        calls.clear()
        assert predictor(in_memory).export() == expected
        assert calls == []
        # or chunked, without decoding ahead
        assert [page.export() for page in predictor.stream(in_memory)] == expected["pages"]
        assert calls == [False]

    for lazy in (iter(pages), DocumentFile.from_images(tmp_path, lazy=True)):
        calls.clear()
        assert predictor(lazy).export() == expected
        assert calls == [True]

    # explicitly disabled
    calls.clear()
    list(predictor.stream(iter(pages), prefetch_pages=False))
    assert calls == [False]


def test_predictors_lazy_source_transformed_pages(tmp_path):
    """Pages modified by the pipeline (e.g. straightened) cannot be read again from the source: they keep their
    transformed image, exactly as for in-memory inputs"""

    class _TransformingPredictor(OCRPredictor):
        def _predict_pages(self, pages, **kwargs):
            out = super()._predict_pages(pages, **kwargs)
            for page in out.pages:
                page.page = np.ascontiguousarray(page.page[::-1])
            return out

    pages = _value_pages(3)
    pages[1][:10] = 255
    for idx, page in enumerate(pages):
        cv2.imwrite(str(tmp_path / f"page_{idx}.png"), page)

    predictor = _TransformingPredictor(_ValueDetPredictor(), _ValueRecoPredictor(), page_chunk_size=2)
    out = predictor(DocumentFile.from_images(tmp_path, lazy=True))
    assert all(type(page._page) is np.ndarray for page in out.pages)
    assert all(np.array_equal(page.page, image[::-1]) for page, image in zip(out.pages, pages))
    # same pages as an in-memory run
    eager = predictor(pages)
    assert all(np.array_equal(lazy.page, ref.page) for lazy, ref in zip(out.pages, eager.pages))


def test_predictors_invalid_page_chunk_size():
    for predictor_cls in (OCRPredictor, KIEPredictor):
        with pytest.raises(ValueError):
            _value_predictor(predictor_cls, page_chunk_size=0)


@pytest.mark.parametrize("straighten_pages", [False, True])
def test_ocr_predictor_lazy_pdf(mock_pdf, straighten_pages):
    predictor = models.ocr_predictor(
        "db_mobilenet_v3_large",
        "crnn_mobilenet_v3_small",
        pretrained=True,
        straighten_pages=straighten_pages,
        page_chunk_size=1,
    )
    lazy = predictor(DocumentFile.from_pdf(mock_pdf, lazy=True))
    # A list is processed in a single pass, a lazy source chunk by chunk (here page by page): the models then see
    # other batches, which can shift the scores by floating point noise (e.g. `objectness_score` around 1e-8).
    # The reference is therefore the list processed the same way.
    eager = Document(pages=list(predictor.stream(DocumentFile.from_pdf(mock_pdf))))

    assert lazy.export() == eager.export()
    assert lazy.render() == eager.render()
    assert all(np.array_equal(lazy_page.page, page.page) for lazy_page, page in zip(lazy.pages, eager.pages))
    assert len(lazy.export_as_markdown(images="embedded")) > 0


def _small_inputs(model, size=256):
    """Run a page-level model on small inputs (a copy of its config): chunking does not depend on the input size"""
    model.cfg = {**model.cfg, "input_shape": (3, size, size)}
    return model


def _standalone_predictor(name, **kwargs):
    """Untrained standalone predictors, small batches so that chunks span several of them"""
    if name == "detection":
        model = detection.fast_tiny(pretrained=False, pretrained_backbone=False)
        return detection_predictor(_small_inputs(model), batch_size=2, **kwargs)
    if name == "recognition":
        return recognition_predictor(
            recognition.crnn_mobilenet_v3_small(pretrained=False, pretrained_backbone=False), batch_size=2, **kwargs
        )
    if name == "layout":
        return layout_predictor(_small_inputs(layout.lw_detr_s(pretrained=False)), batch_size=2, **kwargs)
    if name == "table":
        from doctr.models.table_structure import tablecenternet

        return table_predictor(_small_inputs(tablecenternet(pretrained=False)), batch_size=2, **kwargs)
    if name == "page_orientation":
        return page_orientation_predictor(mobilenet_v3_small_page_orientation(pretrained=False), batch_size=2, **kwargs)
    return crop_orientation_predictor(mobilenet_v3_small_crop_orientation(pretrained=False), batch_size=2, **kwargs)


def _same_output(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_output(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same_output(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize(
    "name", ["detection", "recognition", "layout", "table", "page_orientation", "crop_orientation"]
)
def test_standalone_predictors_lazy_inputs(tmp_path, name):
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 255, (40 + 10 * idx, 60 + 15 * idx, 3), dtype=np.uint8) for idx in range(5)]
    for idx, image in enumerate(images):
        cv2.imwrite(str(tmp_path / f"{idx}.png"), image[..., ::-1])

    predictor = _standalone_predictor(name, chunk_size=3)
    # chunks are rounded up to a multiple of the batch size: 4 images, i.e. 2 full batches of 2
    assert predictor.chunk_size == 3
    reference = predictor._predict(images)

    # lazy page sources, slices, generators and long lists are processed chunk by chunk, with the same predictions
    source = DocumentFile.from_images(tmp_path, lazy=True)
    assert _same_output(predictor(source), reference)
    assert _same_output(predictor(image for image in images), reference)
    assert _same_output(predictor(images), reference)
    assert _same_output(predictor(tuple(images[:2])), predictor._predict(images[:2]))
    sliced = predictor(source[1:4])
    expected = predictor._predict(images[1:4])
    assert _same_output(sliced, expected)

    # empty inputs
    empty = predictor(DocumentFile.from_images([], lazy=True))
    assert _same_output(empty, predictor([]))

    with pytest.raises(ValueError, match="chunk_size"):
        _standalone_predictor(name, chunk_size=0)


# Defer the CUDA check until pytest runs the test. Probing on import can start a driver thread
# in the worker coordinator and prevent it from forking on Linux.
_requires_cuda = pytest.mark.skipif("not torch.cuda.is_available()", reason="needs CUDA")
_parallel_devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_requires_cuda)])


@_parallel_devices
@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
def test_parallel_pages(predictor_cls, device):
    predictor = predictor_cls(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    ).to(device)
    images = _value_pages(5)
    reference = list(predictor.stream(images))
    threads = torch.get_num_threads()
    for workers in (0, 1):
        assert predictor(images).export() == predictor(images, workers=workers).export()
        assert torch.get_num_threads() == threads
    # Local save hooks cannot be pickled. They belong to the caller, even after worker inference.
    saved = []
    handle = predictor.register_state_dict_pre_hook(lambda module, *_: saved.append(module))
    post = predictor.det_predictor.model.postprocessor
    assert not predictor.det_predictor.model.exportable
    before = set(mp.active_children())
    stream = predictor.stream(iter(images), workers=2)
    first = next(stream)
    assert first.page is images[0]
    assert set(mp.active_children()) - before
    assert torch.get_num_threads() == threads
    pages = [first, *stream]
    assert [page.export() for page in pages] == [page.export() for page in reference]
    assert all(page.page is image for page, image in zip(pages, images, strict=True))
    assert predictor.det_predictor.model.postprocessor is post
    assert not saved
    predictor.state_dict()
    assert saved == [predictor]
    handle.remove()
    assert not predictor.det_predictor.model.exportable
    assert not set(mp.active_children()) - before
    for invalid in (-1, 1.5, True, np.int64(2)):
        with pytest.raises(ValueError, match="workers"):
            predictor(images, workers=invalid)


def test_parallel_worker_warning():
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    images = _value_pages(4)
    reference = [page.export() for page in predictor.stream(images)]
    with pytest.warns(models.PageWorkerWarning, match="fewer page chunks") as caught:
        pages = predictor(images, workers=3).pages
    assert len(caught) == 1 and caught[0].filename == __file__
    assert [page.export() for page in pages] == reference
    source = DocumentFile.from_images([cv2.imencode(".png", images[0])[1].tobytes()], lazy=True)
    with pytest.warns(models.PageWorkerWarning, match="one chunk") as caught:
        predictor(source, workers=2)
    assert len(caught) == 1 and caught[0].filename == __file__

    with warnings.catch_warnings():
        warnings.simplefilter("error", models.PageWorkerWarning)
        assert not predictor([], workers=3).pages
        for workers in (0, 1):
            assert predictor(images[:2], workers=workers).export() == predictor(images[:2]).export()

        # A caller can catch the warning before any workers start, even with a per-call chunk size.
        stream = predictor.stream(images, page_chunk_size=4, workers=3)
        with pytest.raises(models.PageWorkerWarning, match="one chunk"):
            next(stream)

    # Passing more pages would not help if the configuration itself disables workers.
    with pytest.warns(models.PageWorkerWarning, match="prefetch_pages=False") as caught:
        list(predictor.stream(images[:2], workers=3, prefetch_pages=False))
    assert len(caught) == 1 and caught[0].filename == __file__


@pytest.mark.parametrize("kind, stream", [("tuple", False), ("array", True), ("mixed", True)])
def test_parallel_inputs(kind, stream, mock_pdf, tmp_path):
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    if kind == "mixed":

        class CroppedImages(ImageSource):
            def _load(self, idx):
                return super()._load(idx)[:30]

        # A local renderer is valid but cannot be pickled into a spawned process.
        def render(*args, **kwargs):
            return pdfium.PdfBitmap.new_native(*args, **kwargs)

        path = tmp_path / "page.png"
        cv2.imwrite(str(path), _value_pages(1)[0])
        inputs = ConcatSource([
            CroppedImages([path]),
            DocumentFile.from_pdf(mock_pdf, lazy=True, scale=0.1),
            DocumentFile.from_images([path, path.read_bytes()], lazy=True, output_size=(52, 75)),
            DocumentFile.from_pdf(Path(mock_pdf).read_bytes(), lazy=True, scale=0.1, bitmap_maker=render),
            _value_pages(1),
        ])[::-1]
        decoded = list(_parallel._decode(list(_parallel._inputs(inputs))))
        assert all(np.array_equal(page, expected) for page, expected in zip(decoded, inputs, strict=True))
    elif kind == "tuple":
        inputs = tuple(_value_pages(5))
    else:
        inputs = np.stack([image[:60] for image in _value_pages(5)])

    expected = [page.export() for page in predictor.stream(inputs)]
    result = list(predictor.stream(inputs, workers=2)) if stream else predictor(inputs, workers=2).pages
    assert [page.export() for page in result] == expected
    assert [page.page_idx for page in result] == list(range(len(inputs)))
    assert all(np.array_equal(page.page, inputs[page.page_idx]) for page in result)


def test_parallel_generator_waits_for_prediction():
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=1
    )
    received = threading.Event()

    def frames():
        first, second = _value_pages(2)
        yield first
        # A live source may need the previous prediction before producing the next frame.
        assert received.wait(timeout=20)
        yield second

    stream = predictor.stream(frames(), workers=2)
    assert next(stream).page_idx == 0
    received.set()
    assert [page.page_idx for page in stream] == [1]


@pytest.mark.parametrize(
    "register", [nn.modules.module.register_module_forward_hook, nn.modules.module.register_module_forward_pre_hook]
)
def test_parallel_global_hooks(register):
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    calls = []

    def observe(module, args, *output):
        if isinstance(module, DetectionPredictor):
            calls.append(len(args[0]))

    with register(observe), pytest.warns(models.PageWorkerWarning, match="global forward hooks.*Ignoring workers=2"):
        predictor(_value_pages(5), workers=2)
    assert calls == [5]


def test_parallel_model_client():
    # Simulate the model replies in the caller, including reuse of the shared detection buffer.
    detector = _parallel._ModelClient("det_predictor", _standalone_predictor("detection").model)
    detector.pipe = Mock()
    detector.pipe.recv.return_value = torch.Size((1, 1, 16, 16))
    batch = torch.zeros(1, 3, 16, 16)
    result = detector(batch, return_model_output=True)
    assert detector.pipe.send.call_args.args[0].buffer is detector.buffer
    assert list(result["preds"][0]) == detector.class_names
    detector(batch.fill_(1))
    assert detector.pipe.send.call_args.args[0].buffer is None
    assert torch.equal(result["out_map"], torch.zeros(1, 1, 16, 16))

    recognizer = _parallel._ModelClient("reco_predictor", _standalone_predictor("recognition").model)
    recognizer.pipe = Mock()
    recognizer.pipe.recv.return_value = (np.array([[0, 0, 1]]), np.ones((1, 3)))
    assert recognizer(batch)["preds"] == [(recognizer.decoder.vocab[:2], 1.0)]

    other = _parallel._ModelClient("font_style_predictor", nn.Identity())
    other.pipe = Mock()
    other.pipe.recv.return_value = torch.tensor([1])
    assert other(batch) is other.pipe.recv.return_value


@_parallel_devices
def test_parallel_multiclass_maps(device):
    # Four probability maps need more space than the three input channels.
    model = detection.fast_tiny(pretrained=False, pretrained_backbone=False, class_names=["a", "b", "c", "d"])
    model.postprocessor.bin_thresh = model.postprocessor.box_thresh = 0.0
    predictor = KIEPredictor(
        detection_predictor(_small_inputs(model, 128), batch_size=2, assume_straight_pages=False),
        _standalone_predictor("recognition"),
        assume_straight_pages=False,
        detect_orientation=True,
        disable_page_orientation=True,
        disable_crop_orientation=True,
        page_chunk_size=3,
    )
    predictor.page_orientation_predictor = _standalone_predictor("page_orientation")
    predictor.to(device)
    # Each worker reuses the buffer for batches of two and one. Compare identical chunk boundaries.
    images = _value_pages(7)
    reference = [page.export() for page in predictor.stream(images)]
    result = predictor(images, workers=2)
    assert [page.export() for page in result.pages] == reference


@_parallel_devices
@pytest.mark.parametrize("arch", ["parseq", "viptr_tiny"])
def test_parallel_recognition(device, arch):
    det = _standalone_predictor("detection")
    # Ensure untrained weights produce a crop on each page so the recognizer runs.
    det.model.postprocessor.bin_thresh = det.model.postprocessor.box_thresh = 0.0
    reco = recognition_predictor(recognition.__dict__[arch](pretrained=False, pretrained_backbone=False), batch_size=2)
    predictor = OCRPredictor(det, reco, page_chunk_size=2)
    predictor.font_style_predictor = models.font_style_predictor(pretrained=False)
    predictor.to(device)
    images = _value_pages(5)
    reference = [page.export() for page in predictor.stream(images)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", models.PageWorkerWarning)
        result = predictor(images, workers=2)
    assert [page.export() for page in result.pages] == reference


def test_parallel_page_errors(tmp_path):
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    images = [cv2.imencode(".png", page)[1].tobytes() for page in _value_pages(5)]
    # The caller reads bytes, while a worker decodes the path with a valid header and truncated data.
    path = tmp_path / "corrupted.png"
    path.write_bytes(images[3][:60])
    images[1], images[3] = b"corrupted", path
    source = DocumentFile.from_images(images, lazy=True)
    before = set(mp.active_children())
    stream = predictor.stream(source, workers=2)
    assert next(stream).page_idx == 0
    with pytest.raises(PageDecodeError) as error:
        next(stream)
    assert isinstance(error.value.__cause__, ValueError)
    assert not set(mp.active_children()) - before

    skipped = []
    result = predictor(source, workers=2, on_error=lambda idx, exc: skipped.append((idx, exc)))
    assert [(idx, type(exc)) for idx, exc in skipped] == [(1, PageDecodeError), (3, PageDecodeError)]
    assert "ValueError" in skipped[1][1].__notes__[0]
    assert [page.page_idx for page in result.pages] == [0, 2, 4]
    assert np.array_equal(result.pages[1].page, source[2])
    assert result.export() == predictor(source, on_error="skip").export()
    unreadable = DocumentFile.from_images([b"bad", b"bad", images[0]], lazy=True)
    assert [page.page_idx for page in predictor.stream(unreadable, workers=2, on_error="skip")] == [2]

    with pytest.raises(ValueError, match="incorrect input shape"):
        predictor([*_value_pages(4), np.zeros((2, 2))], workers=2)
    assert not set(mp.active_children()) - before


def test_parallel_close_releases_input():
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    closed = threading.Event()

    def source():
        try:
            yield from _value_pages(20)
        finally:
            closed.set()

    pages = source()  # Keep a reference so garbage collection cannot hide a missing close.
    before = set(mp.active_children())
    stream = predictor.stream(pages, workers=2)
    assert next(stream).page_idx == 0
    assert not closed.is_set()
    stream.close()
    assert closed.is_set()
    assert not set(mp.active_children()) - before


def test_parallel_iterator_failure():
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )

    def broken(n):
        yield from _value_pages(n)
        raise RuntimeError("unavailable frame")

    # Deliver only full chunks before the iterator fails, as in the sequential path.
    for count in (1, 3):
        stream = predictor.stream(broken(count), workers=2)
        if count == 3:
            assert [next(stream).page_idx, next(stream).page_idx] == [0, 1]
        with pytest.raises(RuntimeError, match="unavailable frame"):
            next(stream)


@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
@pytest.mark.parametrize("inplace", [False, True])
def test_parallel_compiled_models(predictor_cls, inplace):
    predictor = predictor_cls(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    if inplace:
        predictor.det_predictor.model.compile(backend="eager")
    else:
        predictor.det_predictor.model = torch.compile(predictor.det_predictor.model, backend="eager")
    pages = _value_pages(3)
    reference = predictor(pages).export()
    with pytest.warns(models.PageWorkerWarning, match="compiled module.*Ignoring workers=2"):
        assert predictor(pages, workers=2).export() == reference


@_requires_cuda
@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
def test_parallel_bfloat16(predictor_cls):
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("needs native BF16 support")
    det = _standalone_predictor("detection")
    det.model.postprocessor.bin_thresh = det.model.postprocessor.box_thresh = 0.0
    predictor = predictor_cls(det, _standalone_predictor("recognition"), page_chunk_size=2).cuda().bfloat16()
    images = _value_pages(5)
    reference = [page.export() for page in predictor.stream(images)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", models.PageWorkerWarning)
        assert [page.export() for page in predictor.stream(images, workers=2)] == reference


def test_parallel_unsupported_configuration(monkeypatch):
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    images = _value_pages(3)
    # Raising on the warning must prevent inference and worker startup.
    with warnings.catch_warnings():
        warnings.simplefilter("error", models.PageWorkerWarning)
        with pytest.raises(ValueError, match="chunk size"):
            next(predictor.stream(images, workers=2, page_chunk_size=0))
        with pytest.raises(models.PageWorkerWarning, match="extra model arguments"):
            predictor(images, workers=2, custom=True)
        with monkeypatch.context() as patch:
            patch.setattr(predictor, "straighten_pages", True)
            with pytest.raises(models.PageWorkerWarning, match="straightening"):
                predictor(images, workers=2)
        with monkeypatch.context() as patch:
            patch.setattr(mp, "current_process", lambda: SimpleNamespace(daemon=True))
            with pytest.raises(models.PageWorkerWarning, match="daemonic"):
                predictor(images, workers=2)
        with monkeypatch.context() as patch:
            patch.setattr(sys.modules["__main__"], "__file__", "<stdin>", raising=False)
            with pytest.raises(models.PageWorkerWarning, match="interactive"):
                predictor(images, workers=2)
        with torch.autocast("cpu"), pytest.raises(models.PageWorkerWarning, match="mixed precision"):
            predictor(images, workers=2)
        det = predictor.det_predictor.model
        det.half()
        with pytest.raises(models.PageWorkerWarning, match="detector precision"):
            predictor(images, workers=2)
        det.float().exportable = True
        with pytest.raises(models.PageWorkerWarning, match="export mode"):
            predictor(images, workers=2)
        det.exportable = False
        det.feat_extractor.train()
        with pytest.raises(models.PageWorkerWarning, match="training mode"):
            predictor(images, workers=2)


@_parallel_devices
def test_parallel_model_error(device, monkeypatch):
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    ).to(device)
    images = _value_pages(5)
    before = set(mp.active_children())
    # Only the last chunk has one page. Other chunks may still have outstanding model requests.
    detector = predictor.det_predictor.model
    forward = type(detector).forward

    def fail_last(model, batch, **kwargs):
        if len(batch) == 1:
            raise RuntimeError("detection failed")
        return forward(model, batch, **kwargs)

    monkeypatch.setattr(type(detector), "forward", fail_last)
    stream = predictor.stream(images, workers=2)
    assert [next(stream).page_idx for _ in range(4)] == list(range(4))
    with pytest.raises(RuntimeError, match="detection failed"):
        next(stream)
    assert not set(mp.active_children()) - before


class _WorkerStartMethod(nn.Module):
    detect_language = True

    def _predict_chunk(self, items):
        return [SimpleNamespace(method=mp.get_start_method(), seed=DetectorFactory.seed)]


@pytest.mark.skipif(sys.platform != "linux" or not Path("/proc/self/task").is_dir(), reason="needs Linux procfs")
def test_parallel_linux_fork(monkeypatch):
    # NumPy would normally start BLAS threads on import, preventing the pool from forking.
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    monkeypatch.setattr(DetectorFactory, "seed", 0)
    with _parallel._workers(_WorkerStartMethod(), 2) as pipes:
        results = list(_parallel._run_chunks(pipes, {}, [0, 1], 1))
        assert [pages[0].method for _, _, pages in results] == ["fork", "fork"]
        assert [pages[0].seed for _, _, pages in results] == [0, 0]
        assert os.environ["OPENBLAS_NUM_THREADS"] == "4"


def test_parallel_startup_failure(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)

    def fail_start(process):
        if sys.platform == "linux":
            assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "1"
        raise OSError("cannot start pool")

    monkeypatch.setattr(mp.get_context("spawn").Process, "start", fail_start)
    with pytest.raises(OSError, match="cannot start pool"), _parallel._workers(nn.Identity(), 2):
        pytest.fail("unreachable")
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert "MKL_NUM_THREADS" not in os.environ


def test_parallel_pipe_errors():
    reader, writer = mp.Pipe(duplex=False)
    with reader, writer:
        writer.send("could not start second worker")
        with pytest.raises(RuntimeError, match="could not start second worker"):
            _parallel._wait_for_pool(reader)
        writer.close()
        with pytest.raises(RuntimeError, match="exited during startup"):
            _parallel._wait_for_pool(reader)

    reader, writer = mp.Pipe(duplex=False)
    with reader, writer:
        writer.send_bytes(b"bad pickle")
        with pytest.raises(RuntimeError, match="deserialize") as error:
            _parallel._receive(reader)
        assert isinstance(error.value.__cause__, pickle.UnpicklingError)
        reader.close()
        with pytest.raises(RuntimeError, match="worker exited"):
            _parallel._send(writer, [])


def test_parallel_reply_failure(monkeypatch):
    def fail_send(reply):
        raise RuntimeError("reply failed")

    monkeypatch.setattr(_parallel._Reply, "send", fail_send)
    parent, worker = mp.Pipe()
    with parent, worker:
        worker.send(_parallel._Batch("classifier", torch.Size([1, 1]), torch.zeros(1, 1)))
        # A reply failure must reach the iterator even if the worker has already queued a result.
        worker.send(["late result"])
        with pytest.raises(RuntimeError, match="reply failed"):
            next(_parallel._run_chunks((parent,), {"classifier": nn.Linear(1, 1)}, [0], 1))


class _ExitingWorker(nn.Module):
    def _predict_chunk(self, items):
        raise SystemExit(1)


def test_parallel_worker_exit():
    before = set(mp.active_children())
    with (
        pytest.raises(RuntimeError, match="worker exited unexpectedly"),
        _parallel._workers(_ExitingWorker(), 2) as pipes,
    ):
        next(_parallel._run_chunks(pipes, {}, [0], 1))
    assert not set(mp.active_children()) - before


def test_parallel_transfer_failure():
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    images = _value_pages(5)
    before = set(mp.active_children())
    # A lock fails during deepcopy. A local function only fails when the coordinator starts.
    predictor.cache = threading.Lock()
    with pytest.warns(models.PageWorkerWarning, match="Cannot transfer") as caught:
        assert predictor(images, workers=2).export() == predictor(images).export()
    assert caught[0].filename == __file__
    predictor.cache = lambda: None
    expected = [page.export() for page in predictor.stream(images)]
    with pytest.warns(models.PageWorkerWarning, match="Cannot transfer"):
        assert [page.export() for page in predictor.stream(iter(images), workers=2)] == expected
    assert not set(mp.active_children()) - before


def test_parallel_preprocessing():
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    images = _value_pages(5)
    pre = predictor.det_predictor.pre_processor
    normalize = pre.normalize
    calls = []
    for transform in (v2.Lambda(lambda x: calls.append(len(x)) or x), v2.RandomInvert()):
        pre.normalize = nn.Sequential(transform, normalize)
        with pytest.warns(models.PageWorkerWarning, match="preprocessing transforms"):
            predictor(images, workers=2)
    assert calls == [2, 2, 1]


def test_parallel_fallback():
    predictor = OCRPredictor(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    pages = _value_pages(5)
    reference = predictor(pages).export()
    calls = []
    handle = predictor.det_predictor.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))
    with pytest.warns(models.PageWorkerWarning, match="forward hooks.*Ignoring workers=2"):
        assert predictor(pages, workers=2).export() == reference
    assert calls == [5]
    handle.remove()

    class Custom(PreProcessor):
        def __call__(self, pages):
            calls.append(len(pages))
            return super().__call__(pages)

    original = predictor.det_predictor.pre_processor
    custom = Custom((64, 64), batch_size=original.batch_size)
    custom.resize, custom.normalize = original.resize, original.normalize
    predictor.det_predictor.pre_processor = custom
    with pytest.warns(models.PageWorkerWarning, match="custom module.*Ignoring workers=2"):
        assert predictor(pages, workers=2).export() == reference
    assert calls == [5, 5]


@pytest.mark.parametrize("predictor_cls", [OCRPredictor, KIEPredictor])
def test_parallel_custom_postprocessing(predictor_cls, monkeypatch):
    predictor = predictor_cls(
        _standalone_predictor("detection"), _standalone_predictor("recognition"), page_chunk_size=2
    )
    pages = _value_pages(5)
    reco = predictor.reco_predictor
    decoder = reco.model.postprocessor

    class CustomDecoder(CTCPostProcessor):
        def __call__(self, logits):
            return [("custom", 1.0)] * len(logits)

    for target, name, value in (
        (predictor, "doc_builder", lambda *args, builder=predictor.doc_builder, **kw: builder(*args, **kw)),
        (predictor.det_predictor.model.postprocessor, "bitmap_to_boxes", lambda *args, **kw: np.empty((0, 5))),
        (reco.model, "postprocessor", CustomDecoder(decoder.vocab)),
        (decoder, "ctc_best_path", lambda logits, **kwargs: [("custom", 1.0)] * len(logits)),
        (decoder, "confidence_aggregation", lambda scores: 0.5),
        (reco, "split_confidence_aggregation", lambda scores: 0.5),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            reference = predictor(pages).export()
            with pytest.warns(models.PageWorkerWarning, match="postprocessing.*Ignoring workers=2"):
                assert predictor(pages, workers=2).export() == reference


def test_parallel_hooks(monkeypatch):
    predictor = _value_predictor(OCRPredictor, page_chunk_size=2)
    images = _value_pages(5)
    calls = []
    predictor.add_hook(lambda boxes: calls.append(len(boxes)) or boxes)
    with pytest.warns(models.PageWorkerWarning, match="predictor hooks.*Ignoring workers=2"):
        predictor(images, workers=2)
    assert calls == [5]
    monkeypatch.setenv("DOCTR_MULTIPROCESSING_DISABLE", "TRUE")
    predictor(images, workers=2)
    assert calls == [5, 5]


def test_detection_predictor_lazy_inputs_return_maps(tmp_path):
    images = [np.full((50 + 10 * idx, 70, 3), 20 * idx, dtype=np.uint8) for idx in range(5)]
    for idx, image in enumerate(images):
        cv2.imwrite(str(tmp_path / f"{idx}.png"), image)
    predictor = _standalone_predictor("detection", chunk_size=2)

    preds, maps = predictor(DocumentFile.from_images(tmp_path, lazy=True), return_maps=True)
    ref_preds, ref_maps = predictor._predict(images, return_maps=True)
    assert _same_output(preds, ref_preds)
    assert len(maps) == 5 and all(np.array_equal(out, ref) for out, ref in zip(maps, ref_maps))


def test_standalone_predictor_chunk_size_defaults():
    # pages for page-level predictors (as `page_chunk_size` of the OCR predictor), many more of the much smaller crops
    assert _standalone_predictor("detection").chunk_size == 32
    assert _standalone_predictor("page_orientation").chunk_size == 32
    assert _standalone_predictor("recognition").chunk_size == 1024
    assert _standalone_predictor("crop_orientation").chunk_size == 1024
    assert page_orientation_predictor(disabled=True)([np.zeros((5, 5, 3), dtype=np.uint8)] * 3) == [
        [0, 0, 0],
        [0, 0, 0],
        [1.0, 1.0, 1.0],
    ]


def _skew_page(page: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a page by `angle` degrees (counter-clockwise) on a white background, keeping the whole page

    Returns:
        the rotated page, and the affine matrix mapping the pixels of the page to the rotated one
    """
    h, w = page.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(mat[0, 0]), abs(mat[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    mat[:, 2] += ((new_w - w) / 2, (new_h - h) / 2)
    return cv2.warpAffine(page, mat, (new_w, new_h), borderValue=(255, 255, 255)), mat


def _page_geometries(page: Page | KIEPage) -> dict[str, list[Any]]:
    """The geometries of every element type of a page"""
    if isinstance(page, KIEPage):
        return {
            "predictions": [pred.geometry for preds in page.predictions.values() for pred in preds],
            "layout": [region.geometry for region in page.layout],
        }
    lines = [line for block in page.blocks for line in block.lines]
    return {
        "words": [word.geometry for line in lines for word in line.words],
        "lines": [line.geometry for line in lines],
        "blocks": [block.geometry for block in page.blocks],
        "tables": [table.geometry for table in page.tables],
        "cells": [cell.geometry for table in page.tables for cell in table.cells],
        "formulas": [formula.geometry for formula in page.formulas],
        "layout": [region.geometry for region in page.layout],
    }


def _word_centers(page: Page) -> dict[str, np.ndarray]:
    """The relative centre of each word that occurs once on the page"""
    words = [
        (word.value, np.asarray(word.geometry).mean(axis=0))
        for block in page.blocks
        for line in block.lines
        for word in line.words
    ]
    counts = Counter(value for value, _ in words)
    return {value: center for value, center in words if counts[value] == 1}


@pytest.mark.parametrize("export_as_straight_boxes", [True, False])
@pytest.mark.parametrize("preserve_original_coords", [True, False])
@pytest.mark.parametrize("straighten_pages", [True, False])
@pytest.mark.parametrize("assume_straight_pages", [True, False])
def test_predictors_geometries_e2e(
    mock_document_page, assume_straight_pages, straighten_pages, preserve_original_coords, export_as_straight_boxes
):
    # The pretrained pipeline on a real page and the same page skewed by 5 degrees: every element type has the same
    # geometry format, and the coordinates are relative to the input image unless the pages are straightened
    # without preserving the original coordinates
    kwargs = dict(
        pretrained=True,
        assume_straight_pages=assume_straight_pages,
        straighten_pages=straighten_pages,
        preserve_original_coords=preserve_original_coords,
        export_as_straight_boxes=export_as_straight_boxes,
        detect_layout=True,
    )
    page = DocumentFile.from_images([mock_document_page])[0]
    skewed, mat = _skew_page(page, 5)
    num_points = 2 if assume_straight_pages or export_as_straight_boxes else 4
    input_frame = preserve_original_coords or not straighten_pages

    ocr_doc = models.ocr_predictor(**kwargs, detect_tables=True, detect_formulas=True)([page, skewed])
    kie_doc = models.kie_predictor(**kwargs)([page, skewed])
    for doc in (ocr_doc, kie_doc):
        # Every element type is found on the straight page
        assert all(len(geometries) > 0 for geometries in _page_geometries(doc.pages[0]).values())
        for out, img in zip(doc.pages, (page, skewed)):
            for name, geometries in _page_geometries(out).items():
                for geometry in geometries:
                    assert isinstance(geometry, tuple) and len(geometry) == num_points, name
                    assert all(type(c) is float and 0 <= c <= 1 for point in geometry for c in point), name
            # The coordinates are relative to the page held by the prediction
            assert out.dimensions == out.page.shape[:2]
            if input_frame:
                assert out.dimensions == img.shape[:2]
        json.dumps(doc.export())

    if input_frame:
        # The words of the skewed page are located where the skew moved the words of the straight page
        ref, out = _word_centers(ocr_doc.pages[0]), _word_centers(ocr_doc.pages[1])
        common = [value for value in ref if value in out]
        assert len(common) > 50
        (h, w), (skewed_h, skewed_w) = page.shape[:2], skewed.shape[:2]
        pts = np.array([ref[value] for value in common]) * (w, h)
        expected = np.column_stack([pts, np.ones(len(pts))]) @ mat.T / (skewed_w, skewed_h)
        errors = np.linalg.norm(expected - np.array([out[value] for value in common]), axis=1)
        assert np.median(errors) < 0.01
