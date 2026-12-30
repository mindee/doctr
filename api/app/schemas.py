# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from typing import Any

from pydantic import BaseModel, Field


class KIEIn(BaseModel):
    det_arch: str = Field(default="db_resnet50", examples=["db_resnet50"])
    reco_arch: str = Field(default="crnn_vgg16_bn", examples=["crnn_vgg16_bn"])
    assume_straight_pages: bool = Field(default=True, examples=[True])
    preserve_aspect_ratio: bool = Field(default=True, examples=[True])
    detect_orientation: bool = Field(default=False, examples=[False])
    detect_language: bool = Field(default=False, examples=[False])
    detect_font_style: bool = Field(default=False, examples=[False])
    detect_layout: bool = Field(default=False, examples=[False])
    layout_arch: str = Field(default="lw_detr_s", examples=["lw_detr_s"])
    symmetric_pad: bool = Field(default=True, examples=[True])
    straighten_pages: bool = Field(default=False, examples=[False])
    det_bs: int = Field(default=2, examples=[2])
    reco_bs: int = Field(default=128, examples=[128])
    disable_page_orientation: bool = Field(default=False, examples=[False])
    disable_crop_orientation: bool = Field(default=False, examples=[False])
    bin_thresh: float | None = Field(default=None, examples=[0.3])
    box_thresh: float | None = Field(default=None, examples=[0.1])


class OCRIn(KIEIn, BaseModel):
    resolve_lines: bool = Field(default=True, examples=[True])
    resolve_blocks: bool = Field(default=False, examples=[False])
    paragraph_break: float = Field(default=0.035, examples=[0.035])
    detect_tables: bool = Field(default=False, examples=[False])
    detect_formulas: bool = Field(default=False, examples=[False])


class RecognitionIn(BaseModel):
    reco_arch: str = Field(default="crnn_vgg16_bn", examples=["crnn_vgg16_bn"])
    reco_bs: int = Field(default=128, examples=[128])


class DetectionIn(BaseModel):
    det_arch: str = Field(default="db_resnet50", examples=["db_resnet50"])
    assume_straight_pages: bool = Field(default=True, examples=[True])
    preserve_aspect_ratio: bool = Field(default=True, examples=[True])
    symmetric_pad: bool = Field(default=True, examples=[True])
    det_bs: int = Field(default=2, examples=[2])
    bin_thresh: float | None = Field(default=None, examples=[0.3])
    box_thresh: float | None = Field(default=None, examples=[0.1])


class RecognitionOut(BaseModel):
    name: str = Field(..., examples=["example.jpg"])
    value: str = Field(..., examples=["Hello"])
    confidence: float = Field(..., examples=[0.99])


class DetectionOut(BaseModel):
    name: str = Field(..., examples=["example.jpg"])
    geometries: list[list[float]] = Field(..., examples=[[0.0, 0.0, 0.0, 0.0]])


class OCRWord(BaseModel):
    value: str = Field(..., examples=["example"])
    geometry: list[float] = Field(..., examples=[[0.0, 0.0, 0.0, 0.0]])
    objectness_score: float = Field(..., examples=[0.99])
    confidence: float = Field(..., examples=[0.99])
    crop_orientation: dict[str, Any] = Field(..., examples=[{"value": 0, "confidence": None}])
    font_style: dict[str, dict[str, Any]] | None = Field(
        default=None,
        examples=[{"bold": {"value": True, "confidence": 0.98}, "family": {"value": "Lato", "confidence": 0.61}}],
    )


class OCRLine(BaseModel):
    geometry: list[float] = Field(..., examples=[[0.0, 0.0, 0.0, 0.0]])
    objectness_score: float = Field(..., examples=[0.99])
    words: list[OCRWord] = Field(
        ...,
        examples=[
            {
                "value": "example",
                "geometry": [0.0, 0.0, 0.0, 0.0],
                "objectness_score": 0.99,
                "confidence": 0.99,
                "crop_orientation": {"value": 0, "confidence": None},
            }
        ],
    )


class OCRBlock(BaseModel):
    geometry: list[float] = Field(..., examples=[[0.0, 0.0, 0.0, 0.0]])
    objectness_score: float = Field(..., examples=[0.99])
    lines: list[OCRLine] = Field(
        ...,
        examples=[
            {
                "geometry": [0.0, 0.0, 0.0, 0.0],
                "objectness_score": 0.99,
                "words": [
                    {
                        "value": "example",
                        "geometry": [0.0, 0.0, 0.0, 0.0],
                        "confidence": 0.99,
                        "crop_orientation": {"value": 0, "confidence": None},
                    }
                ],
            }
        ],
    )


class OCRPage(BaseModel):
    blocks: list[OCRBlock] = Field(
        ...,
        examples=[
            {
                "geometry": [0.0, 0.0, 0.0, 0.0],
                "objectness_score": 0.99,
                "lines": [
                    {
                        "geometry": [0.0, 0.0, 0.0, 0.0],
                        "objectness_score": 0.99,
                        "words": [
                            {
                                "value": "example",
                                "geometry": [0.0, 0.0, 0.0, 0.0],
                                "objectness_score": 0.99,
                                "confidence": 0.99,
                                "crop_orientation": {"value": 0, "confidence": None},
                            }
                        ],
                    }
                ],
            }
        ],
    )


class LayoutElementOut(BaseModel):
    type: str = Field(..., examples=["Title"])
    geometry: list[float] = Field(..., examples=[[0.0, 0.0, 0.0, 0.0]])
    confidence: float = Field(..., examples=[0.99])


class TableCellOut(BaseModel):
    value: str = Field(..., examples=["example"])
    geometry: list[float] = Field(..., examples=[[0.0, 0.0, 0.0, 0.0]])
    confidence: float = Field(..., examples=[0.99])
    row_start: int = Field(..., examples=[0])
    row_end: int = Field(..., examples=[0])
    col_start: int = Field(..., examples=[0])
    col_end: int = Field(..., examples=[0])
    objectness_score: float | None = Field(..., examples=[0.99])


class TableOut(BaseModel):
    num_rows: int = Field(..., examples=[2])
    num_cols: int = Field(..., examples=[2])
    geometry: list[float] = Field(..., examples=[[0.0, 0.0, 0.0, 0.0]])
    confidence: float = Field(..., examples=[0.99])
    cells: list[TableCellOut] = Field(
        ...,
        examples=[
            {
                "value": "example",
                "geometry": [0.0, 0.0, 0.0, 0.0],
                "confidence": 0.99,
                "row_start": 0,
                "row_end": 0,
                "col_start": 0,
                "col_end": 0,
                "objectness_score": 0.99,
            }
        ],
    )


class FormulaOut(BaseModel):
    value: str = Field(..., examples=["\\frac { a } { b }"])
    geometry: list[float] = Field(..., examples=[[0.0, 0.0, 0.0, 0.0]])
    confidence: float = Field(..., examples=[0.99])
    objectness_score: float | None = Field(..., examples=[0.99])


class OCROut(BaseModel):
    name: str = Field(..., examples=["example.jpg"])
    orientation: dict[str, float | None] = Field(..., examples=[{"value": 0.0, "confidence": 0.99}])
    language: dict[str, str | float | None] = Field(..., examples=[{"value": "en", "confidence": 0.99}])
    dimensions: tuple[int, int] = Field(..., examples=[(100, 100)])
    layout: list[LayoutElementOut] = Field(
        default=[],
        examples=[[{"type": "Title", "geometry": [0.0, 0.0, 0.0, 0.0], "confidence": 0.99}]],
    )
    tables: list[TableOut] = Field(
        default=[],
        examples=[
            [
                {
                    "num_rows": 2,
                    "num_cols": 2,
                    "geometry": [0.0, 0.0, 0.0, 0.0],
                    "confidence": 0.99,
                    "cells": [
                        {
                            "value": "example",
                            "geometry": [0.0, 0.0, 0.0, 0.0],
                            "confidence": 0.99,
                            "row_start": 0,
                            "row_end": 0,
                            "col_start": 0,
                            "col_end": 0,
                            "objectness_score": 0.99,
                        }
                    ],
                }
            ]
        ],
    )
    formulas: list[FormulaOut] = Field(
        default=[],
        examples=[
            [
                {
                    "value": "\\frac { a } { b }",
                    "geometry": [0.0, 0.0, 0.0, 0.0],
                    "confidence": 0.99,
                    "objectness_score": 0.99,
                }
            ]
        ],
    )
    items: list[OCRPage] = Field(
        ...,
        examples=[
            {
                "blocks": [
                    {
                        "geometry": [0.0, 0.0, 0.0, 0.0],
                        "objectness_score": 0.99,
                        "lines": [
                            {
                                "geometry": [0.0, 0.0, 0.0, 0.0],
                                "objectness_score": 0.99,
                                "words": [
                                    {
                                        "value": "example",
                                        "geometry": [0.0, 0.0, 0.0, 0.0],
                                        "objectness_score": 0.99,
                                        "confidence": 0.99,
                                        "crop_orientation": {"value": 0, "confidence": None},
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        ],
    )


class KIEElement(BaseModel):
    class_name: str = Field(..., examples=["example"])
    items: list[dict[str, str | list[float] | float | dict[str, Any] | None]] = Field(
        ...,
        examples=[
            {
                "value": "example",
                "geometry": [0.0, 0.0, 0.0, 0.0],
                "objectness_score": 0.99,
                "confidence": 0.99,
                "crop_orientation": {"value": 0, "confidence": None},
            }
        ],
    )


class KIEOut(BaseModel):
    name: str = Field(..., examples=["example.jpg"])
    orientation: dict[str, float | None] = Field(..., examples=[{"value": 0.0, "confidence": 0.99}])
    language: dict[str, str | float | None] = Field(..., examples=[{"value": "en", "confidence": 0.99}])
    dimensions: tuple[int, int] = Field(..., examples=[(100, 100)])
    layout: list[LayoutElementOut] = Field(
        default=[],
        examples=[[{"type": "Title", "geometry": [0.0, 0.0, 0.0, 0.0], "confidence": 0.99}]],
    )
    predictions: list[KIEElement] = Field(
        ...,
        examples=[
            {
                "class_name": "example",
                "items": [
                    {
                        "value": "example",
                        "geometry": [0.0, 0.0, 0.0, 0.0],
                        "objectness_score": 0.99,
                        "confidence": 0.99,
                        "crop_orientation": {"value": 0, "confidence": None},
                    }
                ],
            }
        ],
    )
