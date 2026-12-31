import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from doctr.utils.metrics import LocalizationConfusion, ObjectDetectionMetric, TableCellMetric, TextMatch


@pytest.mark.parametrize("task", ["recognition", "detection", "layout", "table"])
def test_evaluation_loss_with_short_last_batch(task, monkeypatch):
    # Each standalone evaluator imports its own sibling as "utils".
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    monkeypatch.setitem(sys.modules, "utils", import_module(f"references.{task}.utils"))
    evaluate = import_module(f"references.{task}.evaluate").evaluate

    box = np.array([[0.1, 0.2, 0.5, 0.6]], dtype=np.float32)
    logic = np.zeros((1, 4), dtype=np.int64)
    if task == "layout":
        target, pred, metric = {"text": box}, ([0], box, [1.0]), ObjectDetectionMetric()
    elif task == "table":
        target = {"cells": box, "logic": logic}
        pred, metric = {"polygons": box, "logical": logic}, TableCellMetric()
    elif task == "detection":
        target, pred, metric = box, {"text": np.column_stack((box, [1.0]))}, LocalizationConfusion()
    else:
        target, pred, metric = "abc", ("abc", 1.0), TextMatch()

    class Model(torch.nn.Module):
        class_names = ["text"]

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self, images, *args, **kwargs):
            return {"loss": images.mean() * self.weight, "preds": [pred] * len(images)}

    def batch(values):
        images = torch.tensor(values, dtype=torch.float32)
        if task == "layout":
            images = (images, torch.zeros_like(images, dtype=torch.bool))
        return images, [target] * len(values)

    loss, *_ = evaluate(Model(), [batch([1, 3]), batch([8])], torch.nn.Identity(), metric)
    assert loss == pytest.approx(4.0)
