# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import os
from typing import Any

import numpy as np
import torch

from doctr.io import read_img_as_tensor, tensor_from_numpy
from doctr.utils import Sample

from .base import _AbstractDataset, _VisionDataset

__all__ = ["AbstractDataset", "VisionDataset"]


class AbstractDataset(_AbstractDataset):
    """Abstract class for all datasets"""

    def _read_sample(self, index: int) -> tuple[torch.Tensor, Any]:
        img_name, target = self.data[index]

        # Check target
        if isinstance(target, dict):
            assert "boxes" in target, "Target should contain 'boxes' key"
            assert "labels" in target, "Target should contain 'labels' key"
        elif isinstance(target, tuple):
            assert len(target) == 2
            assert isinstance(target[0], str) or isinstance(target[0], np.ndarray), (
                "first element of the tuple should be a string or a numpy array"
            )
            assert isinstance(target[1], list), "second element of the tuple should be a list"
        else:
            assert isinstance(target, str) or isinstance(target, np.ndarray), (
                "Target should be a string or a numpy array"
            )

        # Read image
        img = (
            tensor_from_numpy(img_name, dtype=torch.float32)
            if isinstance(img_name, np.ndarray)
            else read_img_as_tensor(os.path.join(self.root, img_name), dtype=torch.float32)
        )

        # Each read of `self.data` returns a new target: the transforms can modify it in place
        return img, target

    @staticmethod
    def collate_fn(
        samples: list[Sample],
    ) -> tuple[torch.Tensor, list[Any]] | tuple[tuple[torch.Tensor, torch.Tensor], list[Any]]:
        _images = [s.image for s in samples]
        targets = [s.target for s in samples]

        _masks = [s.mask for s in samples if s.mask is not None]

        images = torch.stack(_images, dim=0)
        if _masks:
            masks = torch.stack(_masks, dim=0)
            return (images, masks), targets

        return images, targets


class VisionDataset(AbstractDataset, _VisionDataset):  # noqa: D101
    pass
