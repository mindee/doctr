# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import math
from typing import Any, cast, overload

import numpy as np
import torch
from torch import nn
from torchvision.transforms import transforms as T

from doctr.transforms import Resize
from doctr.utils import Sample

__all__ = ["PreProcessor"]


def _torch_compatible(x: np.ndarray) -> np.ndarray:
    """Make an array readable by `torch.from_numpy`, which requires a writable buffer without negative strides.
    `np.ascontiguousarray` is not enough: it keeps a negative stride on an axis of size 1 (e.g. `np.rot90` of a crop
    of 1 pixel in height, as rectified crops can be), which numpy still considers contiguous."""
    if not x.flags.writeable or any(stride < 0 for stride in x.strides):
        return x.copy()
    return np.ascontiguousarray(x)


class PreProcessor(nn.Module):
    """Implements an abstract preprocessor object which performs casting, resizing, batching and normalization.

    Args:
        output_size: expected size of each page in format (H, W)
        batch_size: the size of page batches
        mean: mean value of the training distribution by channel
        std: standard deviation of the training distribution by channel
        **kwargs: additional arguments for the resizing operation
    """

    def __init__(
        self,
        output_size: tuple[int, int],
        batch_size: int,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (1.0, 1.0, 1.0),
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.resize = Resize(output_size, **kwargs)
        # Perform the division by 255 at the same time
        self.normalize = T.Normalize(mean, std)

    @overload
    def batch_inputs(
        self,
        samples: list[torch.Tensor],
    ) -> list[torch.Tensor]: ...

    @overload
    def batch_inputs(
        self,
        samples: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]: ...

    def batch_inputs(
        self, samples: list[torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Gather samples into batches for inference purposes

        Args:
            samples: list of samples of shape (C, H, W) or
                list of tuples of samples and masks of shape (C, H, W) and (1, H, W) respectively

        Returns:
            list of batched samples (*, C, H, W) or tuple of lists of batched samples and masks
        """
        num_batches = int(math.ceil(len(samples) / self.batch_size))

        if isinstance(samples[0], tuple):
            imgs, masks = zip(*samples)

            img_batches = [
                torch.stack(imgs[idx * self.batch_size : min((idx + 1) * self.batch_size, len(imgs))], dim=0)
                for idx in range(num_batches)
            ]

            mask_batches = [
                torch.stack(masks[idx * self.batch_size : min((idx + 1) * self.batch_size, len(masks))], dim=0)
                for idx in range(num_batches)
            ]

            return img_batches, mask_batches

        tensors = cast(list[torch.Tensor], samples)
        return [
            torch.stack(
                tensors[idx * self.batch_size : min((idx + 1) * self.batch_size, len(tensors))],
                dim=0,
            )
            for idx in range(num_batches)
        ]

    def sample_transforms(self, x: np.ndarray) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise AssertionError("expected list of 3D Tensors")
        if x.dtype not in (np.uint8, np.float32, np.float16):
            raise TypeError("unsupported data type for numpy.ndarray")
        tensor = torch.from_numpy(_torch_compatible(x)).permute(2, 0, 1)
        # Resizing
        if self.resize.return_padding_mask:
            sample = self.resize(Sample(image=tensor))
            tensor, mask = sample.image, sample.mask
        else:
            tensor = self.resize(Sample(image=tensor)).image
        # Data type
        if tensor.dtype == torch.uint8:
            tensor = tensor.to(dtype=torch.float32).div(255)
        else:
            tensor = tensor.to(dtype=torch.float32)

        return (tensor, mask) if self.resize.return_padding_mask else tensor

    def __call__(
        self, x: np.ndarray | list[np.ndarray]
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Prepare document data for model forwarding

        Args:
            x: list of images (np.array) or a single image (np.array) of shape (H, W, C)

        Returns:
            list of page batches (*, C, H, W) or tuple of lists of page batches and padding masks
        """
        # Input type check
        if isinstance(x, np.ndarray):
            if x.ndim != 4:
                raise AssertionError("expected 4D Tensor")
            if x.dtype not in (np.uint8, np.float32, np.float16):
                raise TypeError("unsupported data type for numpy.ndarray")
            tensor = torch.from_numpy(_torch_compatible(x)).permute(0, 3, 1, 2)

            # Resizing: the pages of an array share their shape, so they are resized (and padded) together, like
            # each page of a list. Contiguous like the stacked pages of a list (the permuted array is channels last),
            # so that the model computes exactly the same predictions
            sample = self.resize(Sample(image=tensor))
            tensor = sample.image.contiguous()
            # Data type
            if tensor.dtype == torch.uint8:
                tensor = tensor.to(dtype=torch.float32).div(255)
            else:
                tensor = tensor.to(dtype=torch.float32)
            # Batching, as for a list
            img_batches = list(tensor.split(self.batch_size))

            if self.resize.return_padding_mask:
                # The same padding mask for every page
                mask_batches = list(sample.mask.unsqueeze(0).repeat(x.shape[0], 1, 1).split(self.batch_size))

        elif isinstance(x, list) and all(isinstance(sample, np.ndarray) for sample in x):
            # Sample transform (to tensor, resize)
            samples: Any = [self.sample_transforms(sample) for sample in x]
            # Batching
            if self.resize.return_padding_mask:
                img_batches, mask_batches = self.batch_inputs(samples)
            else:
                img_batches = self.batch_inputs(samples)
        else:
            raise TypeError(f"invalid input type: {type(x)}")

        # Batch transforms (normalize)
        img_batches = [self.normalize(batch) for batch in img_batches]
        if self.resize.return_padding_mask:
            return img_batches, mask_batches
        return img_batches
