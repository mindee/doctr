# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import math
from collections.abc import Sequence
from typing import cast

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn.functional import interpolate, pad
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms import functional as F
from torchvision.transforms import transforms as T

from doctr.utils import Sample

from ..functional import perspective_sample, random_glare, random_lighting, random_shadow

__all__ = [
    "Resize",
    "GaussianNoise",
    "ChannelShuffle",
    "RandomHorizontalFlip",
    "RandomShadow",
    "RandomResize",
    "RandomPad",
    "GaussianBlur",
    "RandomGlare",
    "RandomLighting",
    "RandomPerspective",
    "RandomLowResolution",
    "JPEGCompression",
    "RandomColorCast",
]


class Resize(T.Resize):
    """Resize the input image to the given size

    >>> import torch
    >>> from doctr.transforms import Resize
    >>> from doctr.utils import Sample
    >>> transfo = Resize((64, 64), preserve_aspect_ratio=True, symmetric_pad=True)
    >>> out = transfo(Sample(image=torch.rand((3, 64, 64))))

    Args:
        size: output size in pixels, either a tuple (height, width) or a single integer for square images
        interpolation: interpolation mode to use for resizing, default is bilinear
        preserve_aspect_ratio: whether to preserve the aspect ratio of the image,
            if True, the image will be resized to fit within the target size while maintaining its aspect ratio
        symmetric_pad: whether to symmetrically pad the image to the target size,
            if True, the image will be padded equally on both sides to fit the target size
        pad: whether to pad the image to the target size when the aspect ratio is preserved, if False the image is
            only resized to fit within the target size (e.g. to augment it at this scale before padding it)
        return_padding_mask: whether to return a boolean mask alongside the image, with True on valid
            (image content) pixels and False on padded areas. This matches how masks propagate through the
            other transforms (padding and rotation fill new areas with False).
    """

    def __init__(
        self,
        size: int | tuple[int, int],
        interpolation=F.InterpolationMode.BILINEAR,
        preserve_aspect_ratio: bool = False,
        symmetric_pad: bool = False,
        pad: bool = True,
        return_padding_mask: bool = False,
    ) -> None:
        super().__init__(size if isinstance(size, (list, tuple)) else (size, size), interpolation, antialias=True)
        self.preserve_aspect_ratio = preserve_aspect_ratio
        self.symmetric_pad = symmetric_pad
        self.pad = pad
        self.return_padding_mask = return_padding_mask

    def _resize_target(
        self,
        target: np.ndarray,
        raw_shape: Sequence[int],
        final_shape: Sequence[int],
        symmetric_pad: bool = False,
        offset: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        """Resize the target boxes according to the resizing of the image and the padding if needed"""
        target = target.copy()

        if target.shape[1:] == (4,):
            if symmetric_pad:
                target[:, [0, 2]] = offset[0] + target[:, [0, 2]] * raw_shape[-1] / final_shape[-1]
                target[:, [1, 3]] = offset[1] + target[:, [1, 3]] * raw_shape[-2] / final_shape[-2]
            else:
                target[:, [0, 2]] *= raw_shape[-1] / final_shape[-1]
                target[:, [1, 3]] *= raw_shape[-2] / final_shape[-2]

        elif target.shape[1:] == (4, 2):
            if symmetric_pad:
                target[..., 0] = offset[0] + target[..., 0] * raw_shape[-1] / final_shape[-1]
                target[..., 1] = offset[1] + target[..., 1] * raw_shape[-2] / final_shape[-2]
            else:
                target[..., 0] *= raw_shape[-1] / final_shape[-1]
                target[..., 1] *= raw_shape[-2] / final_shape[-2]

        else:
            raise AssertionError("Boxes should be in the format (n_boxes, 4, 2) or (n_boxes, 4)")

        return np.clip(target, 0, 1)

    def forward(  # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        sample: Sample,
    ) -> Sample:
        img = sample.image
        target = sample.target
        mask = sample.mask

        # Resize mask alongside image if provided
        # Masks should use nearest interpolation to preserve label integrity
        resize_mask = mask is not None
        if resize_mask and mask is not None and mask.ndim == 2:
            mask = mask.unsqueeze(0)

        target_ratio = self.size[0] / self.size[1]
        actual_ratio = img.shape[-2] / img.shape[-1]

        if not self.preserve_aspect_ratio or (target_ratio == actual_ratio):
            # If we don't preserve the aspect ratio or the wanted aspect ratio is the same than the original one
            # We can use with the regular resize
            img = super().forward(img)

            if resize_mask and mask is not None:
                mask = F.resize(
                    mask,
                    self.size,
                    interpolation=F.InterpolationMode.NEAREST,
                    antialias=False,
                ).squeeze(0)

            if self.return_padding_mask:
                # No padding was added: every pixel is valid image content
                padding_mask = torch.ones(self.size, dtype=torch.bool, device=img.device)

            if target is not None:
                if self.return_padding_mask:
                    return sample.replace(image=img, target=target, mask=mask if resize_mask else padding_mask)
                return sample.replace(image=img, target=target, mask=mask if resize_mask else sample.mask)
            if self.return_padding_mask:
                return sample.replace(image=img, mask=mask if resize_mask else padding_mask)
            return sample.replace(image=img, mask=mask if resize_mask else sample.mask)

        else:
            # Resize
            # Multiply before dividing: an exact size is not truncated by a float error (e.g. 32 / (32 / 99) < 99)
            if actual_ratio > target_ratio:
                tmp_size = [self.size[0], max(int(self.size[0] * img.shape[-1] / img.shape[-2]), 1)]
            else:
                tmp_size = [max(int(self.size[1] * img.shape[-2] / img.shape[-1]), 1), self.size[1]]

            # Scale image
            img = F.resize(img, tmp_size, self.interpolation, antialias=True)

            if resize_mask and mask is not None:
                mask = F.resize(
                    mask,
                    tmp_size,
                    interpolation=F.InterpolationMode.NEAREST,
                    antialias=False,
                ).squeeze(0)

            raw_shape = img.shape[-2:]

            if not self.pad and self.return_padding_mask:
                # No padding: every pixel is valid image content
                padding_mask = torch.ones(tmp_size, dtype=torch.bool, device=img.device)

            if self.pad and isinstance(self.size, (tuple, list)):
                # Pad (inverted in pytorch)
                _pad = (0, self.size[1] - img.shape[-1], 0, self.size[0] - img.shape[-2])

                if self.symmetric_pad:
                    half_pad = (math.ceil(_pad[1] / 2), math.ceil(_pad[3] / 2))
                    _pad = (half_pad[0], _pad[1] - half_pad[0], half_pad[1], _pad[3] - half_pad[1])
                # Pad image
                img = pad(img, _pad)

                if resize_mask and mask is not None:
                    mask = pad(mask, _pad)

                if self.return_padding_mask:
                    # True on valid (image content) pixels, False on the padded borders
                    h, w = self.size
                    padding_mask = torch.zeros((h, w), dtype=torch.bool, device=img.device)
                    left, right, top, bottom = _pad
                    padding_mask[top : h - bottom, left : w - right] = True

            # In case boxes are provided, resize boxes if needed (for detection task if preserve aspect ratio)
            if target is not None:
                if self.pad and self.symmetric_pad:
                    offset = (
                        half_pad[0] / img.shape[-1],
                        half_pad[1] / img.shape[-2],
                    )
                else:
                    offset = (0, 0)

                if isinstance(target, (str, int, np.integer)) or (isinstance(target, np.ndarray) and target.ndim < 2):
                    # Special case for class targets (e.g. orientation, font style), which are not boxes to resize
                    pass
                elif isinstance(target, dict):
                    target = {
                        cls_name: self._resize_target(
                            arr,
                            raw_shape,
                            img.shape[-2:],
                            symmetric_pad=self.pad and self.symmetric_pad,
                            offset=offset,
                        )
                        for cls_name, arr in target.items()
                    }
                else:
                    target = self._resize_target(
                        target,
                        raw_shape,
                        img.shape[-2:],
                        symmetric_pad=self.pad and self.symmetric_pad,
                        offset=offset,
                    )

            if target is not None:
                if self.return_padding_mask:
                    return sample.replace(image=img, target=target, mask=mask if resize_mask else padding_mask)
                return sample.replace(image=img, target=target, mask=mask if resize_mask else sample.mask)
            if self.return_padding_mask:
                return sample.replace(image=img, mask=mask if resize_mask else padding_mask)
            return sample.replace(image=img, mask=mask if resize_mask else sample.mask)

    def __repr__(self) -> str:
        interpolate_str = self.interpolation.value
        _repr = f"output_size={self.size}, interpolation='{interpolate_str}'"
        if self.preserve_aspect_ratio:
            _repr += f", preserve_aspect_ratio={self.preserve_aspect_ratio}, symmetric_pad={self.symmetric_pad}"
            if not self.pad:
                _repr += ", pad=False"
        return f"{self.__class__.__name__}({_repr})"


class GaussianNoise(torch.nn.Module):
    """Adds Gaussian Noise to the input tensor

    >>> import torch
    >>> from doctr.transforms import GaussianNoise
    >>> from doctr.utils import Sample
    >>> transfo = GaussianNoise(0., 1.)
    >>> out = transfo(Sample(image=torch.rand((3, 224, 224))))

    Args:
        mean : mean of the gaussian distribution
        std : std of the gaussian distribution
    """

    def __init__(self, mean: float = 0.0, std: float = 1.0) -> None:
        super().__init__()
        self.std = std
        self.mean = mean

    def forward(self, sample: Sample) -> Sample:
        x = sample.image
        noise = self.mean + 2 * self.std * torch.rand(x.shape, device=x.device) - self.std
        if x.dtype == torch.uint8:
            image = (x + 255 * noise).round().clamp(0, 255).to(dtype=torch.uint8)
        else:
            image = (x + noise.to(dtype=x.dtype)).clamp(0, 1)
        return sample.replace(image=image)

    def extra_repr(self) -> str:
        return f"mean={self.mean}, std={self.std}"


class GaussianBlur(torch.nn.Module):
    """Apply Gaussian Blur to the input tensor

    >>> import torch
    >>> from doctr.transforms import GaussianBlur
    >>> from doctr.utils import Sample
    >>> transfo = GaussianBlur(sigma=(0.0, 1.0))
    >>> out = transfo(Sample(image=torch.rand((3, 224, 224))))

    Args:
        sigma : standard deviation range for the gaussian kernel
    """

    def __init__(self, sigma: tuple[float, float]) -> None:
        super().__init__()
        self.sigma_range = sigma

    def forward(self, sample: Sample) -> Sample:
        # Sample a random sigma value within the specified range
        sigma = torch.empty(1).uniform_(*self.sigma_range).item()

        # Apply Gaussian blur along spatial dimensions only (a zero sigma leaves the leading channel axis untouched)
        blurred = torch.tensor(
            gaussian_filter(
                sample.image.numpy(),
                sigma=(0.0,) * (sample.image.ndim - 2) + (sigma, sigma),
                mode="reflect",
                truncate=4.0,
            ),
            dtype=sample.image.dtype,
            device=sample.image.device,
        )
        return sample.replace(image=blurred)


class ChannelShuffle(torch.nn.Module):
    """Randomly shuffle channel order of a given image

    >>> import torch
    >>> from doctr.transforms import ChannelShuffle
    >>> from doctr.utils import Sample
    >>> transfo = ChannelShuffle()
    >>> out = transfo(Sample(image=torch.rand((3, 224, 224))))
    """

    def __init__(self):
        super().__init__()

    def forward(self, sample: Sample) -> Sample:
        # Get a random order
        chan_order = torch.rand(sample.image.shape[0]).argsort()
        return sample.replace(image=sample.image[chan_order])


class RandomHorizontalFlip(T.RandomHorizontalFlip):
    """Randomly flip the input image horizontally

    >>> import torch
    >>> from doctr.transforms import RandomHorizontalFlip
    >>> from doctr.utils import Sample
    >>> transfo = RandomHorizontalFlip(p=1.0)
    >>> out = transfo(Sample(image=torch.rand((3, 224, 224)), target=np.array([[0.1, 0.2, 0.3, 0.4]])))
    """

    def _flip_array(self, target):
        _target = target.copy()
        # Changing the relative bbox coordinates
        if target.shape[1:] == (4,):
            _target[:, ::2] = 1 - target[:, [2, 0]]
        else:
            _target[..., 0] = 1 - target[..., 0]
        return _target

    def forward(self, sample: Sample) -> Sample:  # ty: ignore[lost-keyword-for-regular-parameter]
        if torch.rand(1) < self.p:
            img = F.hflip(sample.image)
            mask = F.hflip(sample.mask) if sample.mask is not None else None

            target = sample.target
            if target is not None:
                if isinstance(target, dict):
                    target = {k: self._flip_array(v) for k, v in target.items()}
                else:
                    target = self._flip_array(target)

            return sample.replace(image=img, mask=mask, target=target)

        return sample


class RandomShadow(torch.nn.Module):
    """Adds random shade to the input image

    >>> import torch
    >>> from doctr.transforms import RandomShadow
    >>> from doctr.utils import Sample
    >>> transfo = RandomShadow((0., 1.))
    >>> out = transfo(Sample(image=torch.rand((3, 64, 64))))

    Args:
        opacity_range : minimum and maximum opacity of the shade
    """

    def __init__(self, opacity_range: tuple[float, float] | None = None) -> None:
        super().__init__()
        self.opacity_range = opacity_range if isinstance(opacity_range, tuple) else (0.2, 0.8)

    def __call__(self, sample: Sample) -> Sample:
        # Reshape the distribution
        try:
            if sample.image.dtype == torch.uint8:
                shadowed_image = (
                    (
                        255
                        * random_shadow(
                            sample.image.to(dtype=torch.float32) / 255,
                            self.opacity_range,
                        )
                    )
                    .round()
                    .clip(0, 255)
                    .to(dtype=torch.uint8)
                )
                return sample.replace(image=shadowed_image)
            else:
                shadowed_image = random_shadow(sample.image, self.opacity_range).clip(0, 1)
                return sample.replace(image=shadowed_image)
        except ValueError:  # pragma: no cover
            return sample

    def extra_repr(self) -> str:
        return f"opacity_range={self.opacity_range}"


class RandomResize(torch.nn.Module):
    """Randomly resize the input image and align corresponding targets

    >>> import torch
    >>> from doctr.transforms import RandomResize
    >>> from doctr.utils import Sample
    >>> transfo = RandomResize((0.3, 0.9), preserve_aspect_ratio=True, symmetric_pad=True, p=0.5)
    >>> out = transfo(Sample(image=torch.rand((3, 64, 64))))

    Args:
        scale_range: range of the resizing factor for width and height (independently)
        preserve_aspect_ratio: whether to preserve the aspect ratio of the image,
        given a float value, the aspect ratio will be preserved with this probability
        symmetric_pad: whether to symmetrically pad the image,
        given a float value, the symmetric padding will be applied with this probability
        p: probability to apply the transformation
    """

    def __init__(
        self,
        scale_range: tuple[float, float] = (0.3, 0.9),
        preserve_aspect_ratio: bool | float = False,
        symmetric_pad: bool | float = False,
        p: float = 0.5,
    ) -> None:
        super().__init__()
        self.scale_range = scale_range
        self.preserve_aspect_ratio = preserve_aspect_ratio
        self.symmetric_pad = symmetric_pad
        self.p = p
        self._resize = Resize

    def forward(
        self,
        sample: Sample,
    ) -> Sample:
        if torch.rand(1) < self.p:
            scale_h = np.random.uniform(*self.scale_range)
            scale_w = np.random.uniform(*self.scale_range)
            # A side scaled below one pixel is kept at one pixel, as an image can not be resized to zero pixels
            new_size = (
                max(1, int(sample.image.shape[-2] * scale_h)),
                max(1, int(sample.image.shape[-1] * scale_w)),
            )

            res = self._resize(
                new_size,
                preserve_aspect_ratio=self.preserve_aspect_ratio
                if isinstance(self.preserve_aspect_ratio, bool)
                else bool(torch.rand(1) <= self.preserve_aspect_ratio),
                symmetric_pad=self.symmetric_pad
                if isinstance(self.symmetric_pad, bool)
                else bool(torch.rand(1) <= self.symmetric_pad),
            )(sample)
            return res
        return sample

    def extra_repr(self) -> str:
        return f"scale_range={self.scale_range}, preserve_aspect_ratio={self.preserve_aspect_ratio}, symmetric_pad={self.symmetric_pad}, p={self.p}"  # noqa: E501


class RandomPad(torch.nn.Module):
    """Randomly pad the input image with its background color and align the corresponding targets

    Each side gets an independent padding, filled with the background color of the image (the median color of its
    border pixels: white for a rendered document, the paper color for a photo). Used for instance to teach a model to
    read the crops of layout regions with their margins.

    >>> import torch
    >>> from doctr.transforms import RandomPad
    >>> from doctr.utils import Sample
    >>> transfo = RandomPad(max_ratio=0.5, p=0.5)
    >>> out = transfo(Sample(image=torch.rand((3, 64, 256))))

    Args:
        max_ratio: maximum padding of each side, relative to the image height
        p: probability to apply the transformation
    """

    def __init__(self, max_ratio: float = 0.5, p: float = 0.5) -> None:
        super().__init__()
        if max_ratio < 0:
            raise ValueError("`max_ratio` must be non-negative")
        self.max_ratio = max_ratio
        self.p = p

    @staticmethod
    def _pad_target(target: np.ndarray, offset: tuple[int, int], size: tuple[int, int], new_size: tuple[int, int]):
        """Map relative boxes (N, 4) or polygons (N, 4, 2) of the image to the padded image"""
        if not ((target.ndim == 2 and target.shape[1] == 4) or (target.ndim == 3 and target.shape[1:] == (4, 2))):
            raise ValueError(f"expected relative boxes (N, 4) or polygons (N, 4, 2), got shape {target.shape}")
        (left, top), (h, w), (new_h, new_w) = offset, size, new_size
        out = target.astype(np.float32, copy=True)
        xs, ys = (out[..., [0, 2]], out[..., [1, 3]]) if out.ndim == 2 else (out[..., 0], out[..., 1])
        new_xs, new_ys = (left + xs * w) / new_w, (top + ys * h) / new_h
        if out.ndim == 2:
            out[..., [0, 2]], out[..., [1, 3]] = new_xs, new_ys
        else:
            out[..., 0], out[..., 1] = new_xs, new_ys
        return out

    def forward(self, sample: Sample) -> Sample:
        if torch.rand(1) >= self.p:
            return sample
        img = sample.image  # (C, H, W)
        _, h, w = img.shape
        top, bottom, left, right = (torch.rand(4) * self.max_ratio * h).long().tolist()
        new_h, new_w = top + h + bottom, left + w + right
        # Background color: the median color of the border pixels
        border = torch.cat([img[:, 0], img[:, -1], img[:, :, 0], img[:, :, -1]], dim=1)
        background = border.median(dim=1).values
        out = background[:, None, None].repeat(1, new_h, new_w)
        out[:, top : top + h, left : left + w] = img

        target = sample.target
        # Class targets (e.g. orientation, font style) are left unchanged
        if isinstance(target, np.ndarray) and target.ndim >= 2:
            target = self._pad_target(target, (left, top), (h, w), (new_h, new_w))
        elif isinstance(target, dict):
            target = {
                key: self._pad_target(value, (left, top), (h, w), (new_h, new_w))
                if isinstance(value, np.ndarray)
                else value
                for key, value in target.items()
            }
        # The padded areas are not valid image content
        mask = None if sample.mask is None else pad(sample.mask, (left, right, top, bottom), value=False)
        return sample.replace(image=out, target=target, mask=mask)

    def extra_repr(self) -> str:
        return f"max_ratio={self.max_ratio}, p={self.p}"


def _apply_float_photometric(sample: Sample, fn) -> Sample:
    """Run a photometric function expecting a float image in [0, 1] on a float or uint8 sample."""
    if sample.image.dtype == torch.uint8:
        out = (255 * fn(sample.image.to(dtype=torch.float32) / 255)).round().clip(0, 255).to(dtype=torch.uint8)
    else:
        out = fn(sample.image).clip(0, 1)
    return sample.replace(image=out)


class RandomGlare(torch.nn.Module):
    """Adds soft bright reflections to the image, like a light source mirrored on a photographed screen or a
    glossy sheet

    >>> import torch
    >>> from doctr.transforms import RandomGlare
    >>> from doctr.utils import Sample
    >>> transfo = RandomGlare((0.2, 0.7))
    >>> out = transfo(Sample(image=torch.rand((3, 64, 64))))

    Args:
        opacity_range: minimum and maximum strength of the reflections
        num_spots: minimum and maximum number of reflections
    """

    def __init__(self, opacity_range: tuple[float, float] | None = None, num_spots: tuple[int, int] = (1, 3)) -> None:
        super().__init__()
        self.opacity_range = opacity_range if isinstance(opacity_range, tuple) else (0.2, 0.7)
        self.num_spots = num_spots

    def __call__(self, sample: Sample) -> Sample:
        return _apply_float_photometric(sample, lambda img: random_glare(img, self.opacity_range, self.num_spots))

    def extra_repr(self) -> str:
        return f"opacity_range={self.opacity_range}, num_spots={self.num_spots}"


class RandomLighting(torch.nn.Module):
    """Multiplies the image by a smooth low-frequency brightness field: uneven lighting, the shading of a crumpled
    or curved sheet, vignetting

    >>> import torch
    >>> from doctr.transforms import RandomLighting
    >>> from doctr.utils import Sample
    >>> transfo = RandomLighting((0.1, 0.4))
    >>> out = transfo(Sample(image=torch.rand((3, 64, 64))))

    Args:
        strength_range: minimum and maximum amplitude of the field (0.3 = brightness between 0.7 and 1.3)
    """

    def __init__(self, strength_range: tuple[float, float] | None = None) -> None:
        super().__init__()
        self.strength_range = strength_range if isinstance(strength_range, tuple) else (0.1, 0.4)

    def __call__(self, sample: Sample) -> Sample:
        return _apply_float_photometric(sample, lambda img: random_lighting(img, self.strength_range))

    def extra_repr(self) -> str:
        return f"strength_range={self.strength_range}"


class RandomPerspective(torch.nn.Module):
    """Warps the image and its boxes with a random perspective, as if the page were photographed at an angle

    >>> import numpy as np
    >>> import torch
    >>> from doctr.transforms import RandomPerspective
    >>> from doctr.utils import Sample
    >>> transfo = RandomPerspective(distortion=0.2)
    >>> out = transfo(Sample(image=torch.rand((3, 64, 64)), target=np.array([[0.1, 0.1, 0.5, 0.5]])))

    Args:
        distortion: maximum relative displacement of every image corner (0.2 = up to 20% of the width / height)
    """

    def __init__(self, distortion: float = 0.2) -> None:
        super().__init__()
        self.distortion = distortion

    def __call__(self, sample: Sample) -> Sample:
        img, target, mask = sample.image, sample.target, sample.mask
        if target is None:
            w_img, _, w_mask = perspective_sample(img, np.zeros((0, 4), dtype=np.float32), self.distortion, mask)
            return sample.replace(image=w_img, mask=w_mask)
        if isinstance(target, dict):
            # Same random warp for every class: the corners are drawn from numpy's RNG, so restoring its state
            # before every class reproduces the same transformation for the image and each geometry array
            state = np.random.get_state()
            out_target: dict[str, np.ndarray] = {}
            w_img, w_mask = img, mask
            for cls_name, arr in target.items():
                np.random.set_state(state)
                w_img, w_arr, w_mask = perspective_sample(img, arr, self.distortion, mask)
                out_target[cls_name] = w_arr
            return sample.replace(image=w_img, mask=w_mask, target=out_target)
        w_img, w_target, w_mask = perspective_sample(img, target, self.distortion, mask)
        return sample.replace(image=w_img, mask=w_mask, target=w_target)

    def extra_repr(self) -> str:
        return f"distortion={self.distortion}"


class RandomLowResolution(torch.nn.Module):
    """Shrinks the image to a random low resolution: the words of a page rendered or scanned at 100-150 dpi are
    only 15-30 px high, and their strokes look blurred and thick once upscaled to the input size of a model. The
    aspect ratio is kept, and the relative boxes of the target remain valid.

    >>> import torch
    >>> from doctr.transforms import RandomLowResolution
    >>> from doctr.utils import Sample
    >>> transfo = RandomLowResolution(height_range=(14, 34), p=0.5)
    >>> out = transfo(Sample(image=torch.rand((3, 64, 256))))

    Args:
        height_range: minimum and maximum height of the image after shrinking, in pixels (an image already smaller
            is left unchanged)
        p: probability to apply the transformation
    """

    def __init__(self, height_range: tuple[int, int] = (14, 34), p: float = 0.5) -> None:
        super().__init__()
        if not 1 <= height_range[0] <= height_range[1]:
            raise ValueError("`height_range` must be a (min, max) range of positive heights")
        self.height_range = height_range
        self.p = p

    def forward(self, sample: Sample) -> Sample:
        if torch.rand(1) >= self.p:
            return sample
        img = sample.image
        h, w = img.shape[-2:]
        height = int(torch.randint(self.height_range[0], self.height_range[1] + 1, (1,)))
        if height >= h:
            return sample
        size = (height, max(1, round(w * height / h)))
        out = interpolate(img[None].float(), size=size, mode="bilinear", antialias=True)[0]
        out = out.round().clamp(0, 255).to(img.dtype) if img.dtype == torch.uint8 else out.clamp(0, 1)
        mask = None if sample.mask is None else interpolate(sample.mask[None, None].float(), size=size)[0, 0] > 0.5
        return sample.replace(image=out, mask=mask)

    def extra_repr(self) -> str:
        return f"height_range={self.height_range}, p={self.p}"


class JPEGCompression(torch.nn.Module):
    """Compresses the image as a JPEG of random quality: the block and ringing artifacts of scans and photos

    >>> import torch
    >>> from doctr.transforms import JPEGCompression
    >>> from doctr.utils import Sample
    >>> transfo = JPEGCompression(quality_range=(35, 90), p=0.3)
    >>> out = transfo(Sample(image=torch.rand((3, 64, 256))))

    Args:
        quality_range: minimum and maximum JPEG quality (1-100)
        p: probability to apply the transformation
    """

    def __init__(self, quality_range: tuple[int, int] = (35, 90), p: float = 0.5) -> None:
        super().__init__()
        if not 1 <= quality_range[0] <= quality_range[1] <= 100:
            raise ValueError("`quality_range` must be a (min, max) range of qualities between 1 and 100")
        self.quality_range = quality_range
        self.p = p

    def forward(self, sample: Sample) -> Sample:
        if torch.rand(1) >= self.p:
            return sample
        img = sample.image
        quality = int(torch.randint(self.quality_range[0], self.quality_range[1] + 1, (1,)))
        as_uint8 = img if img.dtype == torch.uint8 else (img * 255).round().clamp(0, 255).to(torch.uint8)
        out = cast(torch.Tensor, decode_jpeg(encode_jpeg(as_uint8.cpu(), quality=quality))).to(img.device)
        return sample.replace(image=out if img.dtype == torch.uint8 else out.to(img.dtype) / 255)

    def extra_repr(self) -> str:
        return f"quality_range={self.quality_range}, p={self.p}"


class RandomColorCast(torch.nn.Module):
    """Multiplies each color channel by a random gain: the faint color cast of a scanner or of the white balance of
    a photo. Keep the gains small when colors are labels, so that a black ink does not turn into a colored one.

    >>> import torch
    >>> from doctr.transforms import RandomColorCast
    >>> from doctr.utils import Sample
    >>> transfo = RandomColorCast(max_gain=0.04, p=0.3)
    >>> out = transfo(Sample(image=torch.rand((3, 64, 256))))

    Args:
        max_gain: maximum relative change of each channel (0.04 = gains between 0.96 and 1.04)
        p: probability to apply the transformation
    """

    def __init__(self, max_gain: float = 0.04, p: float = 0.5) -> None:
        super().__init__()
        if max_gain < 0:
            raise ValueError("`max_gain` must be non-negative")
        self.max_gain = max_gain
        self.p = p

    def forward(self, sample: Sample) -> Sample:
        if torch.rand(1) >= self.p:
            return sample
        gains = 1 + self.max_gain * (2 * torch.rand(sample.image.shape[0], 1, 1) - 1)
        return _apply_float_photometric(sample, lambda img: img * gains.to(img.device))

    def extra_repr(self) -> str:
        return f"max_gain={self.max_gain}, p={self.p}"
