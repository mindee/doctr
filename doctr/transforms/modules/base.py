# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import math
import random
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from doctr.utils.common_types import Sample
from doctr.utils.repr import NestedObject

from .. import functional as F

__all__ = [
    "SampleCompose",
    "ImageTransform",
    "ColorInversion",
    "OneOf",
    "RandomApply",
    "RandomRotate",
    "RandomCrop",
    "ImageTorchvisionTransform",
]


class SampleCompose(NestedObject):
    """Implements a wrapper that will apply transformations sequentially on both image and target

    >>> import numpy as np
    >>> import torch
    >>> from doctr.transforms import SampleCompose, ImageTransform, ColorInversion, RandomRotate
    >>> from doctr.utils import Sample
    >>> transfos = SampleCompose([ImageTransform(ColorInversion((32, 32))), RandomRotate(30)])
    >>> out, out_boxes = transfos(Sample(image=torch.rand(8, 64, 64, 3), target=np.zeros((2, 4))))

    Args:
        transforms: list of transformation modules
    """

    _children_names: list[str] = ["sample_transforms"]

    def __init__(self, transforms: list[Callable[[Sample], Sample]]) -> None:
        self.sample_transforms = transforms

    def __call__(self, sample: Sample) -> Sample:
        for t in self.sample_transforms:
            sample = t(sample)
        return sample


class ImageTransform(NestedObject):
    """Implements a transform wrapper to turn an image-only transformation into an image+target transform

    >>> import torch
    >>> from doctr.transforms import ImageTransform, ColorInversion
    >>> from doctr.utils import Sample
    >>> transfo = ImageTransform(ColorInversion((32, 32)))
    >>> out = transfo(Sample(image=torch.rand(8, 64, 64, 3)))

    Args:
        transform: the image transformation module to wrap
    """

    _children_names: list[str] = ["img_transform"]

    def __init__(self, transform: Callable[[Any], Any]) -> None:
        self.img_transform = transform

    def __call__(self, sample: Sample) -> Sample:
        img = self.img_transform(sample)
        return sample.replace(image=img)


class ImageTorchvisionTransform(NestedObject):
    """Implements a transform wrapper to turn a torchvision image-only transformation into an image+target transform

    >>> import torch
    >>> from torchvision import transforms
    >>> from doctr.transforms import ImageTorchvisionTransform
    >>> from doctr.utils import Sample
    >>> transfo = ImageTorchvisionTransform(transforms.ColorJitter(brightness=0.5))
    >>> out, _ = transfo(Sample(image=torch.rand(8, 64, 64, 3)))

    Args:
        transform: the torchvision image transformation module to wrap
    """

    _children_names: list[str] = ["img_transform"]

    def __init__(self, transform: Callable[[Any], Any]) -> None:
        self.img_transform = transform

    def __call__(self, sample: Sample) -> Sample:
        img = self.img_transform(sample.image)
        return sample.replace(image=img)


class ColorInversion(NestedObject):
    """Applies the following tranformation to a tensor (image or batch of images):
    convert to grayscale, colorize (shift 0-values randomly), and then invert colors

    >>> import torch
    >>> from doctr.transforms import ColorInversion
    >>> from doctr.utils import Sample
    >>> transfo = ColorInversion(min_val=0.6)
    >>> out = transfo(Sample(image=torch.rand(8, 64, 64, 3)))

    Args:
        min_val: range [min_val, 1] to colorize RGB pixels
    """

    def __init__(self, min_val: float = 0.5) -> None:
        self.min_val = min_val

    def extra_repr(self) -> str:
        return f"min_val={self.min_val}"

    def __call__(self, sample: Sample) -> Sample:
        out = F.invert_colors(sample.image, self.min_val)
        return sample.replace(image=out)


class OneOf(NestedObject):
    """Randomly apply one of the input transformations

    >>> import torch
    >>> from doctr.transforms import OneOf, JpegQuality, Gamma
    >>> from doctr.utils import Sample
    >>> transfo = OneOf([JpegQuality(), Gamma()])
    >>> out = transfo(Sample(image=torch.rand(1, 64, 64, 3)))

    Args:
        transforms: list of transformations, one only will be picked
    """

    _children_names: list[str] = ["transforms"]

    def __init__(self, transforms: list[Callable[[Sample], Sample]]) -> None:
        self.transforms = transforms

    def __call__(self, sample: Sample) -> Sample:
        transfo = self.transforms[int(random.random() * len(self.transforms))]
        return transfo(sample)


class RandomApply(NestedObject):
    """Apply with a probability p the input transformation

    >>> import torch
    >>> from doctr.transforms import RandomApply, Gamma
    >>> from doctr.utils import Sample
    >>> transfo = RandomApply(Gamma(), p=.5)
    >>> out = transfo(Sample(image=torch.rand(1, 64, 64, 3), target=np.array([[0.1, 0.1, 0.9, 0.9]]), mask=None))

    Args:
        transform: transformation to apply
        p: probability to apply
    """

    def __init__(self, transform: Callable[[Sample], Sample], p: float = 0.5) -> None:
        self.transform = transform
        self.p = p

    def extra_repr(self) -> str:
        return f"transform={self.transform}, p={self.p}"

    def __call__(self, sample: Sample) -> Sample:
        if random.random() < self.p:
            return self.transform(sample)
        return sample


class RandomRotate(NestedObject):
    """Randomly rotate a tensor image and its boxes

    .. image:: https://doctr-static.mindee.com/models?id=v0.4.0/rotation_illustration.png&src=0
        :align: center

    >>> import torch
    >>> from doctr.transforms import RandomRotate
    >>> transfo = RandomRotate(max_angle=30, expand=True)
    >>> out = transfo(Sample(image=torch.rand(1, 64, 64, 3), target=np.array([[0.1, 0.1, 0.9, 0.9]]), mask=None))

    Args:
        max_angle: maximum angle for rotation, in degrees. Angles will be uniformly picked in [-max_angle, max_angle]
        expand: whether the image should be padded before the rotation
    """

    def __init__(self, max_angle: float = 5.0, expand: bool = False) -> None:
        self.max_angle = max_angle
        self.expand = expand

    def extra_repr(self) -> str:
        return f"max_angle={self.max_angle}, expand={self.expand}"

    def _rotate_image_only(self, img: Any, angle: float) -> Any:
        dummy_box = np.array([[0, 0, 1, 1]], dtype=np.float32)
        r_img, _ = F.rotate_sample(img, dummy_box, angle, self.expand)
        return r_img

    def _rotate_array(self, img: Any, target: np.ndarray, angle: float):
        is_polygon = target.shape[1:] == (4, 2)

        r_img, r_polys = F.rotate_sample(img, target, angle, self.expand)

        is_kept = (r_polys.max(1) > r_polys.min(1)).sum(1) == 2
        r_polys = r_polys[is_kept]

        # convert back if input was boxes
        if not is_polygon:
            x1y1 = r_polys.min(axis=1)
            x2y2 = r_polys.max(axis=1)
            return r_img, np.concatenate([x1y1, x2y2], axis=1)

        return r_img, r_polys

    def __call__(self, sample: Sample) -> Sample:
        angle = random.uniform(-self.max_angle, self.max_angle)

        img = sample.image
        target = sample.target
        mask = sample.mask

        r_mask = None
        if mask is not None:
            r_mask, _ = F.rotate_sample(
                mask.unsqueeze(0), np.array([[0, 0, 1, 1]], dtype=np.float32), angle, self.expand
            )
            # Remove the axis added for the rotation, so the mask keeps its shape like in the other transforms
            r_mask = r_mask.squeeze(0)

        if target is None:
            return sample.replace(image=self._rotate_image_only(img, angle), mask=r_mask)

        if isinstance(target, dict):
            rotated_targets = {}
            rotated_img = None

            for cls_name, arr in target.items():
                if len(arr) == 0:
                    rotated_targets[cls_name] = arr.copy()
                    continue

                r_img, r_arr = self._rotate_array(img, arr, angle)
                if rotated_img is None:
                    rotated_img = r_img
                rotated_targets[cls_name] = r_arr

            # Every class may be empty: the image (and its mask) still have to be rotated
            final_img = rotated_img if rotated_img is not None else self._rotate_image_only(img, angle)
            return sample.replace(image=final_img, mask=r_mask, target=rotated_targets)

        if len(target) == 0:
            return sample.replace(image=self._rotate_image_only(img, angle), mask=r_mask, target=target.copy())

        r_img, r_target = self._rotate_array(img, target, angle)
        return sample.replace(image=r_img, mask=r_mask, target=r_target)


class RandomCrop(NestedObject):
    """Randomly crop a tensor image and its boxes

    >>> import torch
    >>> from doctr.transforms import RandomCrop
    >>> from doctr.utils import Sample
    >>> transfo = RandomCrop(scale=(0.5, 1.0), ratio=(0.75, 1.33))
    >>> out = transfo(Sample(image=torch.rand(1, 64, 64, 3), target=np.array([[0.1, 0.1, 0.9, 0.9]]), mask=None))

    Args:
        scale: tuple of floats, relative (min_area, max_area) of the crop
        ratio: tuple of float, relative (min_ratio, max_ratio) where ratio = h/w
        min_visible: if set, only crop without cutting boxes in half (e.g. layout regions): every box must be at least
            this much inside the crop (clipped) or at most `1 - min_visible` (removed). The sample is left unchanged if
            none of `max_tries` crops qualifies. Requires relative coordinates.
        max_tries: number of crops to draw when `min_visible` is set
    """

    def __init__(
        self,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (0.75, 1.33),
        min_visible: float | None = None,
        max_tries: int = 10,
    ) -> None:
        if min_visible is not None and not 0.5 < min_visible <= 1:
            raise ValueError("`min_visible` must be in (0.5, 1]")
        self.scale = scale
        self.ratio = ratio
        self.min_visible = min_visible
        self.max_tries = max_tries

    def extra_repr(self) -> str:
        _repr = f"scale={self.scale}, ratio={self.ratio}"
        if self.min_visible is not None:
            _repr += f", min_visible={self.min_visible}, max_tries={self.max_tries}"
        return _repr

    def _draw_crop_box(self, h: int, w: int) -> tuple[float, float, float, float]:
        scale = random.uniform(self.scale[0], self.scale[1])
        ratio = random.uniform(self.ratio[0], self.ratio[1])

        crop_area = scale * w * h
        aspect_ratio = ratio * (w / h)

        crop_w = min(int(round(math.sqrt(crop_area * aspect_ratio))), w)
        crop_h = min(int(round(math.sqrt(crop_area / aspect_ratio))), h)

        x = random.randint(0, w - crop_w)
        y = random.randint(0, h - crop_h)

        return (x / w, y / h, (x + crop_w) / w, (y + crop_h) / h)

    @staticmethod
    def _bounds(geoms: np.ndarray) -> np.ndarray:
        """(N, 4) bounds of boxes (N, 4) or polygons (N, 4, 2)"""
        return np.concatenate([geoms.min(axis=1), geoms.max(axis=1)], axis=1) if geoms.ndim == 3 else geoms

    @staticmethod
    def _visible(boxes: np.ndarray, crop_box: tuple[float, float, float, float]) -> np.ndarray:
        """Fraction of each box inside the crop (a box of zero width or height counts by its length)"""
        w = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-6)
        h = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-6)
        inter_w = np.clip(np.minimum(boxes[:, 2], crop_box[2]) - np.maximum(boxes[:, 0], crop_box[0]), 0, None)
        inter_h = np.clip(np.minimum(boxes[:, 3], crop_box[3]) - np.maximum(boxes[:, 1], crop_box[1]), 0, None)
        return np.minimum(inter_w, w) / w * np.minimum(inter_h, h) / h

    def _crop_kept(self, geoms: np.ndarray, crop_box: tuple[float, float, float, float]) -> np.ndarray:
        """Remove the boxes outside the crop and map the others into it"""
        if len(geoms) == 0:
            return geoms.copy()
        kept = geoms[self._visible(self._bounds(geoms), crop_box) > 1 - cast(float, self.min_visible)]
        offset = np.array(crop_box[:2], dtype=np.float32)
        size = np.array(crop_box[2:], dtype=np.float32) - offset
        if kept.ndim == 2:
            offset, size = np.tile(offset, 2), np.tile(size, 2)
        return np.clip((kept - offset) / size, 0, 1).astype(geoms.dtype)

    def _region_safe_crop(self, sample: Sample) -> Sample:
        target = sample.target
        if target is None:
            arrays = []
        elif isinstance(target, dict):
            arrays = list(target.values())
        else:
            arrays = [target]
        if any(arr.size and arr.max() > 1 for arr in arrays):
            raise ValueError("`min_visible` requires relative coordinates")
        boxes = np.concatenate([self._bounds(arr) for arr in arrays] or [np.zeros((0, 4))], axis=0)

        h, w = sample.image.shape[-2:]
        for _ in range(self.max_tries):
            crop_box = self._draw_crop_box(h, w)
            visible = self._visible(boxes, crop_box)
            if np.all((visible >= cast(float, self.min_visible)) | (visible <= 1 - cast(float, self.min_visible))):
                break
        else:
            return sample

        if isinstance(target, dict):
            target = {key: self._crop_kept(value, crop_box) for key, value in target.items()}
        elif target is not None:
            target = self._crop_kept(target, crop_box)
        mask = self._crop_image_only(sample.mask, crop_box) if sample.mask is not None else None
        return sample.replace(image=self._crop_image_only(sample.image, crop_box), mask=mask, target=target)

    def _crop_image_only(self, img: Any, crop_box: tuple[float, float, float, float]) -> Any:
        dummy_box = np.array([[0, 0, 1, 1]], dtype=np.float32)
        cropped_img, _ = F.crop_detection(img, dummy_box, crop_box)
        return cropped_img

    def _crop_array(
        self, img: Any, target: np.ndarray, crop_box: tuple[float, float, float, float]
    ) -> tuple[Any, np.ndarray]:
        is_polygon = target.shape[1:] == (4, 2)

        if is_polygon:
            cropped_img, _ = F.crop_detection(
                img,
                np.concatenate((np.min(target, axis=1), np.max(target, axis=1)), axis=1),
                crop_box,
            )

            cropped_polys = target.copy()

            crop_w = crop_box[2] - crop_box[0]
            crop_h = crop_box[3] - crop_box[1]

            # Reproject coordinates into cropped frame
            cropped_polys[..., 0] = (cropped_polys[..., 0] - crop_box[0]) / crop_w
            cropped_polys[..., 1] = (cropped_polys[..., 1] - crop_box[1]) / crop_h

            # Keep polygons with at least partial visibility
            poly_min = np.min(cropped_polys, axis=1)
            poly_max = np.max(cropped_polys, axis=1)
            is_kept = (poly_max[:, 0] > 0) & (poly_min[:, 0] < 1) & (poly_max[:, 1] > 0) & (poly_min[:, 1] < 1)
            cropped_polys = cropped_polys[is_kept]

            if cropped_polys.shape[0] == 0:
                return img, target

            return cropped_img, np.clip(cropped_polys, 0, 1)

        # For detection boxes, we can directly crop and clip them
        cropped_img, crop_boxes = F.crop_detection(img, target, crop_box)

        if crop_boxes.shape[0] == 0:
            return img, target

        return cropped_img, np.clip(crop_boxes, 0, 1)

    def __call__(self, sample: Sample) -> Sample:
        if self.min_visible is not None:
            return self._region_safe_crop(sample)

        img = sample.image
        target = sample.target
        mask = sample.mask

        crop_box = self._draw_crop_box(*img.shape[-2:])

        if target is None:
            r_img = self._crop_image_only(img, crop_box)
            r_mask = self._crop_image_only(mask, crop_box) if mask is not None else None
            return sample.replace(image=r_img, mask=r_mask)

        if isinstance(target, dict):
            cropped_targets = {}
            cropped_img = None
            crop_rejected = False

            for cls_name, arr in target.items():
                if len(arr) == 0:
                    cropped_targets[cls_name] = arr.copy()
                    continue

                c_img, c_arr = self._crop_array(img, arr, crop_box)

                if c_img is img:
                    crop_rejected = True
                    break

                if cropped_img is None:
                    cropped_img = c_img

                cropped_targets[cls_name] = c_arr

            if crop_rejected or cropped_img is None:
                return sample.replace(
                    image=img,
                    mask=mask,
                    target={key: value.copy() for key, value in target.items()},
                )

            r_mask = self._crop_image_only(mask, crop_box) if mask is not None else None
            return sample.replace(image=cropped_img, mask=r_mask, target=cropped_targets)

        if len(target) == 0:
            # Same as a dict target without any box: keep the sample as is
            return sample.replace(image=img, mask=mask, target=target.copy())

        c_img, c_target = self._crop_array(img, target, crop_box)
        if c_img is img:
            r_mask = mask
        else:
            r_mask = self._crop_image_only(mask, crop_box) if mask is not None else None

        return sample.replace(image=c_img, mask=r_mask, target=c_target)
