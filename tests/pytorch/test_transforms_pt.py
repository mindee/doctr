import math
import random

import numpy as np
import pytest
import torch
from torchvision.transforms.v2 import RandomGrayscale

from doctr.transforms import (
    ChannelShuffle,
    ColorInversion,
    GaussianBlur,
    GaussianNoise,
    ImageTorchvisionTransform,
    JPEGCompression,
    OneOf,
    RandomApply,
    RandomColorCast,
    RandomCrop,
    RandomGlare,
    RandomHorizontalFlip,
    RandomLighting,
    RandomLowResolution,
    RandomPad,
    RandomPerspective,
    RandomResize,
    RandomRotate,
    RandomShadow,
    Resize,
    SampleCompose,
)
from doctr.transforms.functional import crop_detection, rotate_sample
from doctr.transforms.functional.base import create_shadow_mask
from doctr.utils import Sample


def _ones(h, w, dtype=torch.float32):
    return torch.ones((3, h, w), dtype=dtype)


_BOXES = np.array([[0.1, 0.1, 0.3, 0.4], [0.2, 0.2, 0.8, 0.8]])
_POLYGONS = np.array([
    [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
    [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
])


def test_resize():
    transfo = Resize((32, 32))
    out = transfo(Sample(image=_ones(64, 64))).image
    assert torch.all(out == 1)
    assert out.shape[-2:] == (32, 32)
    assert repr(transfo) == "Resize(output_size=(32, 32), interpolation='bilinear')"

    # A plain (stretching) resize adds no padding: every pixel is valid image content
    data = Resize((32, 32), return_padding_mask=True)(Sample(image=_ones(64, 64)))
    assert isinstance(data, Sample)
    assert data.image.shape[-2:] == (32, 32)
    assert data.mask.shape == (32, 32) and data.mask.dtype == torch.bool
    assert torch.all(data.mask)


@pytest.mark.parametrize(
    "symmetric_pad, content_rows",
    [
        # The (32, 64) image is scaled to (16, 32), then padded at the bottom...
        [False, slice(0, 16)],
        # ... or on both sides (8 rows each)
        [True, slice(8, 24)],
    ],
)
def test_resize_preserve_aspect_ratio(symmetric_pad, content_rows):
    transfo = Resize((32, 32), preserve_aspect_ratio=True, symmetric_pad=symmetric_pad, return_padding_mask=True)
    data = transfo(Sample(image=_ones(32, 64)))
    out, mask = data.image, data.mask

    assert out.shape[-2:] == (32, 32)
    assert torch.all(out[:, content_rows] == 1)
    assert torch.all(out[:, -1] == 0)
    assert torch.all(out[:, 0] == (0 if symmetric_pad else 1))
    # Image content is marked as valid (True), padding is masked out (False)
    assert mask.shape == (32, 32) and mask.dtype == torch.bool
    expected_mask = torch.zeros((32, 32), dtype=torch.bool)
    expected_mask[content_rows] = True
    assert torch.equal(mask, expected_mask)


@pytest.mark.parametrize("target", [2, np.int64(2), "label", np.array([2])])
def test_resize_class_target(target):
    # Class targets (e.g. an orientation index) are not boxes: kept as is when the aspect ratio is preserved
    data = Resize((32, 32), preserve_aspect_ratio=True, symmetric_pad=True)(Sample(image=_ones(16, 64), target=target))
    assert data.image.shape[-2:] == (32, 32)
    assert np.array_equal(data.target, target) if isinstance(target, np.ndarray) else data.target == target


def test_resize_repr_and_shapes():
    transfo = Resize(32, preserve_aspect_ratio=True, symmetric_pad=True)
    expected = "Resize(output_size=(32, 32), interpolation='bilinear', preserve_aspect_ratio=True, symmetric_pad=True)"
    assert repr(transfo) == expected
    # Portrait input
    assert transfo(Sample(image=_ones(64, 32))).image.shape[-2:] == (32, 32)
    # Input with the same aspect ratio as the output
    transfo = Resize((32, 128), preserve_aspect_ratio=True)
    assert transfo(Sample(image=_ones(16, 64))).image.shape[-2:] == (32, 128)
    # The data type is kept
    assert transfo(Sample(image=_ones(64, 64, dtype=torch.float16))).image.dtype == torch.float16


@pytest.mark.parametrize("symmetric_pad", [True, False])
@pytest.mark.parametrize("target", [_BOXES, _POLYGONS], ids=["boxes", "polygons"])
@pytest.mark.parametrize("input_mask", [None, torch.zeros((32, 64), dtype=torch.bool)], ids=["no_mask", "mask"])
def test_resize_targets(symmetric_pad, target, input_mask):
    transfo = Resize((64, 64), preserve_aspect_ratio=True, symmetric_pad=symmetric_pad, return_padding_mask=True)
    data = transfo(Sample(image=_ones(32, 64), mask=input_mask, target=target))

    assert data.image.shape[-2:] == (64, 64)
    assert data.target.shape == target.shape
    assert np.all((0 <= data.target) & (data.target <= 1))
    assert data.mask.shape == (64, 64) and data.mask.dtype == torch.bool


def test_resize_dict_targets():
    target = {
        "boxes": np.array([[0.1, 0.1, 0.9, 0.9]], dtype=np.float32),
        "polygons": np.array([[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]], dtype=np.float32),
    }
    new_target = Resize((64, 64), preserve_aspect_ratio=True, symmetric_pad=True)(
        Sample(image=_ones(32, 64), target=target)
    ).target
    assert isinstance(new_target, dict)
    assert set(new_target.keys()) == {"boxes", "polygons"}
    assert new_target["boxes"].shape == (1, 4)
    assert new_target["polygons"].shape == (1, 4, 2)


def test_resize_invalid_target():
    with pytest.raises(AssertionError):
        Resize((64, 64), preserve_aspect_ratio=True)(Sample(image=_ones(32, 64), target=np.ones((2, 5))))


@pytest.mark.parametrize("symmetric_pad", [False, True])
def test_resize_without_padding(symmetric_pad):
    boxes = np.array([[0.1, 0.2, 0.5, 0.9]], dtype=np.float32)
    transfo = Resize(
        (32, 128), preserve_aspect_ratio=True, symmetric_pad=symmetric_pad, pad=False, return_padding_mask=True
    )
    assert repr(transfo).endswith("pad=False)")
    # Fitted into the target size, not padded: the relative boxes and the padding mask cover the resized image
    data = transfo(Sample(image=_ones(64, 96), target=boxes))
    assert data.image.shape == (3, 32, 48) and torch.all(data.image == 1)
    assert data.mask.shape == (32, 48) and torch.all(data.mask)
    np.testing.assert_allclose(data.target, boxes)
    # Padded by the default resize to the same size as a resize with padding of the original image
    padded = Resize((32, 128), preserve_aspect_ratio=True)(Sample(image=data.image)).image
    assert torch.equal(padded, Resize((32, 128), preserve_aspect_ratio=True)(Sample(image=_ones(64, 96))).image)


@pytest.mark.parametrize("shape, expected", [((32, 99), (32, 99)), ((64, 246), (32, 123)), ((99, 32), (32, 10))])
def test_resize_exact_size(shape, expected):
    # The width of an exact aspect ratio is not truncated by a float error (32 / (32 / 99) < 99)
    out = Resize((32, 128), preserve_aspect_ratio=True, pad=False)(Sample(image=_ones(*shape))).image
    assert out.shape[-2:] == expected


@pytest.mark.parametrize("return_padding_mask", [True, False])
def test_resize_returns_sample(return_padding_mask):
    transfo = Resize((32, 32), preserve_aspect_ratio=True, return_padding_mask=return_padding_mask)
    out = transfo(Sample(image=_ones(32, 64), target=_POLYGONS))
    assert isinstance(out, Sample)
    assert out.image.shape[-2:] == (32, 32)
    assert out.target is not None
    if return_padding_mask:
        assert out.mask.shape[-2:] == (32, 32)


@pytest.mark.parametrize(
    "rgb_min",
    [
        0.2,
        0.4,
        0.6,
    ],
)
def test_invert_colorize(rgb_min):
    transfo = ColorInversion(min_val=rgb_min)
    input_t = Sample(image=torch.ones((8, 3, 32, 32), dtype=torch.float32))
    out = transfo(input_t).image
    assert torch.all(out <= 1 - rgb_min + 1e-4)
    assert torch.all(out >= 0)

    input_t = Sample(image=torch.full((8, 3, 32, 32), 255, dtype=torch.uint8))
    out = transfo(input_t).image
    assert torch.all(out <= int(math.ceil(255 * (1 - rgb_min + 1e-4))))
    assert torch.all(out >= 0)

    # FP16
    input_t = Sample(image=torch.ones((8, 3, 32, 32), dtype=torch.float16))
    out = transfo(input_t).image
    assert out.dtype == torch.float16

    assert repr(transfo) == f"ColorInversion(min_val={rgb_min})"


def test_rotate_sample():
    img = torch.ones((3, 200, 100), dtype=torch.float32)
    boxes = np.array([0, 0, 100, 200])[None, ...]
    polys = np.stack((boxes[..., [0, 1]], boxes[..., [2, 1]], boxes[..., [2, 3]], boxes[..., [0, 3]]), axis=1)
    rel_boxes = np.array([0, 0, 1, 1], dtype=np.float32)[None, ...]
    rel_polys = np.stack(
        (rel_boxes[..., [0, 1]], rel_boxes[..., [2, 1]], rel_boxes[..., [2, 3]], rel_boxes[..., [0, 3]]), axis=1
    )

    # No angle
    rotated_img, rotated_geoms = rotate_sample(img, boxes, 0, False)
    assert torch.all(rotated_img == img) and np.all(rotated_geoms == rel_polys)
    rotated_img, rotated_geoms = rotate_sample(img, boxes, 0, True)
    assert torch.all(rotated_img == img) and np.all(rotated_geoms == rel_polys)
    rotated_img, rotated_geoms = rotate_sample(img, polys, 0, False)
    assert torch.all(rotated_img == img) and np.all(rotated_geoms == rel_polys)
    rotated_img, rotated_geoms = rotate_sample(img, polys, 0, True)
    assert torch.all(rotated_img == img) and np.all(rotated_geoms == rel_polys)

    # No expansion
    expected_img = torch.zeros((3, 200, 100), dtype=torch.float32)
    expected_img[:, 50:150] = 1
    expected_polys = np.array([[0, 0.75], [0, 0.25], [1, 0.25], [1, 0.75]])[None, ...]
    rotated_img, rotated_geoms = rotate_sample(img, boxes, 90, False)
    assert torch.all(rotated_img == expected_img) and np.all(rotated_geoms == expected_polys)
    rotated_img, rotated_geoms = rotate_sample(img, polys, 90, False)
    assert torch.all(rotated_img == expected_img) and np.all(rotated_geoms == expected_polys)
    rotated_img, rotated_geoms = rotate_sample(img, rel_boxes, 90, False)
    assert torch.all(rotated_img == expected_img) and np.all(rotated_geoms == expected_polys)
    rotated_img, rotated_geoms = rotate_sample(img, rel_polys, 90, False)
    assert torch.all(rotated_img == expected_img) and np.all(rotated_geoms == expected_polys)

    # Expansion
    expected_img = torch.ones((3, 100, 200), dtype=torch.float32)
    expected_polys = np.array([[0, 1], [0, 0], [1, 0], [1, 1]], dtype=np.float32)[None, ...]
    rotated_img, rotated_geoms = rotate_sample(img, boxes, 90, True)
    assert torch.all(rotated_img == expected_img) and np.all(rotated_geoms == expected_polys)
    rotated_img, rotated_geoms = rotate_sample(img, polys, 90, True)
    assert torch.all(rotated_img == expected_img) and np.all(rotated_geoms == expected_polys)
    rotated_img, rotated_geoms = rotate_sample(img, rel_boxes, 90, True)
    assert torch.all(rotated_img == expected_img) and np.all(rotated_geoms == expected_polys)
    rotated_img, rotated_geoms = rotate_sample(img, rel_polys, 90, True)
    assert torch.all(rotated_img == expected_img) and np.all(rotated_geoms == expected_polys)

    # No geometry: the image is still rotated and an empty array of polygons is returned
    for empty_geoms in (np.zeros((0, 4), dtype=np.float32), np.zeros((0, 4, 2), dtype=np.float32)):
        rotated_img, rotated_geoms = rotate_sample(img, empty_geoms, 90, True)
        assert torch.all(rotated_img == expected_img) and rotated_geoms.shape == (0, 4, 2)

    with pytest.raises(AssertionError):
        rotate_sample(img, boxes[None, ...], 90, False)


def test_random_rotate():
    rotator = RandomRotate(max_angle=10.0, expand=False)
    input_t = torch.ones((3, 50, 50), dtype=torch.float32)
    boxes = np.array([[15, 20, 35, 30]])
    data = rotator(Sample(image=input_t, target=boxes))
    r_img = data.image
    assert r_img.shape == input_t.shape

    rotator = RandomRotate(max_angle=10.0, expand=True)
    data = rotator(Sample(image=input_t, target=boxes))
    r_img = data.image
    assert r_img.shape != input_t.shape

    assert repr(rotator) == "RandomRotate(max_angle=10.0, expand=True)"

    # Test dict targets
    dict_target = {
        "boxes": np.array([[15, 20, 35, 30]]),
        "polygons": np.array([[[15, 20], [35, 20], [35, 30], [15, 30]]]),
    }
    data = rotator(Sample(image=input_t, target=dict_target))
    r_img, r_targets = data.image, data.target
    assert isinstance(r_targets, dict)
    assert set(r_targets.keys()) == {"boxes", "polygons"}
    assert isinstance(r_targets["boxes"], np.ndarray)
    assert isinstance(r_targets["polygons"], np.ndarray)
    # Check rotated image
    assert r_img.ndim == input_t.ndim
    # Check boxes
    assert np.all(r_targets["boxes"] >= 0)
    if len(r_targets["boxes"]) > 0:
        assert r_targets["boxes"].shape[1] == 4
    # Check polygons
    assert np.all(r_targets["polygons"] >= 0)
    if len(r_targets["polygons"]) > 0:
        assert r_targets["polygons"].shape[1:] == (4, 2)

    # Empty dict targets
    empty_targets = {
        "boxes": np.zeros((0, 4), dtype=np.float32),
        "polygons": np.zeros((0, 4, 2), dtype=np.float32),
    }
    data = rotator(Sample(image=input_t, target=empty_targets))
    r_img, r_targets = data.image, data.target
    assert isinstance(r_targets, dict)
    assert r_targets["boxes"].shape == (0, 4)
    assert r_targets["polygons"].shape == (0, 4, 2)

    # Test with mask in input sample
    input_m = torch.zeros((50, 50), dtype=torch.bool)
    data = rotator(Sample(image=input_t, mask=input_m, target=boxes))
    r_img, r_mask = data.image, data.mask
    assert r_img.ndim == input_t.ndim
    assert r_mask.shape == r_img.shape[-2:]  # Mask should be 2D
    # Without expansion, the mask keeps the same shape as the input mask
    data = RandomRotate(max_angle=10.0)(Sample(image=input_t, mask=input_m, target=boxes))
    assert data.mask.shape == input_m.shape

    # Empty targets with a mask: the image is still rotated and stays aligned with its mask
    rotator = RandomRotate(max_angle=30.0, expand=True)
    input_r = torch.ones((3, 40, 100), dtype=torch.float32)
    mask_r = torch.ones((40, 100), dtype=torch.bool)
    for empty_target in (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0, 4, 2), dtype=np.float32),
        {"words": np.zeros((0, 4, 2), dtype=np.float32)},
    ):
        data = rotator(Sample(image=input_r, mask=mask_r, target=empty_target))
        assert data.image.shape[-2:] == data.mask.shape[-2:]
        assert data.image.shape[-2:] != input_r.shape[-2:]
        if isinstance(empty_target, dict):
            assert data.target["words"].shape == (0, 4, 2)
        else:
            assert data.target.shape == empty_target.shape

    # Test without target
    data = rotator(Sample(image=input_t))
    r_img = data.image
    assert r_img.ndim == input_t.ndim

    # FP16 (only on GPU)
    if torch.cuda.is_available():
        input_t = torch.ones((3, 50, 50), dtype=torch.float16).cuda()
        data = rotator(Sample(image=input_t, target=boxes))
        r_img = data.image
        assert r_img.dtype == torch.float16


def test_crop_detection():
    img = torch.ones((3, 50, 50), dtype=torch.float32)
    abs_boxes = np.array([
        [15, 20, 35, 30],
        [5, 10, 10, 20],
    ])
    crop_box = (12 / 50, 23 / 50, 50 / 50, 50 / 50)
    c_img, c_boxes = crop_detection(img, abs_boxes, crop_box)
    assert c_img.shape == (3, 27, 38)
    assert c_boxes.shape == (1, 4)
    assert np.all(c_boxes == np.array([15 - 12, 0, 35 - 12, 30 - 23])[None, ...])

    rel_boxes = np.array([
        [0.3, 0.4, 0.7, 0.6],
        [0.1, 0.2, 0.2, 0.4],
    ])
    crop_box = (0.24, 0.46, 1.0, 1.0)
    c_img, c_boxes = crop_detection(img, rel_boxes, crop_box)
    assert c_img.shape == (3, 27, 38)
    assert c_boxes.shape == (1, 4)
    assert np.abs(c_boxes - np.array([0.06 / 0.76, 0.0, 0.46 / 0.76, 0.14 / 0.54])[None, ...]).mean() < 1e-7

    # The image crop covers exactly the region described by `crop_box`
    img = torch.arange(4 * 6, dtype=torch.float32).reshape(1, 4, 6)
    c_img, c_boxes = crop_detection(img, np.array([[0.0, 0.0, 1.0, 1.0]]), (0.0, 0.0, 1.0, 1.0))
    assert torch.equal(c_img, img)
    assert np.all(c_boxes == np.array([[0.0, 0.0, 1.0, 1.0]]))
    c_img, _ = crop_detection(img, np.array([[0.0, 0.0, 1.0, 1.0]]), (0.5, 0.5, 1.0, 1.0))
    assert torch.equal(c_img, img[:, 2:, 3:])
    c_img, c_boxes = crop_detection(img, np.array([[0, 0, 6, 4]]), (0.5, 0.5, 1.0, 1.0))
    assert torch.equal(c_img, img[:, 2:, 3:])
    assert np.all(c_boxes == np.array([[0, 0, 3, 2]]))

    # FP16
    img = torch.ones((3, 50, 50), dtype=torch.float16)
    c_img, _ = crop_detection(img, abs_boxes, crop_box)
    assert c_img.dtype == torch.float16

    with pytest.raises(AssertionError):
        crop_detection(img, abs_boxes, (2, 6, 24, 56))

    # An image without any box (e.g. no text) is still cropped, and keeps no box
    img = torch.ones((3, 50, 50), dtype=torch.float32)
    c_img, c_boxes = crop_detection(img, np.zeros((0, 4), dtype=np.float32), (0.24, 0.46, 1.0, 1.0))
    assert c_img.shape == (3, 27, 38)
    assert c_boxes.shape == (0, 4)


@pytest.mark.parametrize(
    "target",
    [
        np.array([[15, 20, 35, 30]], dtype=np.float32),  # box
        np.array([[[15, 20], [35, 20], [35, 30], [15, 30]]], dtype=np.float32),  # polygon
    ],
)
def test_random_crop(target):
    cropper = RandomCrop(scale=(0.5, 1.0), ratio=(0.75, 1.33))
    assert repr(cropper) == "RandomCrop(scale=(0.5, 1.0), ratio=(0.75, 1.33))"
    input_t = torch.ones((3, 50, 50), dtype=torch.float32)

    original_target = target.copy()

    sample = cropper(Sample(image=input_t, target=original_target.copy()))
    img, cropped_target = sample.image, sample.target

    # Check the scale
    assert img.shape[-1] * img.shape[-2] >= 0.4 * input_t.shape[-1] * input_t.shape[-2]
    # Check aspect ratio
    assert 0.65 <= img.shape[-2] / img.shape[-1] <= 1.6
    # Check the target
    assert np.all(cropped_target >= 0)
    if cropped_target.ndim == 2:
        assert np.all(cropped_target[:, [0, 2]] <= img.shape[-1])
        assert np.all(cropped_target[:, [1, 3]] <= img.shape[-2])
    else:
        assert np.all(cropped_target[..., 0] <= img.shape[-1])
        assert np.all(cropped_target[..., 1] <= img.shape[-2])

    # Test dict targets
    dict_target = {
        "boxes": np.array([[15, 20, 35, 30]], dtype=np.float32),
        "polygons": np.array([[[15, 20], [35, 20], [35, 30], [15, 30]]], dtype=np.float32),
    }
    sample = cropper(Sample(image=input_t, target=dict_target))
    img, cropped_targets = sample.image, sample.target
    assert isinstance(cropped_targets, dict)
    assert set(cropped_targets.keys()) == {"boxes", "polygons"}
    assert isinstance(cropped_targets["boxes"], np.ndarray)
    assert isinstance(cropped_targets["polygons"], np.ndarray)
    # Check cropped image properties
    assert img.shape[-1] * img.shape[-2] >= 0.4 * input_t.shape[-1] * input_t.shape[-2]
    assert 0.65 <= img.shape[-2] / img.shape[-1] <= 1.6
    # Check boxes
    assert np.all(cropped_targets["boxes"] >= 0)
    if len(cropped_targets["boxes"]) > 0:
        assert np.all(cropped_targets["boxes"][:, [0, 2]] <= img.shape[-1])
        assert np.all(cropped_targets["boxes"][:, [1, 3]] <= img.shape[-2])
    # Check polygons
    assert np.all(cropped_targets["polygons"] >= 0)
    if len(cropped_targets["polygons"]) > 0:
        assert np.all(cropped_targets["polygons"][..., 0] <= img.shape[-1])
        assert np.all(cropped_targets["polygons"][..., 1] <= img.shape[-2])

    # Test with mask in input sample
    input_m = torch.ones((50, 50), dtype=torch.bool)
    sample = cropper(Sample(image=input_t, mask=input_m, target=original_target.copy()))
    img, mask, cropped_target = sample.image, sample.mask, sample.target

    assert img.shape[-1] * img.shape[-2] >= 0.4 * input_t.shape[-1] * input_t.shape[-2]
    assert 0.65 <= img.shape[-2] / img.shape[-1] <= 1.6
    assert mask.shape == img.shape[-2:]
    assert mask.dtype == torch.bool

    # Test with an empty target
    empty_target = np.zeros((0, *target.shape[1:]), dtype=np.float32)
    sample = cropper(Sample(image=input_t, target=empty_target))
    assert sample.image.shape == input_t.shape
    assert sample.target.shape == empty_target.shape

    # Test without target
    sample = cropper(Sample(image=input_t))
    img = sample.image
    assert img.shape[-1] * img.shape[-2] >= 0.4 * input_t.shape[-1] * input_t.shape[-2]
    assert 0.65 <= img.shape[-2] / img.shape[-1] <= 1.6

    # A crop of the whole image keeps every pixel and the mask aligned with it
    full_cropper = RandomCrop(scale=(1.0, 1.0), ratio=(1.0, 1.0))
    rel_target = original_target / 50
    sample = full_cropper(Sample(image=input_t, mask=input_m, target=rel_target.copy()))
    assert sample.image.shape == input_t.shape
    assert sample.mask.shape == input_m.shape
    assert np.allclose(sample.target, rel_target)


def test_random_crop_min_visible():
    cropper = RandomCrop(scale=(0.3, 0.6), ratio=(0.75, 1.33), min_visible=0.9)
    assert repr(cropper) == "RandomCrop(scale=(0.3, 0.6), ratio=(0.75, 1.33), min_visible=0.9, max_tries=10)"
    with pytest.raises(ValueError):
        RandomCrop(min_visible=0.4)

    img = torch.rand((3, 100, 200), dtype=torch.float32)
    mask = torch.ones((100, 200), dtype=torch.bool)
    boxes = np.array([[0.05, 0.05, 0.2, 0.15], [0.6, 0.7, 0.9, 0.8], [0.3, 0.4, 0.35, 0.45]], dtype=np.float32)
    polys = np.array([[[0.5, 0.1], [0.7, 0.1], [0.7, 0.2], [0.5, 0.2]]], dtype=np.float32)
    for seed in range(30):
        random.seed(seed)
        out = cropper(Sample(image=img, mask=mask, target={"text": boxes.copy(), "table": polys.copy()}))
        h, w = out.image.shape[-2:]
        assert out.mask.shape == (h, w)
        if (h, w) == (100, 200):
            continue
        # Find the crop back from the image content, then check that every kept box is the same region
        flat = img[0].reshape(-1)
        idx = int(torch.nonzero(flat == out.image[0, 0, 0])[0])
        y0, x0 = divmod(idx, 200)
        for name, geoms in (("text", boxes), ("table", polys)):
            bounds = RandomCrop._bounds(geoms)
            crop = np.array([x0 / 200, y0 / 100, (x0 + w) / 200, (y0 + h) / 100], dtype=np.float32)
            visible = RandomCrop._visible(bounds, tuple(crop))
            # No region was cut in half
            assert np.all((visible >= 0.9 - 1e-5) | (visible <= 0.1 + 1e-5))
            assert len(out.target[name]) == int((visible > 0.1).sum())
            kept = geoms[visible > 0.1]
            if geoms.ndim == 2:
                expected = np.clip((kept - [crop[0], crop[1]] * 2) / ([crop[2] - crop[0], crop[3] - crop[1]] * 2), 0, 1)
            else:
                expected = np.clip((kept - crop[:2]) / (crop[2:] - crop[:2]), 0, 1)
            assert np.allclose(out.target[name], expected, atol=1e-5)

    # A region filling the image can not be kept by a smaller crop: the sample is returned unchanged
    full = np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
    out = cropper(Sample(image=img, target=full.copy()))
    assert out.image.shape == img.shape
    assert np.array_equal(out.target, full)

    # A crop of the whole image keeps everything
    out = RandomCrop(scale=(1.0, 1.0), ratio=(1.0, 1.0), min_visible=0.9)(
        Sample(image=img, target={"text": boxes.copy()})
    )
    assert out.image.shape == img.shape
    assert np.allclose(out.target["text"], boxes)

    # No target, empty target
    out = cropper(Sample(image=img))
    assert out.target is None
    assert out.image.shape[-1] * out.image.shape[-2] <= 0.65 * 100 * 200
    out = cropper(Sample(image=img, target={"text": np.zeros((0, 4), dtype=np.float32)}))
    assert out.target["text"].shape == (0, 4)

    # Absolute coordinates are rejected
    with pytest.raises(ValueError):
        cropper(Sample(image=img, target=boxes * 100))


@pytest.mark.parametrize(
    "input_dtype, input_size",
    [
        [torch.float32, (3, 32, 32)],
        [torch.uint8, (3, 32, 32)],
    ],
)
def test_channel_shuffle(input_dtype, input_size):
    transfo = ChannelShuffle()
    input_t = Sample(image=torch.rand(input_size, dtype=torch.float32))
    if input_dtype == torch.uint8:
        input_t.image = (255 * input_t.image).round()
    input_t.image = input_t.image.to(dtype=input_dtype)
    out = transfo(input_t).image
    assert isinstance(out, torch.Tensor)
    assert out.shape == input_size
    assert out.dtype == input_dtype
    # Ensure that nothing has changed apart from channel order
    if input_dtype == torch.uint8:
        assert torch.all(input_t.image.sum(0) == out.sum(0))
    else:
        # Float approximation
        assert (input_t.image.sum(0) - out.sum(0)).abs().mean() < 1e-7


@pytest.mark.parametrize(
    "input_dtype,input_shape",
    [
        [torch.float32, (3, 32, 32)],
        [torch.uint8, (3, 32, 32)],
    ],
)
def test_gaussian_noise(input_dtype, input_shape):
    transform = GaussianNoise(0.0, 1.0)
    input_t = Sample(image=torch.rand(input_shape, dtype=torch.float32))
    if input_dtype == torch.uint8:
        input_t.image = (255 * input_t.image).round()
    input_t.image = input_t.image.to(dtype=input_dtype)
    transformed = transform(input_t).image
    assert isinstance(transformed, torch.Tensor)
    assert transformed.shape == input_shape
    assert transformed.dtype == input_dtype
    assert torch.any(transformed != input_t.image)
    assert torch.all(transformed >= 0)
    if input_dtype == torch.uint8:
        assert torch.all(transformed <= 255)
    else:
        assert torch.all(transformed <= 1.0)
    assert repr(transform) == "GaussianNoise(mean=0.0, std=1.0)"


def test_gaussian_noise_distribution():
    torch.manual_seed(0)
    # A mid-gray image and a small std, so that the clamping to [0, 1] does not change the noise
    image = torch.full((3, 256, 256), 0.5)
    noise = GaussianNoise(mean=0.1, std=0.05)(Sample(image=image)).image - image
    assert noise.mean().item() == pytest.approx(0.1, abs=1e-3)
    assert noise.std().item() == pytest.approx(0.05, abs=1e-3)
    # About 31.7% of a normal distribution lies more than one std away from its mean
    assert ((noise - 0.1).abs() > 0.05).float().mean().item() == pytest.approx(0.317, abs=0.01)


@pytest.mark.parametrize(
    "input_dtype, input_shape",
    [
        [torch.float32, (3, 32, 32)],
        [torch.uint8, (3, 32, 32)],
    ],
)
def test_gaussian_blur(input_dtype, input_shape):
    sigma_range = (0.5, 1.5)
    transform = GaussianBlur(sigma=sigma_range)

    input_t = Sample(image=torch.rand(input_shape, dtype=torch.float32))

    if input_dtype == torch.uint8:
        input_t.image = (255 * input_t.image).round().to(dtype=torch.uint8)

    blurred = transform(input_t).image
    assert isinstance(blurred, torch.Tensor)
    assert blurred.shape == input_shape
    assert blurred.dtype == input_dtype

    if input_dtype == torch.uint8:
        assert torch.any(blurred != input_t.image)
        assert torch.all(blurred <= 255)
        assert torch.all(blurred >= 0)
    else:
        assert torch.any(blurred != input_t.image)
        assert torch.all(blurred <= 1.0)
        assert torch.all(blurred >= 0.0)


def test_gaussian_blur_keeps_channels_separate():
    # A uniform pure red image has no spatial variation: blurring it must leave it unchanged
    img = torch.zeros((3, 16, 16), dtype=torch.float32)
    img[0] = 1.0
    blurred = GaussianBlur(sigma=(1.0, 1.0))(Sample(image=img)).image
    assert torch.allclose(blurred, img)


@pytest.mark.parametrize(
    "p,target",
    [
        [1, np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32)],
        [0, np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32)],
        [1, np.array([[[0.1, 0.1], [0.3, 0.1], [0.3, 0.4], [0.1, 0.4]]], dtype=np.float32)],
        [0, np.array([[[0.1, 0.1], [0.3, 0.1], [0.3, 0.4], [0.1, 0.4]]], dtype=np.float32)],
    ],
)
def test_randomhorizontalflip(p, target):
    # testing for 2 cases, with flip probability 1 and 0.
    transform = RandomHorizontalFlip(p)
    input_t = torch.ones((3, 32, 32), dtype=torch.float32)
    input_t[..., :16] = 0

    data = transform(Sample(image=input_t, target=target))
    transformed, _target = data.image, data.target
    assert isinstance(transformed, torch.Tensor)
    assert transformed.shape == input_t.shape
    assert transformed.dtype == input_t.dtype
    # integrity check of targets
    assert isinstance(_target, np.ndarray)
    assert _target.dtype == np.float32
    if _target.ndim == 2:
        if p == 1:
            assert np.all(_target == np.array([[0.7, 0.1, 0.9, 0.4]], dtype=np.float32))
            assert torch.all(transformed.mean((0, 1)) == torch.tensor([1] * 16 + [0] * 16, dtype=torch.float32))
        elif p == 0:
            assert np.all(_target == np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32))
            assert torch.all(transformed.mean((0, 1)) == torch.tensor([0] * 16 + [1] * 16, dtype=torch.float32))
    else:
        if p == 1:
            assert np.all(_target == np.array([[[0.9, 0.1], [0.7, 0.1], [0.7, 0.4], [0.9, 0.4]]], dtype=np.float32))
            assert torch.all(transformed.mean((0, 1)) == torch.tensor([1] * 16 + [0] * 16, dtype=torch.float32))
        elif p == 0:
            assert np.all(_target == np.array([[[0.1, 0.1], [0.3, 0.1], [0.3, 0.4], [0.1, 0.4]]], dtype=np.float32))
            assert torch.all(transformed.mean((0, 1)) == torch.tensor([0] * 16 + [1] * 16, dtype=torch.float32))

    # Test dict targets
    dict_target = {
        "boxes": np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32),
        "polygons": np.array(
            [[[0.1, 0.1], [0.3, 0.1], [0.3, 0.4], [0.1, 0.4]]],
            dtype=np.float32,
        ),
    }

    data = transform(Sample(image=input_t, target=dict_target))
    _target = data.target
    assert isinstance(_target, dict)
    assert set(_target.keys()) == {"boxes", "polygons"}
    assert _target["boxes"].dtype == np.float32
    assert _target["polygons"].dtype == np.float32
    if p == 1:
        assert np.all(_target["boxes"] == np.array([[0.7, 0.1, 0.9, 0.4]], dtype=np.float32))
        assert np.all(
            _target["polygons"]
            == np.array(
                [[[0.9, 0.1], [0.7, 0.1], [0.7, 0.4], [0.9, 0.4]]],
                dtype=np.float32,
            )
        )
    elif p == 0:
        assert np.all(_target["boxes"] == np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32))
        assert np.all(
            _target["polygons"]
            == np.array(
                [[[0.1, 0.1], [0.3, 0.1], [0.3, 0.4], [0.1, 0.4]]],
                dtype=np.float32,
            )
        )


@pytest.mark.parametrize(
    "input_dtype,input_shape",
    [
        [torch.float32, (3, 32, 32)],
        [torch.uint8, (3, 32, 32)],
        [torch.float32, (3, 64, 32)],
        [torch.uint8, (3, 64, 32)],
    ],
)
def test_random_shadow(input_dtype, input_shape):
    transform = RandomShadow((0.2, 0.8))
    input_t = Sample(image=torch.ones(input_shape, dtype=torch.float32))
    if input_dtype == torch.uint8:
        input_t.image = (255 * input_t.image).round()
    input_t.image = input_t.image.to(dtype=input_dtype)
    transformed = transform(input_t).image
    assert isinstance(transformed, torch.Tensor)
    assert transformed.shape == input_shape
    assert transformed.dtype == input_dtype
    # The shadow will darken the picture
    assert input_t.image.float().mean() >= transformed.float().mean()
    assert torch.all(transformed >= 0)
    if input_dtype == torch.uint8:
        assert torch.all(transformed <= 255)
    else:
        assert torch.all(transformed <= 1.0)


@pytest.mark.parametrize(
    "direction,expected_quadrant",
    [
        [0.1, 0],  # top -> bottom
        [0.3, 1],  # left -> right
        [0.6, 2],  # bottom -> top
        [0.9, 3],  # right -> left
    ],
)
def test_create_shadow_mask_covers_every_direction(monkeypatch, direction, expected_quadrant):
    # `create_shadow_mask` picks one of four intensity gradients from an unseeded
    # `np.random.rand(1)`, so a normal run exercises only one of them and which
    # lines execute changes between runs. Pin the draw instead, so all four
    # gradients are exercised on every run.
    calls = {"n": 0}

    def fake_rand(*shape):
        calls["n"] += 1
        # First draw shapes the contour, second one picks the direction.
        if calls["n"] == 1:
            return np.full(6, 0.5, dtype=float)
        return np.array([direction], dtype=float)

    monkeypatch.setattr(np.random, "rand", fake_rand)

    target_shape = (32, 48)
    mask = create_shadow_mask(target_shape)

    assert int(direction / 0.25) == expected_quadrant
    assert calls["n"] == 2
    assert mask.shape == target_shape
    assert np.all((mask >= 0.0) & (mask <= 1.0))
    # A gradient, not a constant plane: the mask must actually vary.
    assert mask.min() < mask.max()


@pytest.mark.parametrize(
    "target_shape,contour_draw,direction_draw",
    [
        [(64, 64), [0.05, 0.2, 0.95, 0.22, 0.18, 0.0], [0.62]],
        [(8, 8), [0.38, 0.04, 0.94, 0.22, 0.55, 0.05], [0.43]],
    ],
)
def test_create_shadow_mask_base_and_tip_on_the_same_pixel(monkeypatch, target_shape, contour_draw, direction_draw):
    # With these draws, a corner of the shadow base and the tip corner next to it are rounded to the same pixel
    draws = [np.array(contour_draw), np.array(direction_draw)]
    monkeypatch.setattr(np.random, "rand", lambda *shape: draws.pop(0))

    mask = create_shadow_mask(target_shape)

    assert mask.shape == target_shape
    assert np.all((mask >= 0.0) & (mask <= 1.0))


@pytest.mark.parametrize(
    "p,preserve_aspect_ratio,symmetric_pad,target",
    [
        [1, True, False, np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32)],
        [0, True, False, np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32)],
        [1, True, False, np.array([[[0.1, 0.8], [0.3, 0.1], [0.3, 0.4], [0.8, 0.4]]], dtype=np.float32)],
        [0, True, False, np.array([[[0.1, 0.8], [0.3, 0.1], [0.3, 0.4], [0.8, 0.4]]], dtype=np.float32)],
        [1, 0.5, 0.5, np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32)],
        [0, 0.5, 0.5, np.array([[0.1, 0.1, 0.3, 0.4]], dtype=np.float32)],
    ],
)
def test_random_resize(p, preserve_aspect_ratio, symmetric_pad, target):
    transfo = RandomResize(
        scale_range=(0.3, 1.3), preserve_aspect_ratio=preserve_aspect_ratio, symmetric_pad=symmetric_pad, p=p
    )
    assert (
        repr(transfo)
        == f"RandomResize(scale_range=(0.3, 1.3), preserve_aspect_ratio={preserve_aspect_ratio}, symmetric_pad={symmetric_pad}, p={p})"  # noqa: E501
    )

    img = torch.rand((3, 64, 64))
    # Apply the transformation
    data = transfo(Sample(image=img, target=target))
    out_img, out_target = data.image, data.target
    assert isinstance(out_img, torch.Tensor)
    assert isinstance(out_target, np.ndarray)
    # Resize is already well tested
    assert torch.all(out_img == img) if p == 0 else out_img.shape != img.shape
    assert out_target.shape == target.shape


@pytest.mark.parametrize("preserve_aspect_ratio", [False, True])
@pytest.mark.parametrize("input_shape", [(3, 1, 50), (3, 3, 40), (3, 10, 3), (3, 2, 2)])
def test_random_resize_small_image(input_shape, preserve_aspect_ratio):
    # A side scaled below one pixel is kept at one pixel
    transfo = RandomResize(scale_range=(0.1, 0.3), preserve_aspect_ratio=preserve_aspect_ratio, p=1)
    target = np.array([[0.1, 0.1, 0.5, 0.5]], dtype=np.float32)

    data = transfo(Sample(image=torch.rand(input_shape), target=target))

    assert data.image.shape[0] == input_shape[0]
    assert all(size >= 1 for size in data.image.shape[-2:])
    assert data.target.shape == target.shape


def test_random_pad():
    transfo = RandomPad(max_ratio=0.5, p=1.0)
    assert repr(transfo) == "RandomPad(max_ratio=0.5, p=1.0)"
    with pytest.raises(ValueError):
        RandomPad(max_ratio=-0.1)

    # A white image with a dark rectangle: the padding is white, the content is untouched
    img = torch.ones((3, 40, 100))
    img[:, 10:30, 20:80] = 0.0
    boxes = np.array([[0.2, 0.25, 0.8, 0.75]], dtype=np.float32)
    polys = np.array([[[0.2, 0.25], [0.8, 0.25], [0.8, 0.75], [0.2, 0.75]]], dtype=np.float32)
    mask = torch.ones((40, 100), dtype=torch.bool)
    torch.manual_seed(0)
    for target in (boxes, polys, {"words": boxes, "label": "abc"}):
        out = transfo(Sample(image=img, target=target, mask=mask))
        _, new_h, new_w = out.image.shape
        assert new_h >= 40 and new_w >= 100 and new_h <= 40 + 2 * 20 and new_w <= 100 + 2 * 20
        assert out.image.dtype == img.dtype
        # The content is the dark rectangle on white, wherever it was moved
        rows, cols = torch.nonzero(out.image[0] < 0.5, as_tuple=True)
        top, left = int(rows.min()), int(cols.min())
        assert (int(rows.max()) - top + 1, int(cols.max()) - left + 1) == (20, 60)
        assert torch.equal(out.image[:, top - 10 : top + 30, left - 20 : left + 80], img)
        assert torch.all(out.image[:, :, : left - 20] == 1) and torch.all(out.image[:, : top - 10] == 1)
        # The targets follow the content
        box = (out.target["words"] if isinstance(out.target, dict) else out.target).reshape(-1, 2)
        np.testing.assert_allclose(box.min(axis=0) * [new_w, new_h], [left, top], atol=1e-3)
        np.testing.assert_allclose(box.max(axis=0) * [new_w, new_h], [left + 60, top + 20], atol=1e-3)
        if isinstance(target, dict):
            assert out.target["label"] == "abc"
        # The padded areas are not valid content
        assert out.mask.shape == (new_h, new_w) and int(out.mask.sum()) == 40 * 100

    # The padding takes the background color, for float and uint8 images
    gray = torch.full((3, 20, 50), 0.6)
    out = RandomPad(max_ratio=1.0, p=1.0)(Sample(image=gray))
    assert torch.allclose(out.image, torch.tensor(0.6))
    gray_uint8 = torch.full((3, 20, 50), 153, dtype=torch.uint8)
    out = RandomPad(max_ratio=1.0, p=1.0)(Sample(image=gray_uint8))
    assert out.image.dtype == torch.uint8 and torch.all(out.image == 153)

    # Non-geometric targets (e.g. a LaTeX label) are kept, invalid geometries are rejected
    assert RandomPad(p=1.0)(Sample(image=img, target="x ^ { 2 }")).target == "x ^ { 2 }"
    with pytest.raises(ValueError):
        RandomPad(p=1.0)(Sample(image=img, target=np.zeros((2, 2), dtype=np.float32)))

    # p=0: unchanged
    sample = Sample(image=img, target=boxes)
    assert RandomPad(p=0.0)(sample) is sample


# ----------------------------------------------------------------------------
# End-to-end tests for SampleCompose with geometric and photometric transforms
# ----------------------------------------------------------------------------


def _make_pipeline():
    return SampleCompose([
        RandomHorizontalFlip(p=1.0),
        RandomRotate(max_angle=10.0, expand=False),
        RandomCrop(scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        RandomResize(
            scale_range=(0.8, 1.2),
            preserve_aspect_ratio=True,
            symmetric_pad=True,
            p=1.0,
        ),
        ColorInversion(min_val=0.7),
        GaussianNoise(mean=0.0, std=0.1),
        ChannelShuffle(),
        RandomShadow((0.2, 0.8)),
        RandomApply(RandomHorizontalFlip(p=1.0), p=1.0),
        OneOf([
            RandomRotate(max_angle=5.0, expand=False),
            RandomCrop(scale=(0.9, 1.0), ratio=(0.95, 1.05)),
        ]),
        ImageTorchvisionTransform(RandomGrayscale(p=0.15)),
    ])


def test_samplecompose_end_to_end_boxes():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    input_t = torch.rand((3, 64, 64), dtype=torch.float32)
    targets = {
        "boxes": np.array(
            [
                [0.1, 0.1, 0.4, 0.4],
                [0.5, 0.5, 0.9, 0.9],
            ],
            dtype=np.float32,
        )
    }

    transforms = _make_pipeline()
    data = transforms(Sample(image=input_t, target=targets))
    out_img, out_targets = data.image, data.target

    # image checks
    assert isinstance(out_img, torch.Tensor)
    assert out_img.ndim == 3
    assert out_img.shape[0] == 3
    assert torch.all((out_img >= 0) & (out_img <= 1))

    # target checks
    assert isinstance(out_targets, dict)
    assert "boxes" in out_targets
    boxes = out_targets["boxes"]
    assert isinstance(boxes, np.ndarray)

    if len(boxes) > 0:
        # must stay boxes
        assert boxes.ndim == 2
        assert boxes.shape[1] == 4
        # geometry validity
        assert np.all(boxes[:, 2] >= boxes[:, 0])
        assert np.all(boxes[:, 3] >= boxes[:, 1])
        assert np.all(np.isfinite(boxes))
        assert np.all((boxes >= 0) & (boxes <= 1))

    # immutability check
    np.testing.assert_array_equal(
        targets["boxes"],
        np.array(
            [
                [0.1, 0.1, 0.4, 0.4],
                [0.5, 0.5, 0.9, 0.9],
            ],
            dtype=np.float32,
        ),
    )


def test_samplecompose_end_to_end_polygons():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    input_t = torch.rand((3, 64, 64), dtype=torch.float32)
    targets = {
        "polygons": np.array(
            [
                [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
                [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]],
            ],
            dtype=np.float32,
        )
    }

    transforms = _make_pipeline()
    data = transforms(Sample(image=input_t, target=targets))
    out_img, out_targets = data.image, data.target

    # image checks
    assert isinstance(out_img, torch.Tensor)
    assert out_img.ndim == 3
    assert out_img.shape[0] == 3
    assert torch.all((out_img >= 0) & (out_img <= 1))

    # target checks
    assert isinstance(out_targets, dict)
    assert "polygons" in out_targets
    polys = out_targets["polygons"]
    assert isinstance(polys, np.ndarray)

    if len(polys) > 0:
        assert polys.ndim == 3
        assert polys.shape[1:] == (4, 2)
        # geometry validity
        assert np.all(np.isfinite(polys))
        assert np.all((polys >= 0) & (polys <= 1))
        # ensure valid polygon structure (non-degenerate)
        assert np.all(np.linalg.norm(polys[:, 1] - polys[:, 0], axis=1) > 0)

    # immutability check
    np.testing.assert_array_equal(
        targets["polygons"],
        np.array(
            [
                [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
                [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]],
            ],
            dtype=np.float32,
        ),
    )


@pytest.mark.parametrize("input_dtype", [torch.float32, torch.uint8])
def test_random_glare_and_lighting(input_dtype):
    img = (
        torch.rand((3, 64, 96))
        if input_dtype == torch.float32
        else torch.randint(0, 255, (3, 64, 96), dtype=torch.uint8)
    )
    for transfo in (RandomGlare((0.2, 0.7)), RandomLighting((0.1, 0.4))):
        out = transfo(Sample(image=img)).image
        assert out.shape == img.shape and out.dtype == input_dtype
        if input_dtype == torch.float32:
            assert float(out.min()) >= 0 and float(out.max()) <= 1
        assert "range" in repr(transfo)


@pytest.mark.parametrize("use_polygons", [False, True])
def test_random_perspective(use_polygons):
    np.random.seed(0)
    img = torch.rand((3, 100, 150))
    boxes = np.array([[0.1, 0.1, 0.4, 0.3], [0.5, 0.6, 0.9, 0.8]], dtype=np.float32)
    if use_polygons:
        target = np.stack(
            [
                np.stack([boxes[:, 0], boxes[:, 1]], 1),
                np.stack([boxes[:, 2], boxes[:, 1]], 1),
                np.stack([boxes[:, 2], boxes[:, 3]], 1),
                np.stack([boxes[:, 0], boxes[:, 3]], 1),
            ],
            axis=1,
        )
    else:
        target = boxes
    mask = torch.ones((100, 150), dtype=torch.bool)

    # no distortion: identity on the geometries
    out = RandomPerspective(0.0)(Sample(image=img, target=target, mask=mask))
    assert np.allclose(out.target, target, atol=1e-3) and bool(out.mask.all())

    # distortion: content shrinks, geometries stay in [0, 1] with the same format, padding is masked out
    out = RandomPerspective(0.25)(Sample(image=img, target=target, mask=mask))
    assert out.image.shape == img.shape and out.target.shape == target.shape
    assert out.target.min() >= 0 and out.target.max() <= 1 and not bool(out.mask.all())
    if not use_polygons:
        assert np.all(out.target[:, 2:] > out.target[:, :2])

    # multi-class dict: every class gets the same warp, empty classes are kept
    out = RandomPerspective(0.25)(Sample(image=img, target={"a": boxes, "b": boxes.copy(), "c": np.zeros((0, 4))}))
    assert np.allclose(out.target["a"], out.target["b"]) and out.target["c"].shape == (0, 4)
    assert not np.allclose(out.target["a"], boxes)


def test_random_pad_class_target():
    # A class target (e.g. font style) is not a box: it is left unchanged
    target = np.array([1, 0, 2], dtype=np.int64)
    out = RandomPad(max_ratio=0.5, p=1.0)(Sample(image=torch.rand((3, 20, 50)), target=target))
    assert out.target is target


def test_random_low_resolution():
    transfo = RandomLowResolution(height_range=(14, 20), p=1.0)
    assert repr(transfo) == "RandomLowResolution(height_range=(14, 20), p=1.0)"
    with pytest.raises(ValueError):
        RandomLowResolution(height_range=(20, 14))
    boxes = np.array([[0.1, 0.2, 0.5, 0.6]], dtype=np.float32)
    for dtype in (torch.float32, torch.uint8):
        img = torch.rand((3, 64, 256)) if dtype == torch.float32 else torch.randint(0, 256, (3, 64, 256), dtype=dtype)
        out = transfo(Sample(image=img, target=boxes, mask=torch.ones((64, 256), dtype=torch.bool)))
        h, w = out.image.shape[-2:]
        # Shrunk with its aspect ratio, the relative boxes are unchanged
        assert 14 <= h <= 20 and abs(w - 256 * h / 64) <= 1 and out.image.dtype == dtype
        assert out.target is boxes and out.mask.shape == (h, w) and out.mask.dtype == torch.bool
    # Images already smaller are left unchanged, as with p=0
    small = Sample(image=torch.rand((3, 10, 40)))
    assert transfo(small) is small
    big = Sample(image=torch.rand((3, 64, 64)))
    assert RandomLowResolution(p=0.0)(big) is big


def test_jpeg_compression():
    transfo = JPEGCompression(quality_range=(30, 30), p=1.0)
    assert repr(transfo) == "JPEGCompression(quality_range=(30, 30), p=1.0)"
    with pytest.raises(ValueError):
        JPEGCompression(quality_range=(0, 50))
    torch.manual_seed(0)
    img = torch.rand((3, 32, 64))
    out = transfo(Sample(image=img))
    assert out.image.shape == img.shape and out.image.dtype == torch.float32
    assert 0 <= out.image.min() and out.image.max() <= 1 and not torch.equal(out.image, img)
    img_uint8 = (img * 255).to(torch.uint8)
    out = transfo(Sample(image=img_uint8))
    assert out.image.dtype == torch.uint8 and out.image.shape == img.shape
    # A flat image survives the compression
    flat = torch.full((3, 32, 64), 0.5)
    assert torch.allclose(JPEGCompression((90, 90), p=1.0)(Sample(image=flat)).image, flat, atol=2 / 255)


def test_random_color_cast():
    transfo = RandomColorCast(max_gain=0.05, p=1.0)
    assert repr(transfo) == "RandomColorCast(max_gain=0.05, p=1.0)"
    with pytest.raises(ValueError):
        RandomColorCast(max_gain=-0.1)
    img = torch.full((3, 16, 16), 0.8)
    out = transfo(Sample(image=img)).image
    gains = out[:, 0, 0] / 0.8
    assert torch.all((gains >= 0.95 - 1e-6) & (gains <= 1.05 + 1e-6))
    # Each channel has a single gain
    assert torch.allclose(out, out[:, :1, :1].expand_as(out))
    out = transfo(Sample(image=torch.full((3, 16, 16), 255, dtype=torch.uint8))).image
    assert out.dtype == torch.uint8 and out.min() >= 242
