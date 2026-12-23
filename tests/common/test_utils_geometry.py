from copy import deepcopy
from math import hypot

import cv2
import numpy as np
import pytest

from doctr.io import DocumentFile
from doctr.utils import geometry


def test_bbox_to_polygon():
    assert geometry.bbox_to_polygon(((0, 0), (1, 1))) == ((0, 0), (1, 0), (1, 1), (0, 1))
    # the corners go around the box, so the polygon is not self-intersecting
    assert cv2.contourArea(np.array(geometry.bbox_to_polygon(((0, 0), (10, 10))), dtype=np.float32)) == 100


def test_polygon_to_bbox():
    assert geometry.polygon_to_bbox(((0, 0), (1, 0), (1, 1), (0, 1))) == ((0, 0), (1, 1))


def test_order_points():
    # bbox format (xmin, ymin, xmax, ymax)
    bbox = np.array([1, 2, 5, 6])
    expected_bbox = np.array([
        [1, 2],  # top-left
        [5, 2],  # top-right
        [5, 6],  # bottom-right
        [1, 6],  # bottom-left
    ])
    out_bbox = geometry.order_points(bbox)
    assert np.all(out_bbox == expected_bbox)

    # quadrangle (unordered)
    quad = np.array([
        [5, 6],  # br
        [1, 2],  # tl
        [1, 6],  # bl
        [5, 2],  # tr
    ])
    expected_quad = expected_bbox
    out_quad = geometry.order_points(quad)
    assert np.all(out_quad == expected_quad)

    # already ordered quad
    ordered_quad = expected_bbox.copy()
    out_ordered = geometry.order_points(ordered_quad)
    assert np.all(out_ordered == expected_bbox)

    # float inputs
    quad_float = quad.astype(np.float32)
    out_float = geometry.order_points(quad_float)
    assert out_float.dtype == quad_float.dtype
    assert np.allclose(out_float, expected_quad)

    # int16 area overflow
    quad_int16 = np.array([[400, 450], [100, 100], [100, 420], [400, 130]], dtype=np.int16)
    out_int16 = geometry.order_points(quad_int16)
    assert out_int16.dtype == np.int16
    assert np.all(out_int16 == np.array([[100, 100], [400, 130], [400, 450], [100, 420]]))

    with pytest.raises(ValueError):
        geometry.order_points(np.array([1, 2, 3]))  # wrong shape

    with pytest.raises(ValueError):
        geometry.order_points(np.zeros((5, 2)))  # too many points


def test_detach_scores():
    # box test
    boxes = np.array([[0.1, 0.1, 0.2, 0.2, 0.9], [0.15, 0.15, 0.2, 0.2, 0.8]])
    pred = geometry.detach_scores([boxes])
    target1 = np.array([[0.1, 0.1, 0.2, 0.2], [0.15, 0.15, 0.2, 0.2]])
    target2 = np.array([0.9, 0.8])
    assert np.all(pred[0] == target1) and np.all(pred[1] == target2)
    # polygon test
    boxes = np.array([
        [[0.1, 0.1], [0.2, 0.2], [0.15, 0.25], [0.05, 0.15], [0.0, 0.9]],
        [[0.15, 0.15], [0.2, 0.2], [0.15, 0.25], [0.05, 0.15], [0.0, 0.8]],
    ])
    pred = geometry.detach_scores([boxes])
    target1 = np.array([
        [[0.1, 0.1], [0.2, 0.2], [0.15, 0.25], [0.05, 0.15]],
        [[0.15, 0.15], [0.2, 0.2], [0.15, 0.25], [0.05, 0.15]],
    ])
    target2 = np.array([0.9, 0.8])
    assert np.all(pred[0] == target1) and np.all(pred[1] == target2)
    # no pages
    assert geometry.detach_scores([]) == ([], [])
    # a page without any box
    loc_preds, obj_scores = geometry.detach_scores([np.zeros((0, 5))])
    assert loc_preds[0].shape == (0, 4) and obj_scores[0].shape == (0,)


def test_resolve_enclosing_bbox():
    assert geometry.resolve_enclosing_bbox([((0, 0.5), (1, 0)), ((0.5, 0), (1, 0.25))]) == ((0, 0), (1, 0.5))
    pred = geometry.resolve_enclosing_bbox(np.array([[0.1, 0.1, 0.2, 0.2], [0.15, 0.15, 0.2, 0.2]]))
    assert pred.all() == np.array([0.1, 0.1, 0.2, 0.2]).all()


def test_resolve_enclosing_rbbox():
    box1 = np.asarray([[0.1, 0.1], [0.2, 0.2], [0.15, 0.25], [0.05, 0.15]])
    box2 = np.asarray([[0.5, 0.5], [0.6, 0.6], [0.55, 0.65], [0.45, 0.55]])

    pred = geometry.resolve_enclosing_rbbox([box1, box2])
    expected_raw = np.asarray([[0.05, 0.15], [0.1, 0.1], [0.6, 0.6], [0.55, 0.65]])
    target = geometry.order_points(expected_raw)
    assert np.allclose(pred, target, atol=1e-3)


def test_resolve_enclosing_rbbox_straight_box():
    box = ((0.125, 0.25), (0.875, 0.75))
    expected = np.array([[0.125, 0.25], [0.875, 0.25], [0.875, 0.75], [0.125, 0.75]])
    np.testing.assert_allclose(geometry.resolve_enclosing_rbbox([box]), expected, rtol=0, atol=1e-6)


def test_remap_boxes():
    pred = geometry.remap_boxes(
        np.asarray([[[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]]), (10, 10), (20, 20)
    )
    target = np.asarray([[[0.375, 0.375], [0.375, 0.625], [0.625, 0.375], [0.625, 0.625]]])
    assert np.all(pred == target)

    pred = geometry.remap_boxes(
        np.asarray([[[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]]), (10, 10), (20, 10)
    )
    target = np.asarray([[[0.25, 0.375], [0.25, 0.625], [0.75, 0.375], [0.75, 0.625]]])
    assert np.all(pred == target)

    # Integer boxes are remapped like float ones, instead of being truncated to 0
    pred = geometry.remap_boxes(np.asarray([[[0, 0], [1, 0], [1, 1], [0, 1]]]), (10, 10), (20, 20))
    target = np.asarray([[[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]])
    assert np.all(pred == target)

    with pytest.raises(ValueError):
        geometry.remap_boxes(
            np.asarray([[[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]]), (80, 40, 150), (160, 40)
        )

    with pytest.raises(ValueError):
        geometry.remap_boxes(np.asarray([[[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]]), (80, 40), (160,))

    orig_dimension = (100, 100)
    dest_dimensions = (200, 100)
    # Unpack dimensions
    height_o, width_o = orig_dimension
    height_d, width_d = dest_dimensions

    orig_box = np.asarray([[[0.25, 0.25], [0.25, 0.25], [0.75, 0.75], [0.75, 0.75]]])

    pred = geometry.remap_boxes(orig_box, orig_dimension, dest_dimensions)

    # Switch to absolute coords
    orig = np.stack((orig_box[:, :, 0] * width_o, orig_box[:, :, 1] * height_o), axis=2)[0]
    dest = np.stack((pred[:, :, 0] * width_d, pred[:, :, 1] * height_d), axis=2)[0]

    len_orig = hypot(orig[0][0] - orig[2][0], orig[0][1] - orig[2][1])
    len_dest = hypot(dest[0][0] - dest[2][0], dest[0][1] - dest[2][1])
    assert len_orig == len_dest

    alpha_orig = np.rad2deg(np.arctan((orig[0][1] - orig[2][1]) / (orig[0][0] - orig[2][0])))
    alpha_dest = np.rad2deg(np.arctan((dest[0][1] - dest[2][1]) / (dest[0][0] - dest[2][0])))
    assert alpha_orig == alpha_dest


def test_rotate_boxes():
    boxes = np.array([[0.1, 0.1, 0.8, 0.3, 0.5]])
    rboxes = np.array([[0.1, 0.1], [0.8, 0.1], [0.8, 0.3], [0.1, 0.3]])
    # Angle = 0
    rotated = geometry.rotate_boxes(boxes, angle=0.0, orig_shape=(1, 1))
    assert np.all(rotated == rboxes)
    # Angle < 1:
    rotated = geometry.rotate_boxes(boxes, angle=0.5, orig_shape=(1, 1))
    assert np.all(rotated == rboxes)
    # Angle = 30
    rotated = geometry.rotate_boxes(boxes, angle=30, orig_shape=(1, 1))
    assert rotated.shape == (1, 4, 2)

    boxes = np.array([[0.0, 0.0, 0.6, 0.2, 0.5]])
    # Angle = -90:
    rotated = geometry.rotate_boxes(boxes, angle=-90, orig_shape=(1, 1), min_angle=0)
    assert np.allclose(rotated, np.array([[[1, 0.0], [1, 0.6], [0.8, 0.6], [0.8, 0.0]]]))
    # Angle = 90
    rotated = geometry.rotate_boxes(boxes, angle=+90, orig_shape=(1, 1), min_angle=0)
    assert np.allclose(rotated, np.array([[[0, 1.0], [0, 0.4], [0.2, 0.4], [0.2, 1.0]]]))

    # A quarter turn is not a small angle
    rotated = geometry.rotate_boxes(boxes, angle=+90, orig_shape=(1, 1))
    assert np.allclose(rotated, np.array([[[0, 1.0], [0, 0.4], [0.2, 0.4], [0.2, 1.0]]]))

    # Integer boxes are rotated like float ones
    boxes = np.array([[0, 0, 1, 1]])
    rotated = geometry.rotate_boxes(boxes, angle=30, orig_shape=(1, 1))
    assert np.allclose(rotated, geometry.rotate_boxes(boxes.astype(np.float32), angle=30, orig_shape=(1, 1)))


def test_rotate_abs_points():
    points = np.array([[10.0, 0.0], [0.0, 10.0]])
    rotated = geometry.rotate_abs_points(points, 90.0)
    assert np.allclose(rotated, np.array([[0.0, 10.0], [-10.0, 0.0]]))
    # Integer points are rotated like float ones, instead of being collapsed to the origin
    rotated = geometry.rotate_abs_points(points.astype(int), 30.0)
    assert np.allclose(rotated, geometry.rotate_abs_points(points, 30.0))
    assert np.allclose(rotated[0], [10 * np.cos(np.pi / 6), 5.0])


def test_rotate_image():
    img = np.ones((32, 64, 3), dtype=np.float32)
    rotated = geometry.rotate_image(img, 30.0)
    assert rotated.shape[:-1] == (32, 64)
    assert rotated[0, 0, 0] == 0
    assert rotated[0, :, 0].sum() > 1

    # Expand
    rotated = geometry.rotate_image(img, 30.0, expand=True)
    assert rotated.shape[:-1] == (60, 120)
    assert rotated[0, :, 0].sum() <= 1

    # Expand
    rotated = geometry.rotate_image(img, 30.0, expand=True, preserve_origin_shape=True)
    assert rotated.shape[:-1] == (32, 64)
    assert rotated[0, :, 0].sum() <= 1

    # Expand with 90° rotation
    rotated = geometry.rotate_image(img, 90.0, expand=True)
    assert rotated.shape[:-1] == (64, 128)
    assert rotated[0, :, 0].sum() <= 1

    # Grayscale images (H, W) and (H, W, 1) are rotated like each channel of a color one
    img = np.random.default_rng(0).random((32, 64, 3), dtype=np.float32)
    for kwargs, shape in [
        ({}, (32, 64)),
        ({"expand": True}, (60, 120)),
        ({"expand": True, "preserve_origin_shape": True}, (32, 64)),
    ]:
        color = geometry.rotate_image(img, 30.0, **kwargs)
        rotated = geometry.rotate_image(img[..., 0], 30.0, **kwargs)
        assert rotated.shape == shape
        np.testing.assert_allclose(rotated, color[..., 0], rtol=0, atol=1e-6)
        # The trailing channel axis is kept
        rotated = geometry.rotate_image(img[..., :1], 30.0, **kwargs)
        assert rotated.shape == (*shape, 1)
        np.testing.assert_allclose(rotated, color[..., :1], rtol=0, atol=1e-6)
    rotated = geometry.rotate_image(img[..., :1], 90.0, expand=True)
    assert rotated.shape == (64, 128, 1)
    np.testing.assert_allclose(rotated, geometry.rotate_image(img, 90.0, expand=True)[..., :1], rtol=0, atol=1e-6)


def test_remove_image_padding():
    img = np.ones((32, 64, 3), dtype=np.float32)
    padded = np.pad(img, ((10, 10), (20, 20), (0, 0)))
    cropped = geometry.remove_image_padding(padded)
    assert np.all(cropped == img)

    # No padding
    cropped = geometry.remove_image_padding(img)
    assert np.all(cropped == img)

    # Grayscale images are supported as well
    gray = np.pad(np.ones((16, 16), dtype=np.uint8), ((3, 4), (5, 6)))
    assert np.all(geometry.remove_image_padding(gray) == np.ones((16, 16), dtype=np.uint8))

    # Fully black image: nothing to crop, must not raise
    black = np.zeros((32, 64, 3), dtype=np.float32)
    assert geometry.remove_image_padding(black) is black


@pytest.mark.parametrize(
    "abs_geoms, img_size, rel_geoms",
    [
        # Full image (boxes)
        [np.array([[0, 0, 32, 32]]), (32, 32), np.array([[0, 0, 1, 1]], dtype=np.float32)],
        # Full image (polygons)
        [
            np.array([[[0, 0], [32, 0], [32, 32], [0, 32]]]),
            (32, 32),
            np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]], dtype=np.float32),
        ],
        # Quarter image (boxes)
        [np.array([[0, 0, 16, 16]]), (32, 32), np.array([[0, 0, 0.5, 0.5]], dtype=np.float32)],
        # Quarter image (polygons)
        [
            np.array([[[0, 0], [16, 0], [16, 16], [0, 16]]]),
            (32, 32),
            np.array([[[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]], dtype=np.float32),
        ],
    ],
)
def test_convert_to_relative_coords(abs_geoms, img_size, rel_geoms):
    assert np.all(geometry.convert_to_relative_coords(abs_geoms, img_size) == rel_geoms)

    # Wrong format
    with pytest.raises(ValueError):
        geometry.convert_to_relative_coords(np.zeros((3, 5)), (32, 32))


def test_estimate_page_angle():
    straight_polys = np.array([
        [[0.3, 0.3], [0.4, 0.3], [0.4, 0.4], [0.3, 0.4]],
        [[0.4, 0.4], [0.5, 0.4], [0.5, 0.5], [0.4, 0.5]],
        [[0.5, 0.5], [0.6, 0.5], [0.6, 0.6], [0.5, 0.6]],
    ])
    rotated_polys = geometry.rotate_boxes(straight_polys, angle=20, orig_shape=(512, 512))
    angle = geometry.estimate_page_angle(rotated_polys)
    assert np.isclose(angle, 20)
    # Test divide by zero / NaN
    invalid_poly = np.array([[[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]])
    angle = geometry.estimate_page_angle(invalid_poly)
    assert angle == 0.0
    # A degenerate polygon among valid ones must be ignored, not collapse the whole estimate to 0
    angle = geometry.estimate_page_angle(np.concatenate([rotated_polys, invalid_poly], axis=0))
    assert np.isclose(angle, 20)
    # Unsigned integer coordinates must not wrap around when subtracted
    abs_poly = np.array([[[100, 100], [200, 110], [200, 150], [100, 140]]])
    expected = geometry.estimate_page_angle(abs_poly.astype(np.float64))
    assert np.isclose(geometry.estimate_page_angle(abs_poly.astype(np.uint16)), expected)
    assert np.isclose(expected, -np.degrees(np.arctan(0.1)))


@pytest.mark.parametrize("angle", [0, 45, 89.5, 90, 91, 135, 180, -179, -135, -90, -45])
def test_estimate_page_angle_all_orientations(angle):
    # The words are oriented, so a page on its side or upside down has an angle of its own. The words are tilted by up
    # to 0.4 degrees around it, and some are read upside down
    straight = np.array([[[0, 0], [60, 0], [60, 20], [0, 20]]], dtype=np.float32)
    polys = np.concatenate([
        geometry.rotate_boxes(straight, angle=angle + delta, orig_shape=(1, 1), min_angle=0)
        for delta in (-0.4, -0.2, 0, 0.2, 0.4)
    ])
    polys = np.concatenate([polys, np.roll(polys[:2], 2, axis=1)])
    difference = (geometry.estimate_page_angle(polys) - angle + 180) % 360 - 180
    assert abs(difference) <= 0.4


@pytest.mark.parametrize(
    "orientations",
    [
        [0, 180],  # half of the words read upside down
        [0] * 6 + [180] * 6,
        [0] * 9 + [90] * 6 + [180] * 5,
        [0] * 4 + [90] * 5,  # an upright page with more vertical words than horizontal ones
        [0] * 5 + [-90] * 7,
        [0] * 4 + [90] * 8,
    ],
)
@pytest.mark.parametrize("tilt", [0, 1.5, -20])
def test_estimate_page_angle_mixed_orientations(orientations, tilt):
    straight = np.array([[[0, 0], [60, 0], [60, 20], [0, 20]]], dtype=np.float32)
    polys = np.concatenate([
        geometry.rotate_boxes(straight, angle=orientation + tilt, orig_shape=(1, 1), min_angle=0)
        for orientation in orientations
    ])
    assert np.isclose(geometry.estimate_page_angle(polys), tilt, atol=1e-3)


@pytest.mark.parametrize(
    "angles, expected",
    [
        ([90] * 6 + [-90] * 3 + [0], 90),  # a single upright word doesn't make the page upright
        ([60] * 6 + [150, 240, -30, -30], 60),
        ([41, 43, 44, 46, 47, 49], 45),  # on both sides of 45 degrees
        ([131, 133, 134, 136, 137, 139], 135),
    ],
)
def test_estimate_page_angle_words(angles, expected):
    straight = np.array([[[0, 0], [60, 0], [60, 20], [0, 20]]], dtype=np.float32)
    polys = np.concatenate([
        geometry.rotate_boxes(straight, angle=angle, orig_shape=(1, 1), min_angle=0) for angle in angles
    ])
    assert np.isclose(geometry.estimate_page_angle(polys), expected, atol=1e-3)


def test_extract_crops(mock_pdf):
    doc_img = DocumentFile.from_pdf(mock_pdf)[0]
    num_crops = 2
    rel_boxes = np.array(
        [[idx / num_crops, idx / num_crops, (idx + 1) / num_crops, (idx + 1) / num_crops] for idx in range(num_crops)],
        dtype=np.float32,
    )
    abs_boxes = np.array(
        [
            [
                int(idx * doc_img.shape[1] / num_crops),
                int(idx * doc_img.shape[0]) / num_crops,
                int((idx + 1) * doc_img.shape[1] / num_crops),
                int((idx + 1) * doc_img.shape[0] / num_crops),
            ]
            for idx in range(num_crops)
        ],
        dtype=np.float32,
    )

    with pytest.raises(AssertionError):
        geometry.extract_crops(doc_img, np.zeros((1, 5)))

    for boxes in (rel_boxes, abs_boxes):
        croped_imgs = geometry.extract_crops(doc_img, boxes)
        # Number of crops
        assert len(croped_imgs) == num_crops
        # Data type and shape
        assert all(isinstance(crop, np.ndarray) for crop in croped_imgs)
        assert all(crop.ndim == 3 for crop in croped_imgs)

    # Identity
    assert np.all(doc_img == geometry.extract_crops(doc_img, np.array([[0, 0, 1, 1]], dtype=np.float32))[0])

    # Identical boxes must yield identical crops regardless of their position in the batch
    gradient_img = np.tile(np.arange(100, dtype=np.uint8).reshape(100, 1, 1), (1, 100, 3))
    same_box = [0.1, 0.1, 0.2, 0.2]
    identical_crops = geometry.extract_crops(gradient_img, np.array([same_box, same_box, same_box], dtype=np.float32))
    assert all(np.array_equal(crop, identical_crops[0]) for crop in identical_crops)

    # A box starting before the image is cropped to its visible part, instead of an empty crop
    for box, expected in (
        ([-0.2, -0.1, 0.3, 0.4], gradient_img[:41, :31]),  # relative, the last index is included
        ([-20, -10, 30, 40], gradient_img[:40, :30]),  # absolute
    ):
        assert np.array_equal(geometry.extract_crops(gradient_img, np.array([box]))[0], expected)
    # A box entirely before the image gives an empty crop
    for box in ([-0.5, -0.5, -0.2, -0.2], [-50, -50, -20, -20]):
        assert geometry.extract_crops(gradient_img, np.array([box]))[0].size == 0

    # No box
    assert geometry.extract_crops(doc_img, np.zeros((0, 4))) == []


def test_extract_rcrops_unsigned_horizontal():
    img = np.arange(32 * 48, dtype=np.uint8).reshape(32, 48)
    # Both the horizontal edges and the vertical edges have a negative component.
    polys = np.array([[[10, 10], [40, 6], [38, 16], [8, 20]]], dtype=np.uint8)
    crop = geometry.extract_rcrops(img, polys, assume_horizontal=True)[0]
    assert crop.shape == (10, 30)
    np.testing.assert_array_equal(crop, geometry.extract_rcrops(img, polys.astype(np.int32), assume_horizontal=True)[0])


@pytest.mark.parametrize("assume_horizontal", [True, False])
def test_extract_rcrops(mock_pdf, assume_horizontal):
    doc_img = DocumentFile.from_pdf(mock_pdf)[0]
    num_crops = 2
    rel_boxes = np.array(
        [
            [
                [idx / num_crops, idx / num_crops],
                [idx / num_crops + 0.1, idx / num_crops],
                [idx / num_crops + 0.1, idx / num_crops + 0.1],
                [idx / num_crops, idx / num_crops],
            ]
            for idx in range(num_crops)
        ],
        dtype=np.float32,
    )
    abs_boxes = deepcopy(rel_boxes)
    abs_boxes[:, :, 0] *= doc_img.shape[1]
    abs_boxes[:, :, 1] *= doc_img.shape[0]
    abs_boxes = abs_boxes.astype(np.int64)

    with pytest.raises(AssertionError):
        geometry.extract_rcrops(doc_img, np.zeros((1, 8)), assume_horizontal=assume_horizontal)
    for boxes in (rel_boxes, abs_boxes):
        croped_imgs = geometry.extract_rcrops(doc_img, boxes, assume_horizontal=assume_horizontal)
        # Number of crops
        assert len(croped_imgs) == num_crops
        # Data type and shape
        assert all(isinstance(crop, np.ndarray) for crop in croped_imgs)
        assert all(crop.ndim == 3 for crop in croped_imgs)

    # Zero-width boxes yield an empty crop, without shifting the other crops
    collapsed_boxes = np.array(
        [[[x, 0.25], [x, 0.25], [x, 0.75], [x, 0.75]] for x in (0.0, 0.5, 1.0)] + [[[0.5, 0.5]] * 4],
        dtype=np.float32,
    )
    croped_imgs = geometry.extract_rcrops(
        doc_img, np.concatenate([rel_boxes, collapsed_boxes]), assume_horizontal=assume_horizontal
    )
    assert len(croped_imgs) == num_crops + len(collapsed_boxes)
    assert all(crop.size > 0 for crop in croped_imgs[:num_crops])
    assert all(crop.shape == (0, 0, 3) and crop.dtype == doc_img.dtype for crop in croped_imgs[num_crops:])

    # No box
    assert geometry.extract_rcrops(doc_img, np.zeros((0, 4, 2)), assume_horizontal=assume_horizontal) == []


@pytest.mark.parametrize("angle", [5, 12, -5, -12, 90 + 13, 180 + 13, 270 + 13])
@pytest.mark.parametrize("shape", [(800, 600), (600, 800), (700, 700)])
def test_straighten_page_inverse(angle, shape):
    # Sub-degree angles excluded: interpolation blends every pixel at small rotations
    h, w = shape
    page = np.ones((h, w, 3), dtype=np.uint8) * 255
    page[99:102, 99:102] = (255, 0, 0)
    page[99:102, 499:502] = (0, 255, 0)
    page[699:702, 99:102] = (0, 0, 255)
    page[699:702, 499:502] = (255, 255, 0)
    page[399:402, 299:302] = (255, 0, 255)
    dots = [(100, 100), (500, 100), (100, 700), (500, 700), (300, 400)]
    colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

    straightened, m_inv = geometry.straighten_page(page, angle)

    errors = []
    for (dx, dy), colour in zip(dots, colours):
        mask = np.all(straightened == colour, axis=-1)
        found = np.argwhere(mask)
        if len(found) == 0:
            continue
        fy, fx = found.mean(axis=0)
        recovered = (np.array([float(fx), float(fy), 1.0]) @ m_inv.T)[:2]
        errors.append(np.linalg.norm(recovered - np.array([float(dx), float(dy)])))

    if len(errors) == 0:
        return
    assert max(errors) < 0.6, f"Max remap error {max(errors):.4f}px exceeds 0.6px threshold"


def test_straighten_page_projected_corner_clamp():
    # Regression: fp error can project a content corner to cx=-1; negative slice collapsed the crop to a 1px strip
    h, w = 2291, 2025
    angle = 30
    page = np.ones((h, w, 3), dtype=np.uint8) * 255
    # 9x9 dots at interior positions (>= 200px from any edge)
    dots = [(200, 200), (500, 500), (w // 2, h // 2), (w - 300, h - 300), (w - 300, 300), (300, h - 300)]
    colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    for (dx, dy), colour in zip(dots, colours):
        page[dy - 9 : dy + 10, dx - 9 : dx + 10] = colour

    straightened, m_inv = geometry.straighten_page(page, angle)
    assert straightened.shape[1] > 1, "Crop must not produce a 1-pixel-wide strip"

    errors = []
    for (dx, dy), colour in zip(dots, colours):
        mask = np.all(straightened == colour, axis=-1)
        found = np.argwhere(mask)
        if len(found) == 0:
            continue
        fy, fx = found.mean(axis=0)
        recovered = (np.array([float(fx), float(fy), 1.0]) @ m_inv.T)[:2]
        errors.append(np.linalg.norm(recovered - np.array([float(dx), float(dy)])))

    assert len(errors) > 0, "No fiducial dots survived interpolation"
    assert max(errors) < 0.6, f"Max remap error {max(errors):.4f}px exceeds 0.6px threshold"


@pytest.mark.parametrize("angle", [0, 10, -30])
def test_straighten_page_grayscale(angle):
    page = np.random.default_rng(0).integers(0, 256, (120, 200, 3), dtype=np.uint8)
    straightened, m_inv = geometry.straighten_page(page, angle)
    # A grayscale page is straightened like each channel of a color one
    gray_straightened, gray_m_inv = geometry.straighten_page(np.ascontiguousarray(page[..., 0]), angle)
    assert np.array_equal(gray_straightened, straightened[..., 0])
    assert np.array_equal(gray_m_inv, m_inv)
    # A (H, W, 1) page keeps its channel axis
    gray_straightened, gray_m_inv = geometry.straighten_page(page[..., :1], angle)
    assert gray_straightened.shape == (*straightened.shape[:2], 1)
    assert np.array_equal(gray_straightened, straightened[..., :1])
    assert np.array_equal(gray_m_inv, m_inv)


def test_expand_boxes():
    shape = (1000, 2000)
    boxes = np.array([[0.1, 0.1, 0.2, 0.12]], dtype=np.float32)  # 200 x 20 px
    # 20% of the short side (4 px) on each side
    expanded = geometry.expand_boxes(boxes, shape, 0.2)
    np.testing.assert_allclose(expanded, [[0.098, 0.096, 0.202, 0.124]], atol=1e-6)
    assert expanded.dtype == boxes.dtype
    # Clipped to the image, unchanged without margin or boxes
    assert geometry.expand_boxes(np.array([[0.0, 0.0, 0.1, 0.02]], np.float32), shape, 0.5).min() == 0
    assert geometry.expand_boxes(boxes, shape, 0.0) is boxes
    assert geometry.expand_boxes(np.zeros((0, 4), np.float32), shape, 0.2).shape == (0, 4)
    # Polygons: the same expansion whatever the orientation and the order of the points
    polys = np.array([[[0.1, 0.1], [0.2, 0.1], [0.2, 0.12], [0.1, 0.12]]], dtype=np.float32)
    expected = np.array([[[0.098, 0.096], [0.202, 0.096], [0.202, 0.124], [0.098, 0.124]]])
    np.testing.assert_allclose(geometry.expand_boxes(polys, shape, 0.2), expected, atol=1e-6)
    rolled = np.roll(polys, 1, axis=1)
    np.testing.assert_allclose(geometry.expand_boxes(rolled, shape, 0.2), np.roll(expected, 1, axis=1), atol=1e-6)
    # A vertical box grows by its width
    vertical = np.array([[[0.5, 0.1], [0.51, 0.1], [0.51, 0.3], [0.5, 0.3]]], dtype=np.float32)  # 20 x 200 px
    np.testing.assert_allclose(
        geometry.expand_boxes(vertical, shape, 0.2),
        [[[0.498, 0.096], [0.512, 0.096], [0.512, 0.304], [0.498, 0.304]]],
        atol=1e-6,
    )
    with pytest.raises(ValueError):
        geometry.expand_boxes(boxes, shape, -0.1)
    with pytest.raises(ValueError):
        geometry.expand_boxes(np.zeros((1, 5), np.float32), shape, 0.1)
