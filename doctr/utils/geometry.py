# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from collections.abc import Sequence
from math import ceil

import cv2
import numpy as np

from .common_types import BoundingBox, Polygon4P

__all__ = [
    "bbox_to_polygon",
    "polygon_to_bbox",
    "order_points",
    "resolve_enclosing_bbox",
    "resolve_enclosing_rbbox",
    "rotate_boxes",
    "compute_expanded_shape",
    "rotate_image",
    "remove_image_padding",
    "straighten_page",
    "estimate_page_angle",
    "convert_to_relative_coords",
    "expand_boxes",
    "rotate_abs_geoms",
    "extract_crops",
    "extract_rcrops",
    "detach_scores",
]


def bbox_to_polygon(bbox: BoundingBox) -> Polygon4P:
    """Convert a bounding box to a polygon

    Args:
        bbox: a bounding box

    Returns:
        a polygon with the top left, top right, bottom right and bottom left corners
    """
    return bbox[0], (bbox[1][0], bbox[0][1]), bbox[1], (bbox[0][0], bbox[1][1])


def polygon_to_bbox(polygon: Polygon4P) -> BoundingBox:
    """Convert a polygon to a bounding box

    Args:
        polygon: a polygon

    Returns:
        a bounding box
    """
    x, y = zip(*polygon)
    return (min(x), min(y)), (max(x), max(y))


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order points in the following order: top-left, top-right, bottom-right, bottom-left

    Args:
        pts: array of shape (4, 2) or (4,) with the coordinates of the points

    Returns:
        ordered points in the following order: top-left, top-right, bottom-right, bottom-left
    """
    pts = np.asarray(pts)

    # (xmin, ymin, xmax, ymax)
    if pts.shape == (4,):
        xmin, ymin, xmax, ymax = pts
        return np.array(
            [
                [xmin, ymin],  # top-left
                [xmax, ymin],  # top-right
                [xmax, ymax],  # bottom-right
                [xmin, ymax],  # bottom-left
            ],
            dtype=pts.dtype,
        )

    # (4, 2) quadrangle
    if pts.shape == (4, 2):
        c = pts.mean(axis=0)

        # compute angle of each point around centroid
        angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])

        # sort by angle (counter-clockwise ordering)
        pts = pts[np.argsort(angles)]

        # ensure consistent starting point (top-left)
        start_idx = np.argmin(pts.sum(axis=1))
        pts = np.roll(pts, -start_idx, axis=0)

        # ensure order is TL, TR, BR, BL (clockwise)
        def area(poly):
            # Compute in floating point: integer products overflow their dtype (e.g. int16 beyond 181 px)
            poly = poly.astype(np.result_type(poly.dtype, np.float32))
            return 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1))

        if area(pts) < 0:
            pts = np.roll(pts[::-1], 1, axis=0)

        return pts.astype(pts.dtype)

    raise ValueError(f"Unsupported shape {pts.shape}, expected (4,) or (4,2)")


def detach_scores(boxes: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Detach the objectness scores from box predictions

    Args:
        boxes: list of arrays with boxes of shape (N, 5) or (N, 5, 2)

    Returns:
        a tuple of two lists: the first one contains the boxes without the objectness scores,
        the second one contains the objectness scores
    """

    def _detach(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if boxes.ndim == 2:
            return boxes[:, :-1], boxes[:, -1]
        return boxes[:, :-1], boxes[:, -1, -1]

    if len(boxes) == 0:
        return [], []
    loc_preds, obj_scores = zip(*(_detach(box) for box in boxes))
    return list(loc_preds), list(obj_scores)


def resolve_enclosing_bbox(
    bboxes: Sequence[BoundingBox | Polygon4P | np.ndarray] | np.ndarray,
) -> BoundingBox | np.ndarray:
    """Compute enclosing bbox either from:

    Args:
        bboxes: boxes in one of the following formats:

            - an array of boxes: (*, 4), where boxes have this shape:
            (xmin, ymin, xmax, ymax)

            - a list of BoundingBox

    Returns:
        a (1, 4) array (enclosing boxarray), or a BoundingBox
    """
    if isinstance(bboxes, np.ndarray):
        xmin, ymin, xmax, ymax = np.split(bboxes, 4, axis=1)
        return np.array([xmin.min(), ymin.min(), xmax.max(), ymax.max()])
    else:
        x, y = zip(*[point for box in bboxes for point in box])
        return (min(x), min(y)), (max(x), max(y))


def resolve_enclosing_rbbox(
    rbboxes: Sequence[BoundingBox | Polygon4P | np.ndarray] | np.ndarray, intermed_size: int = 1024
) -> np.ndarray:
    """Compute enclosing rotated bbox either from:

    Args:
        rbboxes: boxes in one of the following formats:

            - an array of boxes: (*, 4, 2), where boxes have this shape:
            (x1, y1), (x2, y2), (x3, y3), (x4, y4)

            - a list of BoundingBox
        intermed_size: size of the intermediate image

    Returns:
        a (4, 2) array (enclosing rotated box)
    """
    if isinstance(rbboxes, np.ndarray):
        cloud = np.concatenate(rbboxes, axis=0)
    else:
        point_sets = []
        for box in rbboxes:
            corners = np.asarray(box)
            if corners.shape == (2, 2):
                # A straight box specifies opposite corners, not a two-point contour.
                (xmin, ymin), (xmax, ymax) = corners
                corners = np.asarray(bbox_to_polygon(((xmin, ymin), (xmax, ymax))), dtype=corners.dtype)
            point_sets.append(corners)
        cloud = np.concatenate(point_sets, axis=0)
    # Convert to absolute for minAreaRect
    rect = cv2.minAreaRect(cloud.astype(np.float32) * intermed_size)
    return order_points(cv2.boxPoints(rect) / intermed_size)


def rotate_abs_points(points: np.ndarray, angle: float = 0.0) -> np.ndarray:
    """Rotate points counter-clockwise.

    Args:
        points: array of size (N, 2)
        angle: angle between -90 and +90 degrees

    Returns:
        Rotated points
    """
    angle_rad = angle * np.pi / 180.0  # compute radian angle for np functions
    # Integer points need a float matrix, otherwise its cosine and sine are truncated to 0 or 1
    rotation_mat = np.array(
        [[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]],
        dtype=np.result_type(points.dtype, np.float32),
    )
    return np.matmul(points, rotation_mat.T)


def compute_expanded_shape(img_shape: tuple[int, int], angle: float) -> tuple[int, int]:
    """Compute the shape of an expanded rotated image

    Args:
        img_shape: the height and width of the image
        angle: angle between -90 and +90 degrees

    Returns:
        the height and width of the rotated image
    """
    # At a quarter turn, a tiny cosine residual can add a pixel when padding is rounded up.
    if angle % 90 == 0:
        return img_shape if angle % 180 == 0 else (img_shape[1], img_shape[0])

    points: np.ndarray = np.array([
        [img_shape[1] / 2, img_shape[0] / 2],
        [-img_shape[1] / 2, img_shape[0] / 2],
    ])

    rotated_points = rotate_abs_points(points, angle)

    wh_shape = 2 * np.abs(rotated_points).max(axis=0)
    return wh_shape[1], wh_shape[0]


def rotate_abs_geoms(
    geoms: np.ndarray,
    angle: float,
    img_shape: tuple[int, int],
    expand: bool = True,
) -> np.ndarray:
    """Rotate a batch of bounding boxes or polygons by an angle around the
    image center.

    Args:
        geoms: (N, 4) or (N, 4, 2) array of ABSOLUTE coordinate boxes
        angle: anti-clockwise rotation angle in degrees
        img_shape: the height and width of the image
        expand: whether the image should be padded to avoid information loss

    Returns:
        A batch of rotated polygons (N, 4, 2)
    """
    # Switch to polygons
    polys = (
        np.stack([geoms[:, [0, 1]], geoms[:, [2, 1]], geoms[:, [2, 3]], geoms[:, [0, 3]]], axis=1)
        if geoms.ndim == 2
        else geoms
    )
    polys = polys.astype(np.float32)

    # Switch to image center as referential
    polys[..., 0] -= img_shape[1] / 2
    polys[..., 1] = img_shape[0] / 2 - polys[..., 1]

    # Rotated them around image center
    rotated_polys = rotate_abs_points(polys.reshape(-1, 2), angle).reshape(-1, 4, 2)
    # Switch back to top-left corner as referential
    target_shape = compute_expanded_shape(img_shape, angle) if expand else img_shape
    # Clip coords to fit since there is no expansion
    rotated_polys[..., 0] = (rotated_polys[..., 0] + target_shape[1] / 2).clip(0, target_shape[1])
    rotated_polys[..., 1] = (target_shape[0] / 2 - rotated_polys[..., 1]).clip(0, target_shape[0])

    return rotated_polys


def remap_boxes(loc_preds: np.ndarray, orig_shape: tuple[int, int], dest_shape: tuple[int, int]) -> np.ndarray:
    """Remaps a batch of rotated locpred (N, 4, 2) expressed for an origin_shape to a destination_shape.
    This does not impact the absolute shape of the boxes, but allow to calculate the new relative RotatedBbox
    coordinates after a resizing of the image.

    Args:
        loc_preds: (N, 4, 2) array of RELATIVE loc_preds
        orig_shape: shape of the origin image
        dest_shape: shape of the destination image

    Returns:
        A batch of rotated loc_preds (N, 4, 2) expressed in the destination referencial
    """
    if len(dest_shape) != 2:
        raise ValueError(f"Mask length should be 2, was found at: {len(dest_shape)}")
    if len(orig_shape) != 2:
        raise ValueError(f"Image_shape length should be 2, was found at: {len(orig_shape)}")
    orig_height, orig_width = orig_shape
    dest_height, dest_width = dest_shape
    # The remapped coordinates are fractional, so integer boxes (e.g. a whole page) are remapped in floating point
    mboxes = loc_preds.astype(np.result_type(loc_preds.dtype, np.float32))
    mboxes[:, :, 0] = ((loc_preds[:, :, 0] * orig_width) + (dest_width - orig_width) / 2) / dest_width
    mboxes[:, :, 1] = ((loc_preds[:, :, 1] * orig_height) + (dest_height - orig_height) / 2) / dest_height

    return mboxes


def rotate_boxes(
    loc_preds: np.ndarray,
    angle: float,
    orig_shape: tuple[int, int],
    min_angle: float = 1.0,
    target_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Rotate a batch of straight bounding boxes (xmin, ymin, xmax, ymax, c) or rotated bounding boxes
    (4, 2) of an angle, if angle > min_angle, around the center of the page.
    If target_shape is specified, the boxes are remapped to the target shape after the rotation. This
    is done to remove the padding that is created by rotate_page(expand=True)

    Args:
        loc_preds: (N, 4) or (N, 4, 2) array of RELATIVE boxes
        angle: angle between -90 and +90 degrees
        orig_shape: shape of the origin image
        min_angle: minimum angle to rotate boxes
        target_shape: shape of the destination image

    Returns:
        A batch of rotated boxes (N, 4, 2): or a batch of straight bounding boxes
    """
    # Change format of the boxes to rotated boxes (in floating point, so that integer boxes can be rotated)
    _boxes = loc_preds.astype(np.result_type(loc_preds.dtype, np.float32))
    if _boxes.ndim == 2:
        _boxes = np.stack(
            [
                _boxes[:, [0, 1]],
                _boxes[:, [2, 1]],
                _boxes[:, [2, 3]],
                _boxes[:, [0, 3]],
            ],
            axis=1,
        )
    # If small angle, return boxes (no rotation)
    if abs(angle) < min_angle or abs(angle) > 90 - min_angle:
        return _boxes
    # Compute rotation matrix
    angle_rad = angle * np.pi / 180.0  # compute radian angle for np functions
    rotation_mat = np.array(
        [[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]], dtype=_boxes.dtype
    )
    # Rotate absolute points
    points: np.ndarray = np.stack((_boxes[:, :, 0] * orig_shape[1], _boxes[:, :, 1] * orig_shape[0]), axis=-1)
    image_center = (orig_shape[1] / 2, orig_shape[0] / 2)
    rotated_points = image_center + np.matmul(points - image_center, rotation_mat)
    rotated_boxes: np.ndarray = np.stack(
        (rotated_points[:, :, 0] / orig_shape[1], rotated_points[:, :, 1] / orig_shape[0]), axis=-1
    )

    # Apply a mask if requested
    if target_shape is not None:
        rotated_boxes = remap_boxes(rotated_boxes, orig_shape=orig_shape, dest_shape=target_shape)

    return rotated_boxes


def _pad_width(image: np.ndarray, h_pad: int, w_pad: int) -> tuple[tuple[int, int], ...]:
    """Pad widths centering an image of shape (H, W) or (H, W, C) in a canvas larger by h_pad x w_pad"""
    return ((h_pad // 2, h_pad - h_pad // 2), (w_pad // 2, w_pad - w_pad // 2)) + ((0, 0),) * (image.ndim - 2)


def _rotation_matrix(height: int, width: int, angle: float) -> np.ndarray:
    """Rotate around the center of the pixel grid, whose indices run from 0 to size - 1."""
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1.0)
    if angle % 90 == 0:
        # At quarter turns the linear part is integral and translations are multiples of half a pixel.
        # A tiny residual can otherwise leave nonzero pixels in the padding.
        matrix = np.rint(2 * matrix) / 2
    return matrix


def rotate_image(
    image: np.ndarray,
    angle: float,
    expand: bool = False,
    preserve_origin_shape: bool = False,
) -> np.ndarray:
    """Rotate an image counterclockwise by an given angle.

    Args:
        image: array of shape (H, W) or (H, W, C)
        angle: rotation angle in degrees, between -90 and +90
        expand: whether the image should be padded before the rotation
        preserve_origin_shape: if expand is set to True, resizes the final output to the original image size

    Returns:
        Rotated array, padded by 0 by default.
    """
    # Compute the expanded padding
    exp_img: np.ndarray
    if expand:
        exp_shape = compute_expanded_shape((image.shape[0], image.shape[1]), angle)
        h_pad, w_pad = (
            int(max(0, ceil(exp_shape[0] - image.shape[0]))),
            int(max(0, ceil(exp_shape[1] - image.shape[1]))),
        )
        exp_img = np.pad(image, _pad_width(image, h_pad, w_pad))
    else:
        exp_img = image

    height, width = exp_img.shape[:2]
    rot_mat = _rotation_matrix(height, width, angle)
    rot_img = cv2.warpAffine(exp_img, rot_mat, (width, height))
    if expand:
        # Pad to get the same aspect ratio
        if (image.shape[0] / image.shape[1]) != (rot_img.shape[0] / rot_img.shape[1]):
            # Pad width
            if (rot_img.shape[0] / rot_img.shape[1]) > (image.shape[0] / image.shape[1]):
                h_pad, w_pad = 0, int(rot_img.shape[0] * image.shape[1] / image.shape[0] - rot_img.shape[1])
            # Pad height
            else:
                h_pad, w_pad = int(rot_img.shape[1] * image.shape[0] / image.shape[1] - rot_img.shape[0]), 0
            rot_img = np.pad(rot_img, _pad_width(rot_img, h_pad, w_pad))
        if preserve_origin_shape:
            # rescale
            rot_img = cv2.resize(rot_img, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)

    if rot_img.ndim < image.ndim:  # cv2 drops a singleton channel axis
        rot_img = rot_img[..., None]

    return rot_img


def remove_image_padding(image: np.ndarray) -> np.ndarray:
    """Remove black border padding from an image

    Args:
        image: numpy tensor to remove padding from

    Returns:
        Image with padding removed
    """
    # Find the bounding box of the non-black region (reduce over every axis but the one of interest)
    rows = np.any(image, axis=tuple(ax for ax in range(image.ndim) if ax != 0))
    cols = np.any(image, axis=tuple(ax for ax in range(image.ndim) if ax != 1))
    if not rows.any():  # fully black image: nothing to crop
        return image
    rmin, rmax = int(np.argmax(rows)), image.shape[0] - 1 - int(np.argmax(rows[::-1]))
    cmin, cmax = int(np.argmax(cols)), image.shape[1] - 1 - int(np.argmax(cols[::-1]))

    return image[rmin : rmax + 1, cmin : cmax + 1]


def straighten_page(
    page: np.ndarray,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Straighten a page by rotating it and cropping to content, returning the straightened image
    and the inverse affine matrix that maps straightened-page coordinates back to the original page.

    Args:
        page: the original page image (H, W) or (H, W, C)
        angle: rotation angle in degrees (between -90 and +90)

    Returns:
        a tuple (straightened, M_inv) where straightened is the page rotated and cropped to the
        non-padded region, and M_inv is a (3, 3) array mapping points in the straightened image's
        pixel space (x, y, 1) back to the original page's pixel space.
    """
    h, w = page.shape[:2]

    # Padding to preserve content after rotation
    exp = compute_expanded_shape((h, w), angle)
    h_pad = int(max(0, np.ceil(exp[0] - h)))
    w_pad = int(max(0, np.ceil(exp[1] - w)))

    pt, pb = h_pad // 2, h_pad - h_pad // 2
    pl, pr = w_pad // 2, w_pad - w_pad // 2

    # A grayscale page (H, W) has no channel axis to leave unpadded
    channels = ((0, 0),) * (page.ndim - 2)
    exp_img = np.pad(page, ((pt, pb), (pl, pr), *channels))
    ph_pad, pw_pad = exp_img.shape[:2]

    # Rotate around the padded image center
    rot_mat = _rotation_matrix(ph_pad, pw_pad, angle)
    rotated = cv2.warpAffine(exp_img, rot_mat, (pw_pad, ph_pad))
    if rotated.ndim < exp_img.ndim:  # cv2 drops a singleton channel axis
        rotated = rotated[..., None]

    # Aspect-ratio padding (applied only on right/bottom so analytic crop stays simple)
    if h_pad > 0 or w_pad > 0:
        if (rotated.shape[0] / rotated.shape[1]) > (h / w):
            w_pad2 = int(rotated.shape[0] * w / h - rotated.shape[1])
            rotated = np.pad(rotated, ((0, 0), (0, w_pad2), *channels))
        else:
            h_pad2 = int(rotated.shape[1] * h / w - rotated.shape[0])
            rotated = np.pad(rotated, ((0, h_pad2), (0, 0), *channels))

    # Analytic crop: project the four content corners through the rotation matrix
    corners = np.array(
        [[pl, pt, 1], [pl + w, pt, 1], [pl + w, pt + h, 1], [pl, pt + h, 1]],
        dtype=np.float64,
    ).T
    # The crop uses pixel edges. Project them in pixel-center coordinates, then shift back.
    corners[:2] -= 0.5
    rc = rot_mat @ corners + 0.5
    cx, cy = max(0, int(np.floor(rc[0].min()))), max(0, int(np.floor(rc[1].min())))
    cropped = rotated[cy:, cx:]

    # Composite forward matrix: crop ∘ rotate ∘ pad
    # cv2.warpAffine treats the rotation matrix as src→dst
    c3 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    r3 = np.vstack([rot_mat, [0, 0, 1]])
    p3 = np.array([[1, 0, pl], [0, 1, pt], [0, 0, 1]], dtype=np.float64)
    m_inv = np.linalg.inv(c3 @ r3 @ p3)

    return cropped, m_inv


def estimate_page_angle(polys: np.ndarray) -> float:
    """Takes a batch of rotated previously ORIENTED polys (N, 4, 2) (rectified by the classifier) and return the
    estimated angle ccw in degrees
    """
    # Differences of unsigned integer coordinates would wrap around
    polys = polys.astype(np.result_type(polys.dtype, np.float32))
    # Compute mean left points and mean right point with respect to the reading direction (oriented polygon)
    xleft = polys[:, 0, 0] + polys[:, 3, 0]
    yleft = polys[:, 0, 1] + polys[:, 3, 1]
    xright = polys[:, 1, 0] + polys[:, 2, 0]
    yright = polys[:, 1, 1] + polys[:, 2, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        angles = np.arctan((yleft - yright) / (xright - xleft)) * 180 / np.pi  # Y axis from top to bottom!
    # Degenerate polygons (0/0) yield NaN: ignore them instead of discarding the whole page estimate,
    # while vertical polygons (x/0 -> +/-inf) legitimately contribute +/-90 degrees through arctan
    angles = angles[np.isfinite(angles)]
    return float(np.median(angles)) if angles.size > 0 else 0.0


def convert_to_relative_coords(geoms: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    """Convert a geometry to relative coordinates

    Args:
        geoms: a set of polygons of shape (N, 4, 2) or of straight boxes of shape (N, 4)
        img_shape: the height and width of the image

    Returns:
        the updated geometry
    """
    # Polygon
    if geoms.ndim == 3 and geoms.shape[1:] == (4, 2):
        polygons: np.ndarray = np.empty(geoms.shape, dtype=np.float32)
        polygons[..., 0] = geoms[..., 0] / img_shape[1]
        polygons[..., 1] = geoms[..., 1] / img_shape[0]
        return polygons.clip(0, 1)
    if geoms.ndim == 2 and geoms.shape[1] == 4:
        boxes: np.ndarray = np.empty(geoms.shape, dtype=np.float32)
        boxes[:, ::2] = geoms[:, ::2] / img_shape[1]
        boxes[:, 1::2] = geoms[:, 1::2] / img_shape[0]
        return boxes.clip(0, 1)

    raise ValueError(f"invalid format for arg `geoms`: {geoms.shape}")


def expand_boxes(boxes: np.ndarray, img_shape: tuple[int, int], margin: float) -> np.ndarray:
    """Expand relative boxes on all sides by a margin relative to their short side, whatever their orientation

    >>> import numpy as np
    >>> from doctr.utils.geometry import expand_boxes
    >>> expand_boxes(np.array([[0.1, 0.1, 0.2, 0.12]]), (1000, 2000), 0.2)  # 4 px on each side of a 200 x 20 px box

    Args:
        boxes: relative straight boxes (N, 4) or polygons (N, 4, 2)
        img_shape: the height and width of the image
        margin: the margin added on each side, relative to the short side of each box (0.1 = 10% of the height of a
            horizontal word box)

    Returns:
        the expanded boxes, clipped to the image
    """
    if margin < 0:
        raise ValueError("`margin` must be non-negative")
    if margin == 0 or boxes.shape[0] == 0:
        return boxes
    scale = np.array([img_shape[1], img_shape[0]], dtype=np.float32)
    if boxes.ndim == 2 and boxes.shape[1] == 4:
        xy = boxes.reshape(-1, 2, 2) * scale
        pad = margin * (xy[:, 1] - xy[:, 0]).min(axis=1, keepdims=True)
        out = np.concatenate([xy[:, 0] - pad, xy[:, 1] + pad], axis=1) / np.tile(scale, 2)
        return np.clip(out, 0, 1).astype(boxes.dtype)
    if boxes.ndim == 3 and boxes.shape[1:] == (4, 2):
        pts = boxes * scale
        prev_edges = pts - np.roll(pts, 1, axis=1)
        next_edges = pts - np.roll(pts, -1, axis=1)
        short = np.minimum(np.linalg.norm(prev_edges, axis=2), np.linalg.norm(next_edges, axis=2)).min(axis=1)

        def _unit(v: np.ndarray) -> np.ndarray:
            return v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6)

        # Each corner moves away from its two adjacent edges
        out = pts + margin * short[:, None, None] * (_unit(prev_edges) + _unit(next_edges))
        return np.clip(out / scale, 0, 1).astype(boxes.dtype)
    raise ValueError(f"invalid format for arg `boxes`: {boxes.shape}")


def extract_crops(img: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    """Created cropped images from list of bounding boxes

    Args:
        img: input image
        boxes: bounding boxes of shape (N, 4) where N is the number of boxes, and the relative
            coordinates (xmin, ymin, xmax, ymax)

    Returns:
        list of cropped images
    """
    if boxes.shape[0] == 0:
        return []
    if boxes.shape[1] != 4:
        raise AssertionError("boxes are expected to be relative and in order (xmin, ymin, xmax, ymax)")

    # Project relative coordinates
    _boxes = boxes.copy()
    h, w = img.shape[:2]
    if not np.issubdtype(_boxes.dtype, np.integer):
        _boxes[:, [0, 2]] *= w
        _boxes[:, [1, 3]] *= h
        _boxes = _boxes.round().astype(int)
        # Add last index
        _boxes[:, 2:] += 1
    # A box starting before the image would slice from its end: crop its visible part instead (empty if none)
    _boxes = np.maximum(_boxes, 0)

    return [np.ascontiguousarray(img[box[1] : box[3], box[0] : box[2]]) for box in _boxes]


def extract_rcrops(
    img: np.ndarray, polys: np.ndarray, dtype=np.float32, assume_horizontal: bool = False
) -> list[np.ndarray]:
    """Created cropped images from list of rotated bounding boxes

    Args:
        img: input image
        polys: bounding boxes of shape (N, 4, 2)
        dtype: target data type of bounding boxes
        assume_horizontal: whether the boxes are assumed to be only horizontally oriented

    Returns:
        list of cropped images
    """
    if polys.shape[0] == 0:
        return []
    if polys.shape[1:] != (4, 2):
        raise AssertionError("polys are expected to be quadrilateral, of shape (N, 4, 2)")

    # Project relative coordinates
    # A slanted edge can have a negative component even with unsigned absolute coordinates.
    _boxes = polys.astype(np.result_type(polys.dtype, np.float32))
    height, width = img.shape[:2]
    if not np.issubdtype(polys.dtype, np.integer):
        _boxes[:, :, 0] *= width
        _boxes[:, :, 1] *= height

    src_img = img

    # Handle only horizontal oriented boxes
    if assume_horizontal:
        crops = []

        for box in _boxes:
            # Calculate the centroid of the quadrilateral
            centroid = np.mean(box, axis=0)

            # Divide the points into left and right
            left_points = box[box[:, 0] < centroid[0]]
            right_points = box[box[:, 0] >= centroid[0]]
            if len(left_points) == 0 or len(right_points) == 0:
                crops.append(np.zeros((0, 0, *img.shape[2:]), dtype=img.dtype))
                continue

            # Sort the left points according to the y-axis
            left_points = left_points[np.argsort(left_points[:, 1])]
            top_left_pt = left_points[0]
            bottom_left_pt = left_points[-1]
            # Sort the right points according to the y-axis
            right_points = right_points[np.argsort(right_points[:, 1])]
            top_right_pt = right_points[0]
            bottom_right_pt = right_points[-1]
            box_points = np.array(
                [top_left_pt, bottom_left_pt, top_right_pt, bottom_right_pt],
                dtype=dtype,
            )

            # Get the width and height of the rectangle that will contain the warped quadrilateral
            width_upper = np.linalg.norm(top_right_pt - top_left_pt)
            width_lower = np.linalg.norm(bottom_right_pt - bottom_left_pt)
            height_left = np.linalg.norm(bottom_left_pt - top_left_pt)
            height_right = np.linalg.norm(bottom_right_pt - top_right_pt)

            # Get the maximum width and height
            rect_width = max(int(width_upper), int(width_lower))
            rect_height = max(int(height_left), int(height_right))
            if rect_width < 1 or rect_height < 1:
                crops.append(np.zeros((0, 0, *img.shape[2:]), dtype=img.dtype))
                continue

            dst_pts = np.array(
                [
                    [0, 0],  # top-left
                    # bottom-left
                    [0, rect_height - 1],
                    # top-right
                    [rect_width - 1, 0],
                    # bottom-right
                    [rect_width - 1, rect_height - 1],
                ],
                dtype=dtype,
            )

            # Get the perspective transform matrix using the box points
            affine_mat = cv2.getPerspectiveTransform(box_points, dst_pts)

            # Perform the perspective warp to get the rectified crop
            crop = cv2.warpPerspective(
                src_img,
                affine_mat,
                (rect_width, rect_height),
            )

            # Add the crop to the list of crops
            crops.append(crop)

    # Handle any oriented boxes
    else:
        src_pts = _boxes[:, :3].astype(np.float32)
        # Preserve size
        d1 = np.linalg.norm(src_pts[:, 0] - src_pts[:, 1], axis=-1)
        d2 = np.linalg.norm(src_pts[:, 1] - src_pts[:, 2], axis=-1)
        # (N, 3, 2)
        dst_pts = np.zeros((_boxes.shape[0], 3, 2), dtype=dtype)
        dst_pts[:, 1, 0] = dst_pts[:, 2, 0] = d1 - 1
        dst_pts[:, 2, 1] = d2 - 1
        # Use a warp transformation to extract the crop
        crops = [
            cv2.warpAffine(
                src_img,
                # Transformation matrix
                cv2.getAffineTransform(src_pts[idx], dst_pts[idx]),
                (int(d1[idx]), int(d2[idx])),
            )
            if int(d1[idx]) > 0 and int(d2[idx]) > 0
            else np.zeros((0, 0, *img.shape[2:]), dtype=img.dtype)
            for idx in range(_boxes.shape[0])
        ]
    return crops
