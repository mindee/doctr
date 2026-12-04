# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from doctr.utils.common_types import AbstractFile

__all__ = ["read_img_as_numpy"]


def _scale_to_uint8(img: np.ndarray) -> np.ndarray:
    """Scale a 32-bit integer or float image to 8 bits, from the range its largest value falls in

    Args:
        img: a 2D array of integers or floats

    Returns:
        the image in np.uint8: a float image up to 1 is read as 0 to 1, values up to 255 are kept,
        up to 65535 they are read as 16-bit ones, and above that the largest one becomes white
    """
    values: np.ndarray = np.nan_to_num(img.astype(np.float64), posinf=0, neginf=0)
    peak = values.max()
    if img.dtype.kind == "f" and peak <= 1:
        values *= 255
    elif peak > 65535:
        values *= 255 / peak
    elif peak > 255:
        values /= 256
    return np.clip(values, 0, 255).astype(np.uint8)


def _pil_to_rgb_array(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL image to an RGB array, with its EXIF orientation applied (like `cv2.imdecode` does)
    and transparent pixels placed on a white background

    Args:
        pil_img: a PIL image

    Returns:
        the image as a writable numpy array of shape H x W x 3 in np.uint8
    """
    has_transparency = pil_img.has_transparency_data
    ImageOps.exif_transpose(pil_img, in_place=True)
    if pil_img.mode.startswith("I;16"):
        # Converting a 16-bit image to RGB clips its values to 255: scale them to 8 bits like `cv2.imdecode` does
        pil_img = Image.fromarray((np.asarray(pil_img) >> 8).astype(np.uint8))
    elif pil_img.mode in ("I", "F"):
        pil_img = Image.fromarray(_scale_to_uint8(np.asarray(pil_img)))
    if not has_transparency:
        return np.array(pil_img.convert("RGB"))
    rgba = np.asarray(pil_img if pil_img.mode == "RGBA" else pil_img.convert("RGBA"))
    rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
    alpha = rgba[..., 3]
    # Fully opaque images (e.g. screenshots) need no compositing
    if alpha.min() == 255:
        return rgb
    # Dropping the alpha channel would reveal the color stored under the transparent pixels (often black),
    # so blend with white in place: 255 - (255 - rgb) * alpha / 255
    cv2.bitwise_not(rgb, dst=rgb)
    cv2.multiply(rgb, cv2.cvtColor(np.ascontiguousarray(alpha), cv2.COLOR_GRAY2RGB), dst=rgb, scale=1 / 255)
    return cv2.bitwise_not(rgb, dst=rgb)


def _decode_with_pillow(content: bytes, only_transparent: bool = False) -> np.ndarray | None:
    """Decode an image with Pillow in RGB order, with transparency over a white background

    Args:
        content: the bytes of the image file
        only_transparent: whether to leave an image without transparency (None) to OpenCV

    Returns:
        the image as a numpy array of shape H x W x 3, or None if it is not decoded
    """
    try:
        with Image.open(BytesIO(content)) as pil_img:
            if only_transparent and not pil_img.has_transparency_data:
                return None
            return _pil_to_rgb_array(pil_img)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def read_img_as_numpy(
    file: AbstractFile,
    output_size: tuple[int, int] | None = None,
    rgb_output: bool = True,
) -> np.ndarray:
    """Read an image file into numpy format

    >>> from doctr.io import read_img_as_numpy
    >>> page = read_img_as_numpy("path/to/your/doc.jpg")

    Args:
        file: the path to the image file
        output_size: the expected output size of each page in format H x W
        rgb_output: whether the output ndarray channel order should be RGB instead of BGR.

    Returns:
        the page decoded as numpy ndarray of shape H x W x 3, transparent images are placed on a white background
    """
    if isinstance(file, (str, Path)):
        if not Path(file).is_file():
            raise FileNotFoundError(f"unable to access {file}")
        content = Path(file).read_bytes()
    elif isinstance(file, (bytes, bytearray, memoryview)):
        content = bytes(file)
    else:
        raise TypeError("unsupported object type for argument 'file'")

    img = _decode_with_pillow(content, only_transparent=True)
    is_rgb = img is not None
    if img is None:
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        # A format OpenCV does not decode (TGA, PCX, SGI, PSD, ...) or only in some builds (JPEG 2000)
        img = _decode_with_pillow(content)
        is_rgb = img is not None

    # Validity check
    if img is None:
        raise ValueError("unable to read file.")
    # Resizing
    if isinstance(output_size, tuple):
        img = cv2.resize(img, output_size[::-1], interpolation=cv2.INTER_LINEAR)
    # Switch the channel order (OpenCV decodes as BGR, Pillow as RGB)
    if rgb_output != is_rgb:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB if rgb_output else cv2.COLOR_RGB2BGR)
    return img
