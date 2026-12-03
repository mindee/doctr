import numpy as np
import pytest
import torch
from PIL import Image

from doctr.io import decode_img_as_tensor, read_img_as_tensor, tensor_from_numpy, tensor_from_pil


def test_read_img_as_tensor(mock_image_path):
    img = read_img_as_tensor(mock_image_path)

    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape == (3, 900, 1200)

    img = read_img_as_tensor(mock_image_path, dtype=torch.float16)
    assert img.dtype == torch.float16
    img = read_img_as_tensor(mock_image_path, dtype=torch.uint8)
    assert img.dtype == torch.uint8

    with pytest.raises(ValueError):
        read_img_as_tensor(mock_image_path, dtype=torch.float64)


def test_decode_img_as_tensor(mock_image_stream):
    img = decode_img_as_tensor(mock_image_stream)

    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape == (3, 900, 1200)

    img = decode_img_as_tensor(mock_image_stream, dtype=torch.float16)
    assert img.dtype == torch.float16
    img = decode_img_as_tensor(mock_image_stream, dtype=torch.uint8)
    assert img.dtype == torch.uint8

    with pytest.raises(ValueError):
        decode_img_as_tensor(mock_image_stream, dtype=torch.float64)


def test_tensor_from_numpy(mock_image_stream):
    with pytest.raises(ValueError):
        tensor_from_numpy(np.zeros((256, 256, 3)), torch.int64)

    out = tensor_from_numpy(np.zeros((256, 256, 3), dtype=np.uint8))

    assert isinstance(out, torch.Tensor)
    assert out.dtype == torch.float32
    assert out.shape == (3, 256, 256)

    out = tensor_from_numpy(np.zeros((256, 256, 3), dtype=np.uint8), dtype=torch.float16)
    assert out.dtype == torch.float16
    out = tensor_from_numpy(np.zeros((256, 256, 3), dtype=np.uint8), dtype=torch.uint8)
    assert out.dtype == torch.uint8

    # A grayscale image gets a single channel, whatever the dtype
    gray = np.random.default_rng(0).integers(0, 256, (32, 64), dtype=np.uint8)
    expected = tensor_from_numpy(gray)
    assert expected.shape == (1, 32, 64)
    for dtype in (torch.float16, torch.uint8):
        out = tensor_from_numpy(gray, dtype=dtype)
        assert out.dtype == dtype
        assert out.shape == (1, 32, 64)
        assert torch.allclose(out.float() / (255 if dtype == torch.uint8 else 1), expected, atol=1e-3)
    assert torch.equal(tensor_from_pil(Image.fromarray(gray), dtype=torch.uint8)[0], torch.from_numpy(gray))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.uint8])
def test_tensor_from_numpy_views(dtype):
    # Flipped / rotated views have negative strides, which torch.from_numpy rejects, and read-only arrays warn
    img = np.random.default_rng(0).integers(0, 256, (16, 24, 3), dtype=np.uint8)
    read_only = img.copy()
    read_only.flags.writeable = False
    for view in (img[::-1], img[:, ::-1], np.rot90(img), np.rot90(img[:1], 3), read_only):
        assert torch.equal(tensor_from_numpy(view, dtype), tensor_from_numpy(view.copy(), dtype))


def test_read_img_as_tensor_exif_orientation(tmpdir_factory):
    folder = tmpdir_factory.mktemp("images")
    path = str(folder.join("exif_o6.jpg"))
    pil_img = Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8))
    exif = pil_img.getexif()
    exif[0x0112] = 6  # orientation tag
    pil_img.save(path, format="JPEG", exif=exif)

    img = read_img_as_tensor(path)
    assert img.shape == (3, 60, 40)

    with open(path, "rb") as f:
        img_stream = decode_img_as_tensor(f.read())
    assert img_stream.shape == (3, 60, 40)


def test_img_as_tensor_transparency(tmpdir_factory):
    # Opaque red square on a transparent black background, placed on white like `read_img_as_numpy` does
    rgba = np.zeros((40, 60, 4), dtype=np.uint8)
    rgba[10:30, 20:40] = (255, 0, 0, 255)
    path = str(tmpdir_factory.mktemp("images").join("transparent.png"))
    Image.fromarray(rgba, "RGBA").save(path, format="PNG")
    with open(path, "rb") as f:
        img_stream = f.read()

    for img in (read_img_as_tensor(path, dtype=torch.uint8), decode_img_as_tensor(img_stream, dtype=torch.uint8)):
        assert img.shape == (3, 40, 60)
        assert torch.all(img[:, 0, 0] == 255)
        assert img[:, 20, 30].tolist() == [255, 0, 0]
    assert torch.all(read_img_as_tensor(path)[:, 0, 0] == 1)
    assert torch.all(decode_img_as_tensor(img_stream)[:, 0, 0] == 1)


def test_img_as_tensor_16_bit(tmpdir_factory):
    # A 16-bit grayscale image is scaled to 8 bits like `read_img_as_numpy` does, instead of being clipped to white
    gray = np.tile(np.array([0, 9362, 50000, 65535], dtype=np.uint16), (4, 1))
    path = str(tmpdir_factory.mktemp("images").join("gray16.png"))
    Image.fromarray(gray).save(path, format="PNG")
    with open(path, "rb") as f:
        img_stream = f.read()

    for img in (read_img_as_tensor(path, dtype=torch.uint8), decode_img_as_tensor(img_stream, dtype=torch.uint8)):
        assert img.shape == (3, 4, 4)
        assert img[:, 0].tolist() == [[0, 36, 195, 255]] * 3


@pytest.mark.parametrize(
    "values, dtype, expected",
    [
        # 32-bit integers: up to 255 they are kept, then read as 16-bit, then scaled by the largest one
        ([0, 63, 127, 255], np.int32, [0, 63, 127, 255]),
        ([0, 16384, 32768, 65535], np.int32, [0, 64, 128, 255]),
        ([0, 250_000, 500_000, 1_000_000], np.int32, [0, 63, 127, 255]),
        ([-5, 0, 100, 200], np.int32, [0, 0, 100, 200]),
        # floats: up to 1 they are read as 0 to 1
        ([0.0, 0.25, 0.5, 1.0], np.float32, [0, 63, 127, 255]),
        ([0.0, 63.0, 127.0, 255.0], np.float32, [0, 63, 127, 255]),
        ([np.nan, np.inf, 0.5, 1.0], np.float32, [0, 0, 127, 255]),
    ],
)
def test_img_as_tensor_32_bit(tmpdir_factory, values, dtype, expected):
    path = str(tmpdir_factory.mktemp("images").join("img.tiff"))
    Image.fromarray(np.tile(np.array(values, dtype=dtype), (4, 1))).save(path, format="TIFF")
    with open(path, "rb") as f:
        content = f.read()

    for img in (read_img_as_tensor(path, dtype=torch.uint8), decode_img_as_tensor(content, dtype=torch.uint8)):
        assert img.shape == (3, 4, 4)
        assert img[:, 0].tolist() == [expected] * 3
