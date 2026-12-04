from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import requests
from PIL import Image, ImageFile

from doctr import io


def _check_doc_content(doc_tensors, num_pages):
    # 1 doc of 8 pages
    assert len(doc_tensors) == num_pages
    assert all(isinstance(page, np.ndarray) for page in doc_tensors)
    assert all(page.dtype == np.uint8 for page in doc_tensors)


def test_read_pdf(mock_pdf):
    doc = io.read_pdf(mock_pdf)
    _check_doc_content(doc, 2)

    # Test with Path
    doc = io.read_pdf(Path(mock_pdf))
    _check_doc_content(doc, 2)

    with open(mock_pdf, "rb") as f:
        doc = io.read_pdf(f.read())
    _check_doc_content(doc, 2)

    # Wrong input type
    with pytest.raises(TypeError):
        _ = io.read_pdf(123)

    # Wrong path
    with pytest.raises(FileNotFoundError):
        _ = io.read_pdf("my_imaginary_file.pdf")


def test_read_img_as_numpy(tmpdir_factory, mock_pdf):
    # Wrong input type
    with pytest.raises(TypeError):
        _ = io.read_img_as_numpy(123)

    # Non-existing file
    with pytest.raises(FileNotFoundError):
        io.read_img_as_numpy("my_imaginary_file.jpg")

    # Invalid image
    with pytest.raises(ValueError):
        io.read_img_as_numpy(str(mock_pdf))

    # From path
    url = "https://doctr-static.mindee.com/models?id=v0.2.1/Grace_Hopper.jpg&src=0"
    file = BytesIO(requests.get(url).content)
    tmp_path = str(tmpdir_factory.mktemp("data").join("mock_img_file.jpg"))
    with open(tmp_path, "wb") as f:
        f.write(file.getbuffer())

    # Path & stream
    with open(tmp_path, "rb") as f:
        page_stream = io.read_img_as_numpy(f.read())

    for page in (io.read_img_as_numpy(tmp_path), page_stream):
        # Data type
        assert isinstance(page, np.ndarray)
        assert page.dtype == np.uint8
        # Shape
        assert page.shape == (606, 517, 3)

    # RGB
    bgr_page = io.read_img_as_numpy(tmp_path, rgb_output=False)
    assert np.all(page == bgr_page[..., ::-1])

    # Resize
    target_size = (200, 150)
    resized_page = io.read_img_as_numpy(tmp_path, target_size)
    assert resized_page.shape[:2] == target_size

    # Transparency: placed on a white background, not on the color stored under the transparent pixels
    rgba = np.zeros((40, 60, 4), dtype=np.uint8)
    rgba[10:30, 20:40] = (255, 0, 0, 255)  # opaque red square on a transparent black background
    png_stream = BytesIO()
    Image.fromarray(rgba, "RGBA").save(png_stream, format="PNG")
    page = io.read_img_as_numpy(png_stream.getvalue())
    assert page.shape == (40, 60, 3)
    assert np.all(page[0, 0] == 255) and np.all(page[20, 30] == (255, 0, 0))
    assert np.all(io.read_img_as_numpy(png_stream.getvalue(), rgb_output=False)[20, 30] == (0, 0, 255))
    # Semi-transparent pixels are blended with white
    rgba[0, 0] = (0, 0, 0, 128)
    png_stream = BytesIO()
    Image.fromarray(rgba, "RGBA").save(png_stream, format="PNG")
    assert np.all(io.read_img_as_numpy(png_stream.getvalue())[0, 0] == 127)

    # Fully opaque RGBA images are kept as is
    rgba[..., 3] = 255
    png_stream = BytesIO()
    Image.fromarray(rgba, "RGBA").save(png_stream, format="PNG")
    page = io.read_img_as_numpy(png_stream.getvalue())
    assert page.shape == (40, 60, 3) and page.flags.c_contiguous
    assert np.all(page == rgba[..., :3])
    assert np.all(io.read_img_as_numpy(png_stream.getvalue(), rgb_output=False) == rgba[..., 2::-1])


def test_read_html():
    url = "https://www.google.com"
    pdf_stream = io.read_html(url)
    assert isinstance(pdf_stream, bytes)


def test_document_file(mock_pdf, mock_image_stream):
    pages = io.DocumentFile.from_images(mock_image_stream)
    _check_doc_content(pages, 1)

    assert isinstance(io.DocumentFile.from_pdf(mock_pdf), list)
    assert isinstance(io.DocumentFile.from_url("https://www.google.com"), list)


def test_pdf(mock_pdf):
    pages = io.DocumentFile.from_pdf(mock_pdf)

    # As images
    num_pages = 2
    _check_doc_content(pages, num_pages)


@pytest.mark.parametrize("fmt", ["TGA", "SGI", "PCX"])
def test_read_img_as_numpy_decoded_by_pillow(tmpdir_factory, monkeypatch, fmt):
    # OpenCV does not decode these formats: Pillow does
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    img = np.zeros((20, 30, 3), dtype=np.uint8)
    img[:10, :15] = (255, 0, 0)
    img[10:, 15:] = (0, 0, 255)
    path = str(tmpdir_factory.mktemp("images").join(f"img.{fmt.lower()}"))
    Image.fromarray(img).save(path, format=fmt)

    assert np.array_equal(io.read_img_as_numpy(path), img)
    assert np.array_equal(io.read_img_as_numpy(path, rgb_output=False), img[..., ::-1])
    with open(path, "rb") as f:
        content = f.read()
    assert np.array_equal(io.read_img_as_numpy(content), img)
    assert io.read_img_as_numpy(content, output_size=(10, 15)).shape == (10, 15, 3)
    # A truncated file is still not readable
    with pytest.raises(ValueError):
        io.read_img_as_numpy(content[: len(content) // 2])
    # Pillow's setting is followed: when it is set, the part that can be read is decoded
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    assert io.read_img_as_numpy(content[: len(content) // 2]).shape == (20, 30, 3)


def test_read_img_as_numpy_bytes_like(tmpdir_factory):
    path = str(tmpdir_factory.mktemp("images").join("img.png"))
    Image.fromarray(np.full((20, 30, 3), 100, dtype=np.uint8)).save(path)
    with open(path, "rb") as f:
        content = f.read()

    expected = io.read_img_as_numpy(content)
    assert expected.shape == (20, 30, 3)
    for bytes_like in (bytearray(content), memoryview(content)):
        assert np.array_equal(io.read_img_as_numpy(bytes_like), expected)


def test_read_img_as_numpy_exif_orientation(tmpdir_factory):
    # A JPEG with EXIF orientation 6 (90° clockwise display rotation)
    folder = tmpdir_factory.mktemp("images")
    path = str(folder.join("exif_o6.jpg"))
    pil_img = Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8))
    exif = pil_img.getexif()
    exif[0x0112] = 6  # orientation tag
    pil_img.save(path, format="JPEG", exif=exif)

    assert io.read_img_as_numpy(path).shape == (60, 40, 3)
    with open(path, "rb") as f:
        assert io.read_img_as_numpy(f.read()).shape == (60, 40, 3)

    # Same for an image with transparency
    path = str(folder.join("exif_o6.png"))
    Image.fromarray(np.zeros((40, 60, 4), dtype=np.uint8), "RGBA").save(path, format="PNG", exif=exif)
    page = io.read_img_as_numpy(path)
    assert page.shape == (60, 40, 3)
    assert np.all(page[0, 0] == 255)
