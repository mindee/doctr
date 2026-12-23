import logging
import pickle
import re
import threading
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageFile

from doctr import io
from doctr.io import sources
from doctr.io.elements import Page
from doctr.utils.multithreading import chunked, prefetch, prefetch_chunks


@pytest.fixture(scope="module")
def image_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scans")
    # Written in a non-sorted order, with a non-image file that must be ignored
    for name, value in [("page_2.png", 2), ("page_0.png", 0), ("page_1.jpg", 1)]:
        cv2.imwrite(str(folder / name), np.full((20 + value, 30, 3), 40 * value, dtype=np.uint8))
    (folder / "notes.txt").write_text("not an image")
    return folder


# Lazy sources


def test_pdf_source(mock_pdf):
    eager = io.read_pdf(mock_pdf)
    source = io.PDFSource(mock_pdf)

    assert isinstance(source, io.PageSource)
    assert len(source) == 2
    assert repr(source).startswith("PDFSource(")
    # pages are rendered on access, and identical to the eager reader
    assert all(np.array_equal(page, ref) for page, ref in zip(source, eager))
    assert np.array_equal(source[-1], eager[-1])
    assert source[0].dtype == np.uint8 and source[0].ndim == 3
    # Path & bytes inputs
    assert len(io.PDFSource(Path(mock_pdf))) == 2
    with open(mock_pdf, "rb") as f:
        assert np.array_equal(io.PDFSource(f.read())[1], eager[1])
    # Rendering options
    assert io.PDFSource(mock_pdf, scale=1)[0].shape[0] < eager[0].shape[0]
    # a bitmap with a pdfium-owned buffer, freed with the bitmap: the pages outlive it
    foreign = io.DocumentFile.from_pdf(mock_pdf, bitmap_maker=pdfium.PdfBitmap.new_foreign)
    _ = io.DocumentFile.from_pdf(mock_pdf)  # reuses the memory freed in the meantime
    assert all(np.array_equal(page, ref) for page, ref in zip(foreign, eager))

    with pytest.raises(IndexError):
        source[2]
    with pytest.raises(IndexError):
        source[-3]
    with pytest.raises(TypeError):
        source["0"]


@pytest.mark.parametrize("buffer_type", [bytearray, memoryview])
def test_pdf_source_bytes_like(mock_pdf, buffer_type):
    with open(mock_pdf, "rb") as f:
        content = f.read()

    expected = io.read_pdf(content)
    for pages in (io.read_pdf(buffer_type(content)), io.DocumentFile.from_pdf(buffer_type(content))):
        assert len(pages) == len(expected)
        assert all(np.array_equal(page, other) for page, other in zip(pages, expected))


def _form_pdf(value: str) -> bytes:
    """A one-page PDF holding nothing but a text field, filled with a value"""
    return f"""%PDF-1.7
1 0 obj <</Type /Catalog /Pages 2 0 R /AcroForm <</Fields [4 0 R] /DR <</Font <</Helv 5 0 R>>>>>>>> endobj
2 0 obj <</Type /Pages /Kids [3 0 R] /Count 1>> endobj
3 0 obj <</Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Annots [4 0 R]>> endobj
4 0 obj <</Type /Annot /Subtype /Widget /FT /Tx /T (name) /V ({value}) /DA (/Helv 18 Tf 0 g) /F 4
/Rect [20 40 280 70] /P 3 0 R>> endobj
5 0 obj <</Type /Font /Subtype /Type1 /BaseFont /Helvetica>> endobj
trailer <</Size 6 /Root 1 0 R>>
%%EOF""".encode()


def test_pdf_source_form_fields(tmp_path):
    path = tmp_path / "form.pdf"
    path.write_bytes(_form_pdf("Jane Doe"))
    source = io.PDFSource(path)

    # the value typed in the field is part of the page, for every way to read it
    page = source[0]
    assert page.min() < 100
    for pages in (list(source), io.read_pdf(path), io.DocumentFile.from_files([path])):
        assert len(pages) == 1 and np.array_equal(pages[0], page)
    # the document is released, as one without a form
    assert source._pdf is None
    assert not sources._OPEN_PDF_SOURCES
    # an empty field leaves the page blank, and the fields can be left out
    assert io.PDFSource(_form_pdf(""))[0].min() == 255
    assert io.PDFSource(path, may_draw_forms=False)[0].min() == 255


def test_pdf_source_form_init_failure(monkeypatch):
    opened = []

    def failing_init_forms(pdf):
        opened.append(pdf)
        raise pdfium.PdfiumError("no form environment")

    monkeypatch.setattr(pdfium.PdfDocument, "init_forms", failing_init_forms)
    with pytest.raises(pdfium.PdfiumError, match="no form environment"):
        io.PDFSource(_form_pdf("Jane Doe"))
    # the document is not left open
    assert len(opened) == 1 and opened[0].raw is None
    assert not sources._OPEN_PDF_SOURCES


def test_pdf_source_fails_eagerly(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.PDFSource("my_imaginary_file.pdf")
    with pytest.raises(TypeError):
        io.PDFSource(123)
    corrupted = tmp_path / "corrupted.pdf"
    corrupted.write_text("not a real pdf")
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    # the error names the faulty file, e.g. among the files of a folder
    for invalid in (corrupted, str(empty)):
        with pytest.raises(io.PageDecodeError, match=Path(invalid).name) as exc_info:
            io.PDFSource(invalid)
        # a `ValueError` like the errors of the images, and still the `PdfiumError` raised by the eager readers
        assert isinstance(exc_info.value, ValueError) and isinstance(exc_info.value, pdfium.PdfiumError)
        # with the pdfium error code, when pypdfium2 provides one (as of version 5)
        assert exc_info.value.err_code == getattr(exc_info.value.__cause__, "err_code", None)
    with pytest.raises(io.PageDecodeError, match="<bytes>"):
        io.PDFSource(b"not a real pdf")
    with pytest.raises(pdfium.PdfiumError, match="corrupted.pdf"):
        io.DocumentFile.from_pdf(corrupted)


def test_pdf_source_handles(mock_pdf, monkeypatch):
    opened = []
    _open = io.PDFSource._open

    def _counting_open(self):
        if self._pdf is None:
            opened.append(self)
        return _open(self)

    monkeypatch.setattr(io.PDFSource, "_open", _counting_open)
    source = io.PDFSource(mock_pdf)
    opened.clear()

    # no file handle is held outside of an iteration or a `with` block: random access opens the document for the
    # page only
    assert source._pdf is None
    assert source[0].ndim == 3 and source[1].ndim == 3
    assert source._pdf is None
    assert len(opened) == 2
    assert not sources._OPEN_PDF_SOURCES

    # a `with` block keeps it open for all the accesses of the block
    opened.clear()
    with source as doc:
        assert doc[0].ndim == 3 and doc[1].ndim == 3
        assert source._pdf is not None
        # nested blocks
        with source:
            assert doc[1].ndim == 3
        assert source._pdf is not None
    assert source._pdf is None
    assert len(opened) == 1

    # an iteration opens it once, and releases it at the end
    opened.clear()
    iterator = iter(source)
    next(iterator)
    assert source._pdf is not None
    assert len(list(iterator)) == 1
    assert source._pdf is None
    assert len(opened) == 1
    # also when stopped early
    iterator = iter(source)
    next(iterator)
    iterator.close()
    assert source._pdf is None
    # same for `reversed` and the lookups of a page (`in`, `index`, `count`), also when a match ends them early
    first = source[0]
    opened.clear()
    assert [page.shape for page in reversed(source)] == [page.shape for page in list(source)[::-1]]
    assert first in source and source.index(first) == 0 and source.count(first) == 1
    assert len(opened) == 5
    assert source._pdf is None
    # anything but an array is not a page: found nowhere, without decoding any page
    opened.clear()
    assert "page" not in source and None not in source and source.count("page") == 0
    with pytest.raises(ValueError):
        source.index("page")
    assert not opened

    # closing it within a `with` block or an iteration is not an issue: it is opened again on demand
    with source:
        source.close()
        assert source[0].ndim == 3
        assert source._pdf is not None
    assert source._pdf is None


def test_pdf_source_handle_released_on_errors(mock_pdf, monkeypatch):
    source = io.PDFSource(mock_pdf)

    def _failing_render(*args, **kwargs):
        raise RuntimeError("render failure")

    # a page that cannot be loaded
    with pytest.raises(Exception):
        source._load(5)
    assert source._pdf is None
    # a page that cannot be rendered
    monkeypatch.setattr(pdfium.PdfPage, "render", _failing_render)
    with pytest.raises(RuntimeError, match="render failure"):
        source[0]
    assert source._pdf is None
    with pytest.raises(RuntimeError, match="render failure"):
        list(source)
    assert source._pdf is None
    assert not sources._OPEN_PDF_SOURCES

    # pdfium errors name the page and the file
    def _pdfium_failure(*args, **kwargs):
        raise pdfium.PdfiumError("Failed to render")

    monkeypatch.setattr(pdfium.PdfPage, "render", _pdfium_failure)
    with pytest.raises(io.PageDecodeError, match=rf"page 2 of the PDF .*{re.escape(Path(mock_pdf).name)}"):
        source[1]
    # they can be skipped while iterating, the document being released at the end
    pages = list(source._iter_indices(range(len(source)), skip_errors=True))
    assert all(isinstance(page, sources._UnreadablePage) for page in pages)
    assert isinstance(pages[0].error, io.PageDecodeError)
    assert source._pdf is None
    assert not sources._OPEN_PDF_SOURCES


def test_pdf_source_pickle(mock_pdf):
    source = io.PDFSource(mock_pdf)
    _ = source[0]
    restored = pickle.loads(pickle.dumps(source))
    assert restored._pdf is None
    assert np.array_equal(restored[0], source[0])


def test_pdf_source_thread_safety(mock_pdf, monkeypatch):
    # pdfium calls must never overlap, not even the destruction of a bitmap: record whether the lock is held
    unlocked_destroys = []
    _destroy = pdfium.raw.FPDFBitmap_Destroy

    def _recording_destroy(bitmap):
        if not sources._PDFIUM_LOCK._is_owned():
            unlocked_destroys.append(threading.current_thread().name)
        return _destroy(bitmap)

    # captured by the bitmaps created from now on
    monkeypatch.setattr(pdfium.raw, "FPDFBitmap_Destroy", _recording_destroy)

    source = io.PDFSource(mock_pdf, scale=1)
    expected = [page.copy() for page in source]
    errors = []

    def _render():
        try:
            for idx in range(20):
                assert np.array_equal(source[idx % 2], expected[idx % 2])
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=_render) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    # also when rendering in the background, as `OCRPredictor.stream` does, and for every kind of bitmap
    assert [len(chunk) for chunk in prefetch_chunks(source._iter_indices(range(2)), 1)] == [1, 1]
    foreign = io.PDFSource(mock_pdf, scale=1, bitmap_maker=pdfium.PdfBitmap.new_foreign)
    assert all(np.array_equal(page, ref) for page, ref in zip(foreign, expected))
    assert not unlocked_destroys
    # the rendered pages outlive their pdfium bitmap
    assert all(np.array_equal(page, ref) for page, ref in zip(source, expected))


@pytest.mark.parametrize("buffer_type", [bytearray, memoryview])
def test_image_source_bytes_like(tmp_path, buffer_type):
    path = tmp_path / "img.png"
    Image.fromarray(np.full((20, 30, 3), 100, dtype=np.uint8)).save(path)
    content = path.read_bytes()

    for files in (buffer_type(content), [buffer_type(content)]):
        pages = io.DocumentFile.from_images(files)
        assert len(pages) == 1 and pages[0].shape == (20, 30, 3)


def test_image_source(image_folder):
    files = sorted(str(path) for path in image_folder.glob("page_*"))
    source = io.ImageSource(files)
    assert len(source) == 3
    assert [page.shape[0] for page in source] == [20, 21, 22]

    # a directory expands to its images, sorted by name
    folder_source = io.ImageSource(image_folder)
    assert [Path(file).name for file in folder_source.files] == ["page_0.png", "page_1.jpg", "page_2.png"]
    assert [page.shape[0] for page in folder_source] == [20, 21, 22]

    # pages are compared by value, not with `==` (ambiguous for arrays), and `reversed` iterates backwards
    page_1 = folder_source[1]
    assert page_1 in folder_source and page_1.copy() in folder_source
    assert np.zeros((5, 5, 3), dtype=np.uint8) not in folder_source and "page_1.jpg" not in folder_source
    assert folder_source.index(page_1) == 1 and folder_source.count(page_1) == 1
    assert folder_source.index(page_1, 1, 2) == 1
    with pytest.raises(ValueError):
        folder_source.index(page_1, start=2)
    assert [page.shape[0] for page in reversed(folder_source)] == [22, 21, 20]

    # single file, bytes & reader options
    assert len(io.ImageSource(files[0])) == 1
    raw = (image_folder / "page_0.png").read_bytes()
    assert io.ImageSource([raw, raw])[1].shape == (20, 30, 3)
    assert io.ImageSource(files, output_size=(8, 8))[2].shape == (8, 8, 3)

    # missing files and unsupported types fail when the source is built, not when the page is processed
    with pytest.raises(FileNotFoundError):
        io.ImageSource([files[0], "my_imaginary_file.png"])
    with pytest.raises(TypeError):
        io.ImageSource([123])


def test_image_source_invalid_image_names_the_file(image_folder, tmp_path, monkeypatch):
    # WeasyPrint sets Pillow's `LOAD_TRUNCATED_IMAGES` when it is imported
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    # files that are not images fail when the source is built, from their header only
    with pytest.raises(io.PageDecodeError, match="notes.txt"):
        io.ImageSource([image_folder / "page_0.png", image_folder / "notes.txt"])
    # including the files found in a directory
    (tmp_path / "page_0.png").write_bytes((image_folder / "page_0.png").read_bytes())
    (tmp_path / "page_1.png").write_text("not an image")
    with pytest.raises(io.PageDecodeError, match="page_1.png"):
        io.ImageSource(tmp_path)
    # still a `ValueError`, as raised by the eager readers
    with pytest.raises(ValueError):
        io.DocumentFile.from_images([image_folder / "notes.txt"])

    # a valid header with corrupted content is only detected when the image is decoded
    truncated = tmp_path / "page_1.png"
    truncated.write_bytes((image_folder / "page_0.png").read_bytes()[:60])
    source = io.ImageSource([image_folder / "page_0.png", truncated])
    assert source[0].ndim == 3
    with pytest.raises(io.PageDecodeError, match="page_1.png"):
        source[1]
    # bytes are not checked upfront
    with pytest.raises(io.PageDecodeError, match="<bytes #0>"):
        io.ImageSource([b"not an image"])[0]


def test_image_source_transparent_images(tmp_path):
    """Lazy sources decode with `read_img_as_numpy`: transparent pixels land on white, exactly as when eager"""
    rgba = np.zeros((20, 30, 4), dtype=np.uint8)  # fully transparent black background
    rgba[5:15, 5:25] = (200, 10, 10, 255)  # opaque red box
    Image.fromarray(rgba, "RGBA").save(tmp_path / "a_rgba.png")
    Image.fromarray(rgba, "RGBA").save(tmp_path / "b_rgba.webp", lossless=True)
    Image.fromarray(rgba, "RGBA").convert("P").save(tmp_path / "c_palette.png", transparency=0)

    lazy = io.DocumentFile.from_images(tmp_path, lazy=True)
    eager = io.DocumentFile.from_images(sorted(tmp_path.iterdir()))
    assert len(lazy) == 3
    for page, ref in zip(lazy, eager):
        assert np.array_equal(page, ref)
        assert page[0, 0].tolist() == [255, 255, 255]
        assert page[10, 10].tolist() == [200, 10, 10]

    # bytes inputs, mixed documents and decoding options go through the same path
    content = (tmp_path / "a_rgba.png").read_bytes()
    assert io.DocumentFile.from_files([content], lazy=True)[0][0, 0].tolist() == [255, 255, 255]
    assert io.ImageSource([content], rgb_output=False)[0][10, 10].tolist() == [10, 10, 200]


def test_slicing(mock_pdf):
    source = io.PDFSource(mock_pdf)
    view = source[1:]
    assert isinstance(view, io.PageSource)
    assert len(view) == 1
    assert np.array_equal(view[0], source[1])
    assert len(source[::-1]) == 2
    assert np.array_equal(source[::-1][0], source[1])
    assert len(source[5:]) == 0

    # a view holds nothing of its own: closing it leaves its source and the other views untouched
    with source:
        _ = source[0]
        view.close()
        assert source._pdf is not None
        assert np.array_equal(source[:1][0], source[0])
    assert source._pdf is None
    # iterating over a view opens its source for the pass only, `with view:` for the block
    assert len(list(source[::-1])) == 2
    assert source._pdf is None
    with view:
        _ = view[0]
        assert source._pdf is not None
    assert source._pdf is None
    # views of views
    assert np.array_equal(source[::-1][1:][0], source[0])
    # a source used in a `with` block can still be pickled
    with source:
        assert pickle.loads(pickle.dumps(source))._pdf is None
        assert len(pickle.loads(pickle.dumps(view))) == 1


def test_iter_batches(image_folder):
    source = io.ImageSource(image_folder)
    assert [len(batch) for batch in source.iter_batches(2)] == [2, 1]
    assert [len(batch) for batch in source.iter_batches(10)] == [3]
    with pytest.raises(ValueError):
        next(source.iter_batches(0))


def test_concat_source(mock_pdf, image_folder):
    pdf, images = io.PDFSource(mock_pdf), io.ImageSource(image_folder)
    in_memory = [np.zeros((5, 5, 3), dtype=np.uint8)]
    source = io.ConcatSource([pdf, images, in_memory])

    assert len(source) == 6
    assert repr(source) == "ConcatSource(num_sources=3, num_pages=6)"
    assert [page.shape for page in source][-1] == (5, 5, 3)
    assert source.locate(0) == (0, 0)
    assert source.locate(2) == (1, 0)
    assert source.locate(-1) == (2, 0)
    assert np.array_equal(source[3], images[1])
    with pytest.raises(IndexError):
        source.locate(6)

    # nested concatenations are flattened, `+` concatenates
    assert len(io.ConcatSource([source, pdf]).sources) == 4
    assert len(pdf + images) == 5
    assert len(in_memory + pdf) == 3
    assert isinstance(pdf + images, io.ConcatSource)
    # strings and bytes are sequences, but not of pages
    for invalid in ("ab", b"ab"):
        with pytest.raises(TypeError):
            pdf + invalid
        with pytest.raises(TypeError):
            invalid + pdf
    assert len(io.ConcatSource([])) == 0
    assert list(io.ConcatSource([])) == []


def test_concat_source_keeps_one_pdf_open(mock_pdf):
    pdfs = [io.PDFSource(mock_pdf) for _ in range(3)]
    source = io.ConcatSource([pdfs[0], [np.zeros((4, 4, 3), dtype=np.uint8)], pdfs[1], pdfs[2]])
    # random access holds no handle
    for idx in range(len(source)):
        assert source[idx].ndim == 3
        assert all(pdf._pdf is None for pdf in pdfs)
    # an iteration holds at most one, and none once it is over
    for _ in source:
        assert sum(pdf._pdf is not None for pdf in pdfs) <= 1
    assert all(pdf._pdf is None for pdf in pdfs)
    # same for the views on a concatenation, in any order
    pages = list(source)
    view = source[::-1]
    for page, ref in zip(view, pages[::-1]):
        assert np.array_equal(page, ref)
        assert sum(pdf._pdf is not None for pdf in pdfs) <= 1
    assert all(pdf._pdf is None for pdf in pdfs)


def test_concat_source_concurrent_access(mock_pdf, monkeypatch):
    """Pages can be read (e.g. through the page images of predictions) while another thread iterates over the
    concatenation: no state is shared, and the document being iterated is not closed under the iteration"""
    pdfs = [io.PDFSource(mock_pdf) for _ in range(4)]
    source = io.ConcatSource(pdfs)
    expected = list(source)
    # documents closed while an iteration was still reading them
    closed_under_iteration = []
    _close = io.PDFSource.close

    def _recording_close(self):
        if self._holders > 0 and self._pdf is not None:
            closed_under_iteration.append(self)
        return _close(self)

    monkeypatch.setattr(io.PDFSource, "close", _recording_close)

    errors = []

    def _read_randomly():
        try:
            for _ in range(5):
                for idx in range(len(source)):
                    assert np.array_equal(source[idx], expected[idx])
        except Exception as e:  # pragma: no cover
            errors.append(e)

    reader = threading.Thread(target=_read_randomly)
    reader.start()
    iterated = list(source)
    reader.join()
    assert not errors
    assert all(np.array_equal(page, ref) for page, ref in zip(iterated, expected))
    assert not closed_under_iteration
    assert all(pdf._pdf is None for pdf in pdfs)
    assert not sources._OPEN_PDF_SOURCES


# DocumentFile


def test_document_file_lazy(mock_pdf, image_folder):
    assert isinstance(io.DocumentFile.from_pdf(mock_pdf), list)
    assert isinstance(io.DocumentFile.from_pdf(mock_pdf, lazy=True), io.PDFSource)
    assert isinstance(io.DocumentFile.from_images(image_folder), list)
    lazy_images = io.DocumentFile.from_images(image_folder, lazy=True)
    assert isinstance(lazy_images, io.ImageSource)
    assert len(lazy_images) == 3
    # options are forwarded to the lazy source
    assert io.DocumentFile.from_pdf(mock_pdf, lazy=True, scale=1).scale == 1


def test_document_file_from_files(mock_pdf, image_folder, tmp_path, caplog, monkeypatch):
    # WeasyPrint sets Pillow's `LOAD_TRUNCATED_IMAGES` when it is imported
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    pdf_bytes = Path(mock_pdf).read_bytes()
    image = str(image_folder / "page_0.png")

    doc = io.DocumentFile.from_files([image, mock_pdf, pdf_bytes, image, image], lazy=True)
    assert isinstance(doc, io.ConcatSource)
    assert len(doc) == 7
    # consecutive images are grouped into a single source
    assert [type(source).__name__ for source in doc.sources] == ["ImageSource", "PDFSource", "PDFSource", "ImageSource"]
    assert doc.locate(6) == (3, 1)

    eager = io.DocumentFile.from_files([image, mock_pdf])
    assert isinstance(eager, list) and len(eager) == 3

    # directories expand to their PDFs and images, sorted by name
    folder = tmp_path / "mixed"
    folder.mkdir()
    (folder / "b.pdf").write_bytes(pdf_bytes)
    (folder / "a.png").write_bytes((image_folder / "page_0.png").read_bytes())
    (folder / "c.txt").write_text("ignored")
    doc = io.DocumentFile.from_files(folder, lazy=True, pdf_kwargs={"scale": 1}, image_kwargs={"output_size": (8, 8)})
    assert len(doc) == 3
    assert doc[0].shape == (8, 8, 3)
    assert doc.sources[1].scale == 1

    # files that cannot be read: a truncated PDF, a file that is not an image, a missing file
    (folder / "c_truncated.pdf").write_bytes(pdf_bytes[:100])
    (folder / "d_scan.png").write_text("not an image")
    (folder / "e.png").write_bytes((image_folder / "page_1.jpg").read_bytes())
    missing = str(folder / "missing.png")
    with pytest.raises(io.PageDecodeError, match="c_truncated.pdf"):
        io.DocumentFile.from_files(folder, lazy=True)
    with pytest.raises(FileNotFoundError):
        io.DocumentFile.from_files([image, missing], lazy=True)
    with pytest.raises(ValueError, match="on_error"):
        io.DocumentFile.from_files(folder, on_error="ignore")
    # they are skipped (one by one: the other images of the folder are kept), and reported to a callable
    skipped = []
    doc = io.DocumentFile.from_files(
        [folder, missing], lazy=True, on_error=lambda file, error: skipped.append((Path(file).name, type(error)))
    )
    assert skipped == [
        ("c_truncated.pdf", sources._PDFError),
        ("d_scan.png", io.PageDecodeError),
        ("missing.png", FileNotFoundError),
    ]
    assert len(doc) == 4
    assert [type(source).__name__ for source in doc.sources] == ["ImageSource", "PDFSource", "ImageSource"]
    # or with a warning
    with caplog.at_level(logging.WARNING, logger="doctr"):
        assert len(io.DocumentFile.from_files(folder, lazy=True, on_error="skip")) == 4
    assert "d_scan.png" in caplog.text

    # images with a valid header but a corrupted content are only detected when decoded: when reading eagerly,
    # they are skipped as well
    (folder / "f_truncated.png").write_bytes((image_folder / "page_0.png").read_bytes()[:60])
    assert len(io.DocumentFile.from_files(folder, lazy=True, on_error="skip")) == 5
    skipped.clear()
    pages = io.DocumentFile.from_files(folder, on_error=lambda file, error: skipped.append(Path(file).name))
    assert len(pages) == 4
    assert skipped == ["c_truncated.pdf", "d_scan.png", "f_truncated.png"]

    # web pages: an unreachable one fails or is skipped like any other input, named by its URL
    def _from_url(cls, url, lazy=False, **kwargs):
        if url != "https://up.com":
            raise OSError("unreachable")  # e.g. `weasyprint.urls.URLFetchingError`
        return io.PDFSource(pdf_bytes, **kwargs)

    monkeypatch.setattr(io.DocumentFile, "from_url", classmethod(_from_url))
    with pytest.raises(io.PageDecodeError, match="https://down.com"):
        io.DocumentFile.from_files(["https://down.com"], lazy=True)
    skipped.clear()
    doc = io.DocumentFile.from_files(
        ["https://down.com", "https://up.com"], lazy=True, on_error=lambda file, error: skipped.append(file)
    )
    assert len(doc) == 2
    assert skipped == ["https://down.com"]

    # the pages of a web page that cannot be rendered are reported with its URL, not with its PDF content
    def _pdfium_failure(*args, **kwargs):
        raise pdfium.PdfiumError("Failed to render")

    monkeypatch.setattr(pdfium.PdfPage, "render", _pdfium_failure)
    skipped.clear()
    assert io.DocumentFile.from_files(["https://up.com"], on_error=lambda file, error: skipped.append(file)) == []
    assert skipped == ["https://up.com", "https://up.com"]


@pytest.mark.parametrize("buffer_type", [bytearray, memoryview])
def test_from_files_bytes_like(mock_pdf, buffer_type):
    data = buffer_type(Path(mock_pdf).read_bytes())
    assert len(io.DocumentFile.from_files(data)) == 2
    assert len(io.DocumentFile.from_files([data, data])) == 4


def test_is_pdf(mock_pdf, tmp_path):
    pdf_bytes = Path(mock_pdf).read_bytes()
    assert sources._is_pdf(pdf_bytes)
    assert sources._is_pdf(b"\n \r\n" + pdf_bytes)
    assert sources._is_pdf(b"\xef\xbb\xbf" + pdf_bytes)
    assert len(io.DocumentFile.from_files(b"\xef\xbb\xbf" + pdf_bytes)) == 2
    assert not sources._is_pdf(b"\x89PNG\r\n")
    assert not sources._is_pdf(b"")
    # only the beginning of the content is looked at
    assert not sources._is_pdf(b" " * 2048 + pdf_bytes)
    assert sources._is_pdf(Path("doc.PDF")) and sources._is_pdf("doc.pdf")
    assert not sources._is_pdf("doc.png")
    # without a PDF or an image extension, a file is recognized from its header
    no_extension = tmp_path / "scan"
    no_extension.write_bytes(pdf_bytes)
    assert sources._is_pdf(no_extension) and sources._is_pdf(str(no_extension))
    assert len(io.DocumentFile.from_files([no_extension], lazy=True)) == 2
    (tmp_path / "scan.bin").write_bytes(b"\x89PNG\r\n")
    assert not sources._is_pdf(tmp_path / "scan.bin")
    # missing files and directories are not PDFs
    assert not sources._is_pdf(tmp_path / "missing") and not sources._is_pdf(tmp_path)


# Lazy page images


def test_page_image_on_demand(mock_pdf, image_folder):
    source = io.PDFSource(mock_pdf)
    page = Page(sources._SourcePage(source, 1), [], 1, source[1].shape[:2])
    assert np.array_equal(page.page, source[1])
    # accessing the image of a prediction leaves no file handle behind
    assert source._pdf is None
    assert not sources._OPEN_PDF_SOURCES
    # assigning an array still works
    page.page = np.zeros((2, 2, 3), dtype=np.uint8)
    assert page.page.shape == (2, 2, 3)
    # picklable, so that results can be sent across processes
    restored = pickle.loads(pickle.dumps(sources._SourcePage(source, 0)))
    assert np.array_equal(restored(), source[0])

    # the reference kept by a prediction points to the input of its page only, so that pickling or copying a
    # prediction does not carry the whole document along
    images = io.ImageSource(image_folder)
    in_memory = [np.zeros((4, 4, 3), dtype=np.uint8)]
    doc = io.ConcatSource([in_memory, source, images])
    # the pages of an in-memory list are kept as is
    assert doc._page_ref(0) is None
    # the page of a PDF: the PDF only
    ref = doc._page_ref(2)
    assert ref.source is source and ref.idx == 1
    # an image: a source of that image only
    ref = doc._page_ref(4)
    assert ref.source.files == [images.files[1]] and ref.idx == 0
    assert np.array_equal(pickle.loads(pickle.dumps(ref))(), images[1])
    assert len(pickle.dumps(ref)) < len(pickle.dumps(images))
    # through views as well
    assert doc[::-1]._page_ref(0).source.files == [images.files[2]]
    assert doc[:1]._page_ref(0) is None


# Iteration helpers


def test_chunked():
    assert list(chunked(range(5), 2)) == [[0, 1], [2, 3], [4]]
    assert list(chunked([], 2)) == []
    # lazily consumed
    assert next(chunked(iter(range(10**9)), 3)) == [0, 1, 2]
    with pytest.raises(ValueError):
        next(chunked(range(3), 0))


@pytest.mark.parametrize("enabled", [True, False])
def test_prefetch(enabled):
    assert list(prefetch(range(5), enabled=enabled)) == list(range(5))
    assert list(prefetch([], enabled=enabled)) == []


def test_prefetch_runs_ahead_in_background():
    main_thread = threading.get_ident()
    produced = []

    def _gen():
        for idx in range(3):
            produced.append((idx, threading.get_ident() != main_thread))
            yield idx

    iterator = prefetch(_gen())
    assert next(iterator) == 0
    # the next element is already being produced in another thread
    assert next(iterator) == 1
    assert all(in_background for _, in_background in produced)
    assert list(iterator) == [2]


def test_prefetch_disabled_by_env(monkeypatch):
    monkeypatch.setenv("DOCTR_MULTIPROCESSING_DISABLE", "TRUE")
    main_thread = threading.get_ident()
    threads = []

    def _gen():
        for idx in range(2):
            threads.append(threading.get_ident())
            yield idx

    assert list(prefetch(_gen())) == [0, 1]
    assert set(threads) == {main_thread}


def test_prefetch_propagates_errors_and_closes():
    def _failing():
        yield 0
        raise RuntimeError("decoding failed")

    iterator = prefetch(_failing())
    assert next(iterator) == 0
    with pytest.raises(RuntimeError, match="decoding failed"):
        next(iterator)

    closed = []

    def _gen():
        try:
            yield from range(100)
        finally:
            closed.append(True)

    for item in prefetch(_gen()):
        if item == 2:
            break
    assert closed == [True]


def test_prefetch_chunks():
    main_thread = threading.get_ident()
    threads = []

    def _gen():
        for idx in range(5):
            threads.append(threading.get_ident())
            yield idx

    # lazy inputs: the next chunk is produced in the background
    assert list(prefetch_chunks(_gen(), 2)) == [[0, 1], [2, 3], [4]]
    assert main_thread not in threads
    # in-memory inputs are only sliced, in the calling thread
    assert list(prefetch_chunks([0, 1, 2], 2)) == [[0, 1], [2]]
    assert list(prefetch_chunks((0, 1, 2), 5)) == [[0, 1, 2]]
    assert list(prefetch_chunks([], 2)) == []
    with pytest.raises(ValueError):
        next(prefetch_chunks([0], 0))


def test_prefetch_chunks_early_exit():
    produced, closed = [], []

    def _gen():
        try:
            for idx in range(10**6):
                produced.append(idx)
                yield idx
        finally:
            closed.append(True)

    chunks = prefetch_chunks(_gen(), 1000)
    assert next(chunks) == list(range(1000))
    chunks.close()
    # the chunk being produced ahead is abandoned after the element in progress, and the input is released
    assert len(produced) < 1002
    assert closed == [True]
