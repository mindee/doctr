import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from doctr import datasets
from doctr.datasets.generator import base
from doctr.datasets.generator.base import _fonts_per_char, _renders_char, synthesize_text_img
from doctr.utils.fonts import get_font_candidates


@pytest.mark.parametrize("text", ["", "  ", "   "])
def test_synthesize_text_img_rejects_inkless_text(text):
    with pytest.raises(ValueError):
        synthesize_text_img(text)


@pytest.mark.parametrize("text", ["a", "g", ".", "_", "hello", "jedi!"])
def test_synthesize_text_img_keeps_the_whole_glyph(text):
    if not get_font_candidates():
        pytest.skip("no recommended system font installed")
    font = base._load_font(None, base.DEFAULT_FONT_SIZE)
    # Reference ink: the same text drawn far from any border
    canvas = Image.new("L", (400, 200))
    ImageDraw.Draw(canvas).text((100, 50), text, font=font, fill=255)
    expected_ink = np.count_nonzero(np.asarray(canvas))

    img = np.asarray(synthesize_text_img(text).convert("L"))

    # No part of the glyphs is cropped by the image borders
    assert np.count_nonzero(img) == expected_ink


def test_renders_char_smoke_on_a_real_font():
    if not get_font_candidates():
        pytest.skip("no recommended system font installed")
    assert _renders_char("a", get_font_candidates()[0], 32)


def test_renders_char_rejects_blank_and_notdef(monkeypatch):
    notdef = ((4, 4), b"notdef")
    ink = {"a": ((3, 5), b"glyph"), "?": notdef, " ": None}
    monkeypatch.setattr(base, "_glyph_ink", lambda font, char: ink[char])
    monkeypatch.setattr(base, "_notdef_ink", lambda family, size: frozenset({notdef}))
    base._renders_char.cache_clear()

    assert base._renders_char("a", None, 32)
    assert not base._renders_char("?", None, 32)
    assert not base._renders_char(" ", None, 32)
    base._renders_char.cache_clear()


def test_fonts_per_char_falls_back_to_system_fonts(monkeypatch):
    monkeypatch.setattr(base, "get_font_candidates", lambda: ("blind.ttf", "rescue.ttf"))
    monkeypatch.setattr(base, "_renders_char", lambda char, font, size: char != "x" or font == "rescue.ttf")

    mapping = base._fonts_per_char("ax", ["given.ttf"])

    assert mapping["a"] == ("given.ttf",)
    assert mapping["x"] == ("rescue.ttf",)


def test_fonts_per_char_accepts_whitespace():
    assert _fonts_per_char("a b", [None])[" "] == (None,)


def test_fonts_per_char_raises_when_no_font_renders(monkeypatch):
    monkeypatch.setattr(base, "get_font_candidates", lambda: ("blind.ttf",))
    monkeypatch.setattr(base, "_renders_char", lambda char, font, size: False)

    with pytest.raises(ValueError, match="cannot be rendered"):
        base._fonts_per_char("x", ["given.ttf"])


def test_resolve_fonts_raises_when_font_is_missing():
    with pytest.raises(ValueError, match="unable to locate font"):
        base._resolve_fonts("missing.ttf")


def test_visiondataset():
    url = "https://github.com/mindee/doctr/releases/download/v0.6.0/mnist.zip"
    with pytest.raises(ValueError):
        datasets.datasets.VisionDataset(url, download=False)

    dataset = datasets.datasets.VisionDataset(url, download=True, extract_archive=True)
    assert len(dataset) == 0
    assert repr(dataset) == "VisionDataset()"


def test_packed_samples(mock_image_path):
    import pickle

    from doctr.datasets.datasets.base import _PackedSamples

    samples = [
        ("a.jpg", "label"),
        ("b.jpg", np.array([[0, 0, 1, 1]], dtype=np.float32)),
        ("c.jpg", {"boxes": np.zeros((0, 4)), "labels": []}),
        (np.zeros((2, 3, 3), dtype=np.uint8), ("text", ["x"])),
    ]
    packed = _PackedSamples(samples[:2])
    packed.append(samples[2])
    packed.extend(samples[3:])
    assert len(packed) == 4
    assert packed[0] == ("a.jpg", "label") and packed[-4] == packed[0]
    assert np.array_equal(packed[1][1], samples[1][1]) and packed[2][1]["labels"] == []
    assert np.array_equal(packed[3][0], samples[3][0]) and packed[3][1] == ("text", ["x"])
    assert [name for name, _ in packed[:3]] == ["a.jpg", "b.jpg", "c.jpg"] == [name for name, _ in list(packed)[:3]]
    with pytest.raises(IndexError):
        packed[4]
    # Each read is a new object: the stored sample cannot be modified through it
    packed[2][1]["labels"].append("A")
    assert packed[2][1]["labels"] == []
    # It is sent to the DataLoader workers as is (spawn / distributed training)
    assert pickle.loads(pickle.dumps(packed))[0] == ("a.jpg", "label")

    # A dataset stores its samples packed, whatever is assigned to `data`
    ds = datasets.datasets.AbstractDataset(Path(mock_image_path).parent)
    assert len(ds) == 0 and isinstance(ds.data, _PackedSamples)
    ds.data = [(Path(mock_image_path).name, np.array([0]))]
    ds.data.append((Path(mock_image_path).name, np.array([1])))
    assert isinstance(ds.data, _PackedSamples) and len(ds) == 2
    assert np.array_equal(ds[1].target, np.array([1]))

    # Stored samples cannot be changed in place
    for change in (
        lambda: ds.data.__setitem__(0, ds.data[1]),
        lambda: ds.data.__delitem__(0),
        lambda: ds.data.__iadd__([ds.data[1]]),
    ):
        with pytest.raises(TypeError, match="cannot be changed in place"):
            change()
    assert len(ds) == 2


def test_abstractdataset(mock_image_path):
    with pytest.raises(ValueError):
        datasets.datasets.AbstractDataset("my/fantasy/folder")

    # Check transforms
    path = Path(mock_image_path)
    ds = datasets.datasets.AbstractDataset(path.parent)
    # Check target format
    with pytest.raises(AssertionError):
        ds.data = [(path.name, 0)]
        _ = ds[0]
    with pytest.raises(AssertionError):
        ds.data = [(path.name, dict(boxes=np.array([[0, 0, 1, 1]])))]
        _ = ds[0]
    with pytest.raises(AssertionError):
        ds.data = [(path.name, {"label": "A"})]
        _ = ds[0]

    # Patch some data
    ds.data = [(path.name, np.array([0]))]

    # Fetch the img
    sample = ds[0]
    img, target = sample.image, sample.target
    assert isinstance(target, np.ndarray)
    assert np.array_equal(target, np.array([0]))

    # Check img_transforms
    def img_transform(sample):
        sample.image = 1 - sample.image
        return sample

    ds.img_transforms = img_transform

    sample2 = ds[0]
    img2, target2 = sample2.image, sample2.target

    assert np.all(img2.numpy() == 1 - img.numpy())
    assert np.array_equal(target, target2)

    # Check sample_transforms
    ds.img_transforms = None

    def sample_transform(sample):
        sample.target = sample.target + 1
        return sample

    ds.sample_transforms = sample_transform

    sample3 = ds[0]
    img3, target3 = sample3.image, sample3.target

    assert np.all(img3.numpy() == img.numpy())
    assert np.array_equal(target3, target + 1)

    # Check inplace modifications
    ds.data = [(ds.data[0][0], "A")]

    def inplace_transfo(sample):
        sample.target += "B"
        return sample

    ds.sample_transforms = inplace_transfo

    t = ds[0].target
    t = ds[0].target

    assert t == "AB"


def test_vision_dataset_extracts_an_archive_whose_url_has_a_query(tmp_path):
    # DocArtefacts: ".../models?id=v0.4.0/artefact_detection-13fab8ce.zip&src=0" was saved as "...zip&src=0",
    # which shutil.unpack_archive does not recognize as a zip file
    (tmp_path / "datasets").mkdir()
    with zipfile.ZipFile(tmp_path / "datasets" / "sample.zip", "w") as archive:
        archive.writestr("images/a.txt", "a")
    ds = datasets.datasets.VisionDataset(
        "https://doctr-static.mindee.com/models?id=v0.4.0/sample.zip&src=0",
        extract_archive=True,
        download=True,
        cache_dir=str(tmp_path),
    )
    assert ds.root == tmp_path / "datasets" / "sample"
    assert (ds.root / "images" / "a.txt").read_text() == "a"


def _vision_dataset_from_tar(tmp_path, *member_names):
    (tmp_path / "datasets").mkdir()
    with tarfile.open(tmp_path / "datasets" / "sample.tar.gz", "w:gz") as archive:
        for name in member_names:
            member = tarfile.TarInfo(name)
            member.size = 1
            archive.addfile(member, io.BytesIO(b"a"))
    return datasets.datasets.VisionDataset(
        "https://example.com/sample.tar.gz", extract_archive=True, download=True, cache_dir=str(tmp_path)
    )


def test_vision_dataset_extracts_a_tar_archive(tmp_path):
    ds = _vision_dataset_from_tar(tmp_path, "images/a.txt")
    assert (ds.root / "images" / "a.txt").read_text() == "a"


def test_vision_dataset_rejects_a_tar_member_outside_of_its_folder(tmp_path):
    # The first member creates the dataset folder, which "../.." then leaves
    with pytest.raises(tarfile.OutsideDestinationError):
        _vision_dataset_from_tar(tmp_path, "images/a.txt", "../../escaped.txt")
    assert not (tmp_path / "escaped.txt").exists()
