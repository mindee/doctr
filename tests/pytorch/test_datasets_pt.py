import json
import os
from contextlib import contextmanager
from shutil import make_archive, move

import h5py
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, RandomSampler

from doctr import datasets
from doctr.datasets.generator import base
from doctr.file_utils import CLASS_NAME
from doctr.transforms import Resize, SampleCompose


@contextmanager
def _moved_away(path):
    # Remove a file of a session-wide fixture folder for the duration of a check, and restore it even if the check fails
    move(path, f"{path}.tmp")
    try:
        yield
    finally:
        move(f"{path}.tmp", path)


def _validate_dataset(ds, input_size, batch_size=2, class_indices=False, is_polygons=False):
    # Fetch one sample
    sample = ds[0]
    img, target = sample.image, sample.target

    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, *input_size)
    assert img.dtype == torch.float32
    assert isinstance(target, dict)
    assert isinstance(target["boxes"], np.ndarray) and target["boxes"].dtype == np.float32
    if is_polygons:
        assert target["boxes"].ndim == 3 and target["boxes"].shape[1:] == (4, 2)
    else:
        assert target["boxes"].ndim == 2 and target["boxes"].shape[1:] == (4,)
    assert np.all(np.logical_and(target["boxes"] <= 1, target["boxes"] >= 0))
    if class_indices:
        assert isinstance(target["labels"], np.ndarray) and target["labels"].dtype == np.int64
    else:
        assert isinstance(target["labels"], list) and all(isinstance(s, str) for s in target["labels"])
    assert len(target["labels"]) == len(target["boxes"])

    # Check batching
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        drop_last=True,
        sampler=RandomSampler(ds),
        num_workers=0,
        pin_memory=True,
        collate_fn=ds.collate_fn,
    )

    images, targets = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (batch_size, 3, *input_size)
    assert isinstance(targets, list) and all(isinstance(elt, dict) for elt in targets)


def _validate_dataset_recognition_part(ds, input_size, batch_size=2):
    # Fetch one sample
    sample = ds[0]
    img, label = sample.image, sample.target

    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, *input_size)
    assert img.dtype == torch.float32
    assert isinstance(label, str)

    # Check batching
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        drop_last=True,
        sampler=RandomSampler(ds),
        num_workers=0,
        pin_memory=True,
        collate_fn=ds.collate_fn,
    )

    images, labels = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (batch_size, 3, *input_size)
    assert isinstance(labels, list) and all(isinstance(elt, str) for elt in labels)


def _validate_dataset_detection_part(ds, input_size, batch_size=2, is_polygons=False):
    # Fetch one sample
    sample = ds[0]
    img, target = sample.image, sample.target

    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, *input_size)
    assert img.dtype == torch.float32
    assert isinstance(target, np.ndarray) and target.dtype == np.float32
    if is_polygons:
        assert target.ndim == 3 and target.shape[1:] == (4, 2)
    else:
        assert target.ndim == 2 and target.shape[1:] == (4,)
    assert np.all(np.logical_and(target <= 1, target >= 0))

    # Check batching
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        drop_last=True,
        sampler=RandomSampler(ds),
        num_workers=0,
        pin_memory=True,
        collate_fn=ds.collate_fn,
    )

    images, targets = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (batch_size, 3, *input_size)
    assert isinstance(targets, list) and all(isinstance(elt, np.ndarray) for elt in targets)


def test_visiondataset():
    url = "https://github.com/mindee/doctr/releases/download/v0.6.0/mnist.zip"
    with pytest.raises(ValueError):
        datasets.datasets.VisionDataset(url, download=False)

    dataset = datasets.datasets.VisionDataset(url, download=True, extract_archive=True)
    assert len(dataset) == 0
    assert repr(dataset) == "VisionDataset()"


def test_rotation_dataset(mock_image_folder):
    input_size = (1024, 1024)

    ds = datasets.OrientationDataset(img_folder=mock_image_folder, img_transforms=Resize(input_size))
    assert len(ds) == 5
    sample = ds[0]
    img, target = sample.image, sample.target
    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape[-2:] == input_size
    # Prefilled rotation targets
    assert isinstance(target, np.ndarray) and target.dtype == np.int64
    # check that all prefilled targets are 0 (degrees)
    assert np.all(target == 0)

    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
    images, targets = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (2, 3, *input_size)
    assert isinstance(targets, list) and all(isinstance(elt, np.ndarray) for elt in targets)


def test_font_style_dataset(mock_image_folder, tmpdir_factory):
    input_size = (64, 256)
    style = {
        "text": "jedi",
        "bold": True,
        "italic": False,
        "underline": "double",
        "strikethrough": False,
        "color": "red",
        "highlight": None,
        "category": "SERIF",
        "family": "Lora",
    }
    labels = {f"mock_image_file_{idx}.jpeg": style for idx in range(5)}
    label_file = tmpdir_factory.mktemp("labels").join("labels.json")
    with open(label_file, "w") as f:
        json.dump(labels, f)

    ds = datasets.FontStyleDataset(
        img_folder=mock_image_folder, labels_path=str(label_file), img_transforms=Resize(input_size)
    )
    assert len(ds) == 5
    img, target = ds[0].image, ds[0].target
    assert isinstance(img, torch.Tensor) and img.shape[-2:] == input_size
    attributes = datasets.FONT_STYLE_ATTRIBUTES
    # handwritten (False) is derived from the font category when the label has no "handwritten" key
    expected = [1, 0, 2, 0, attributes["color"].index("red"), 0, 0, 1, attributes["family"].index("Lora")]
    assert isinstance(target, np.ndarray) and target.dtype == np.int64 and target.tolist() == expected
    # The resize with padding leaves the class targets unchanged
    ds_pad = datasets.FontStyleDataset(
        img_folder=mock_image_folder,
        labels_path=str(label_file),
        img_transforms=Resize(input_size, preserve_aspect_ratio=True, symmetric_pad=True),
    )
    assert ds_pad[0].target.tolist() == expected

    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
    images, targets = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (2, 3, *input_size)
    assert np.stack(targets).shape == (2, len(attributes))

    # Merge
    ds.merge_dataset(ds_pad)
    assert len(ds) == 10 and ds[9].target.tolist() == expected

    # handwritten: derived from a handwriting font category, or given explicitly
    handwritten_idx = list(attributes).index("handwritten")
    assert datasets.encode_font_style({**style, "category": "HANDWRITING"})[handwritten_idx] == 1
    assert datasets.encode_font_style({**style, "handwritten": True})[handwritten_idx] == 1
    with pytest.raises(KeyError):
        datasets.encode_font_style({k: v for k, v in style.items() if k != "category"})

    # Invalid labels
    for invalid in ({**style, "family": "Comic Sans"}, {k: v for k, v in style.items() if k != "bold"}):
        bad_file = tmpdir_factory.mktemp("labels").join("labels.json")
        with open(bad_file, "w") as f:
            json.dump({"mock_image_file_0.jpeg": invalid}, f)
        with pytest.raises(ValueError):
            datasets.FontStyleDataset(img_folder=mock_image_folder, labels_path=str(bad_file))
    missing_file = tmpdir_factory.mktemp("labels").join("labels.json")
    with open(missing_file, "w") as f:
        json.dump({"missing.jpeg": style}, f)
    with pytest.raises(FileNotFoundError):
        datasets.FontStyleDataset(img_folder=mock_image_folder, labels_path=str(missing_file))


def test_detection_dataset(mock_image_folder, mock_detection_label):
    input_size = (1024, 1024)

    ds = datasets.DetectionDataset(
        img_folder=mock_image_folder,
        label_path=mock_detection_label,
        img_transforms=Resize(input_size),
    )

    assert len(ds) == 5
    sample = ds[0]
    img, target_dict = sample.image, sample.target
    target = target_dict[CLASS_NAME]
    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape[-2:] == input_size
    # Bounding boxes
    assert isinstance(target_dict, dict)
    assert isinstance(target, np.ndarray) and target.dtype == np.float32
    assert np.all(np.logical_and(target[:, :4] >= 0, target[:, :4] <= 1))
    assert target.shape[1] == 4

    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
    images, targets = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (2, 3, *input_size)
    assert isinstance(targets, list) and all(
        isinstance(elt, np.ndarray) for target in targets for elt in target.values()
    )
    # Rotated DS
    rotated_ds = datasets.DetectionDataset(
        img_folder=mock_image_folder,
        label_path=mock_detection_label,
        img_transforms=Resize(input_size),
        use_polygons=True,
    )
    r_target = rotated_ds[0].target
    assert r_target[CLASS_NAME].shape[1:] == (4, 2)

    # File existence check
    img_name, _ = ds.data[0]
    with _moved_away(os.path.join(ds.root, img_name)), pytest.raises(FileNotFoundError):
        datasets.DetectionDataset(mock_image_folder, mock_detection_label)


@pytest.mark.parametrize(
    "use_polygons",
    [False, True],
)
def test_layout_dataset(mock_image_folder, mock_layout_label, use_polygons):
    input_size = (1024, 1024)

    ds = datasets.LayoutDataset(
        img_folder=mock_image_folder,
        label_path=mock_layout_label,
        img_transforms=Resize(input_size, return_padding_mask=True),
        use_polygons=use_polygons,
    )

    assert len(ds) == 5
    sample = ds[0]
    img, padding_mask, target_dict = sample.image, sample.mask, sample.target
    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape[-2:] == input_size
    assert isinstance(padding_mask, torch.Tensor)
    assert padding_mask.dtype == torch.bool
    assert padding_mask.shape == input_size
    assert isinstance(target_dict, dict)
    expected_classes = {"Table", "Header", "Footer", "Text"}
    assert set(target_dict.keys()) == expected_classes
    for class_name, target in target_dict.items():
        assert isinstance(target, np.ndarray)
        assert target.dtype == np.float32
        if use_polygons:
            assert target.ndim == 3
            assert target.shape[1:] == (4, 2)
        else:
            assert target.ndim == 2
            assert target.shape[1:] == (4,)
        assert np.all(np.logical_and(target >= 0, target <= 1))
    assert ds.class_names == sorted(expected_classes)
    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
    images, targets = next(iter(loader))
    assert isinstance(images, tuple) and len(images) == 2
    img, padding_mask = images
    assert isinstance(img, torch.Tensor)
    assert img.shape == (2, 3, *input_size)
    assert isinstance(padding_mask, torch.Tensor)
    assert padding_mask.shape == (2, *input_size)
    assert isinstance(targets, list)
    assert all(isinstance(target, dict) for target in targets)
    for target in targets:
        assert set(target.keys()) == expected_classes
        assert all(isinstance(v, np.ndarray) for v in target.values())


def _broken_layout_labels(label_path, tmp_path, first_label):
    # Copy of the labels with the first entry replaced: the session-wide fixtures are never modified
    with open(label_path) as f:
        labels = json.load(f)
    labels[next(iter(labels))] = first_label
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(labels))
    return str(path)


@pytest.mark.parametrize(
    "first_label, exc_type, match",
    [
        [{"classes": ["Text"]}, KeyError, "missing 'polygons'"],
        [{"polygons": [[[0, 0], [1, 0], [1, 1], [0, 1]]]}, KeyError, "missing 'classes'"],
        [
            {"polygons": [[[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 0], [1, 0], [1, 1], [0, 1]]], "classes": ["Text"]},
            ValueError,
            "number of polygons",
        ],
        # Only 3 points
        [
            {"polygons": [[[0, 0], [1, 0], [1, 1]]], "classes": ["Text"]},
            ValueError,
            "polygons are expected to have shape",
        ],
    ],
)
def test_layout_dataset_invalid_labels(mock_image_folder, mock_layout_label, tmp_path, first_label, exc_type, match):
    label_path = _broken_layout_labels(mock_layout_label, tmp_path, first_label)
    with pytest.raises(exc_type, match=match):
        datasets.LayoutDataset(img_folder=mock_image_folder, label_path=label_path)


def test_layout_dataset_missing_files(mock_image_folder, mock_layout_label, tmp_path):
    # A labeled image that is not in the folder
    with open(mock_layout_label) as f:
        labels = json.load(f)
    labels["missing_image.jpeg"] = next(iter(labels.values()))
    label_path = tmp_path / "labels.json"
    label_path.write_text(json.dumps(labels))
    with pytest.raises(FileNotFoundError):
        datasets.LayoutDataset(img_folder=mock_image_folder, label_path=str(label_path))
    # A missing label file
    with pytest.raises(FileNotFoundError):
        datasets.LayoutDataset(img_folder=mock_image_folder, label_path=str(tmp_path / "does_not_exist.json"))


@pytest.mark.parametrize("use_polygons", [False, True])
def test_table_dataset(mock_image_folder, mock_table_label, use_polygons):
    input_size = (1024, 1024)

    ds = datasets.TableStructureDataset(
        img_folder=mock_image_folder,
        label_path=mock_table_label,
        sample_transforms=SampleCompose([Resize(input_size, preserve_aspect_ratio=True, symmetric_pad=True)]),
        use_polygons=use_polygons,
    )

    assert len(ds) == 5
    sample = ds[0]
    img, target = sample.image, sample.target
    assert isinstance(img, torch.Tensor) and img.dtype == torch.float32
    assert img.shape[-2:] == input_size
    assert isinstance(target, dict) and set(target) == {"cells", "logic"}
    assert isinstance(target["cells"], np.ndarray) and target["cells"].dtype == np.float32
    if use_polygons:
        assert target["cells"].ndim == 3 and target["cells"].shape[1:] == (4, 2)
    else:
        assert target["cells"].ndim == 2 and target["cells"].shape[1:] == (4,)
    assert np.all(np.logical_and(target["cells"] >= 0, target["cells"] <= 1))
    assert target["logic"].dtype == np.int64
    assert target["logic"].shape == (target["cells"].shape[0], 4)

    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
    images, targets = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (2, 3, *input_size)
    assert isinstance(targets, list) and all(set(t) == {"cells", "logic"} for t in targets)
    for batch_target in targets:
        if use_polygons:
            assert batch_target["cells"].shape[1:] == (4, 2)
        else:
            assert batch_target["cells"].shape[1:] == (4,)

    # File existence check
    img_name, _ = ds.data[0]
    with _moved_away(os.path.join(mock_image_folder, img_name)), pytest.raises(FileNotFoundError):
        datasets.TableStructureDataset(mock_image_folder, mock_table_label)


def test_recognition_dataset(mock_image_folder, mock_recognition_label, monkeypatch):
    input_size = (32, 128)
    ds = datasets.RecognitionDataset(
        img_folder=mock_image_folder,
        labels_path=mock_recognition_label,
        img_transforms=Resize(input_size, preserve_aspect_ratio=True),
    )
    assert len(ds) == 5
    sample = ds[0]
    image, label = sample.image, sample.target
    assert isinstance(image, torch.Tensor)
    assert image.shape[-2:] == input_size
    assert image.dtype == torch.float32
    assert isinstance(label, str)

    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
    images, labels = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (2, 3, *input_size)
    assert isinstance(labels, list) and all(isinstance(elt, str) for elt in labels)

    # File existence check
    img_name, _ = ds.data[0]
    with _moved_away(os.path.join(ds.root, img_name)), pytest.raises(FileNotFoundError):
        datasets.RecognitionDataset(mock_image_folder, mock_recognition_label)

    # Merge datasets with a relative image folder
    monkeypatch.chdir(os.path.dirname(mock_image_folder))
    img_folder = os.path.basename(mock_image_folder)
    ds = datasets.RecognitionDataset(
        img_folder=img_folder,
        labels_path=mock_recognition_label,
        img_transforms=Resize(input_size, preserve_aspect_ratio=True),
    )
    labels = [label for _, label in ds.data]
    ds.merge_dataset(datasets.RecognitionDataset(img_folder, mock_recognition_label))
    ds.merge_dataset(datasets.RecognitionDataset(img_folder, mock_recognition_label))
    assert len(ds) == 15

    loader = DataLoader(ds, batch_size=5, collate_fn=ds.collate_fn)
    merged_labels = []
    for images, batch_labels in loader:
        assert isinstance(images, torch.Tensor) and images.shape == (5, 3, *input_size)
        merged_labels.extend(batch_labels)
    assert merged_labels == 3 * labels


@pytest.mark.parametrize(
    "use_polygons",
    [False, True],
)
def test_ocrdataset(mock_ocrdataset, use_polygons):
    input_size = (512, 512)

    ds = datasets.OCRDataset(
        *mock_ocrdataset,
        img_transforms=Resize(input_size),
        use_polygons=use_polygons,
    )

    assert len(ds) == 3
    _validate_dataset(ds, input_size, is_polygons=use_polygons)

    # File existence check
    img_name, _ = ds.data[0]
    with _moved_away(os.path.join(ds.root, img_name)), pytest.raises(FileNotFoundError):
        datasets.OCRDataset(*mock_ocrdataset)


@pytest.mark.parametrize("use_polygons, expected_shape", [(False, (0, 4)), (True, (0, 4, 2))])
def test_ocrdataset_image_without_words(tmp_path, mock_image_stream, use_polygons, expected_shape):
    # An image without any word has the same box format as the other images
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "empty.jpg").write_bytes(mock_image_stream)
    (tmp_path / "labels.json").write_text(json.dumps({"empty.jpg": {"typed_words": []}}))

    ds = datasets.OCRDataset(str(tmp_path / "images"), str(tmp_path / "labels.json"), use_polygons=use_polygons)
    target = ds[0].target
    assert target["boxes"].shape == expected_shape
    assert target["labels"] == []


def test_charactergenerator():
    input_size = (32, 32)
    vocab = "abcdef"

    ds = datasets.CharacterGenerator(
        vocab=vocab,
        num_samples=10,
        cache_samples=True,
        img_transforms=Resize(input_size),
    )

    assert len(ds) == 10
    sample = ds[0]
    image, label = sample.image, sample.target
    assert isinstance(image, torch.Tensor)
    assert image.shape[-2:] == input_size
    assert image.dtype == torch.float32
    assert isinstance(label, int) and label < len(vocab)

    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
    images, targets = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (2, 3, *input_size)
    assert isinstance(targets, list) and len(targets) == 2
    assert all(isinstance(t, int) for t in targets)

    ds = datasets.CharacterGenerator(vocab=vocab, num_samples=10, cache_samples=False)
    sample = ds[0]
    assert isinstance(sample.image, torch.Tensor)
    assert isinstance(sample.target, int) and sample.target < len(vocab)


def test_wordgenerator(monkeypatch):
    input_size = (32, 128)
    wordlen_range = (1, 10)
    vocab = "abcdef"

    ds = datasets.WordGenerator(
        vocab=vocab,
        min_chars=wordlen_range[0],
        max_chars=wordlen_range[1],
        num_samples=10,
        cache_samples=True,
        img_transforms=Resize(input_size),
    )

    assert len(ds) == 10
    sample = ds[0]
    image, target = sample.image, sample.target
    assert isinstance(image, torch.Tensor)
    assert image.shape[-2:] == input_size
    assert image.dtype == torch.float32
    assert isinstance(target, str) and len(target) >= wordlen_range[0] and len(target) <= wordlen_range[1]
    assert all(char in vocab for char in target)

    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
    images, targets = next(iter(loader))
    assert isinstance(images, torch.Tensor) and images.shape == (2, 3, *input_size)
    assert isinstance(targets, list) and len(targets) == 2 and all(isinstance(t, str) for t in targets)

    # Each word must be drawn with a single font that can render all its chars (#2016).
    monkeypatch.setattr(base, "get_font_candidates", lambda: ())
    monkeypatch.setattr(base, "_load_font", lambda family, size: None)
    monkeypatch.setattr(base, "_renders_char", lambda char, font, size: char == "a" or font == "second.ttf")
    monkeypatch.setattr(base, "synthesize_text_img", lambda text, font_family=None: Image.new("RGB", (8, 8)))

    ds = datasets.WordGenerator(
        vocab="ab",
        min_chars=4,
        max_chars=4,
        num_samples=16,
        cache_samples=True,
        font_family=["first.ttf", "second.ttf"],
    )
    assert ds._vocab_per_font == {"first.ttf": "a", "second.ttf": "ab"}
    for _, target in ds._data:
        assert len(target) == 4

    ds = datasets.WordGenerator(
        vocab="ab",
        min_chars=4,
        max_chars=4,
        num_samples=16,
        cache_samples=False,
        font_family=["first.ttf", "second.ttf"],
    )
    sample = ds[0]
    assert isinstance(sample.image, torch.Tensor)
    assert len(sample.target) == 4

    # An empty word can not be drawn, so the word length range is checked upfront
    for min_chars, max_chars in ((0, 3), (-1, 3), (4, 2)):
        with pytest.raises(ValueError, match="expected 1 <= min_chars <= max_chars"):
            datasets.WordGenerator(vocab="ab", min_chars=min_chars, max_chars=max_chars, num_samples=4)


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples",
    [
        [[512, 512], 3],  # Actual set has 2700 training samples and 300 test samples
    ],
)
def test_artefact_detection(input_size, num_samples, rotate, mock_doc_artefacts):
    # monkeypatch the path to temporary dataset
    datasets.DocArtefacts.URL = mock_doc_artefacts
    datasets.DocArtefacts.SHA256 = None

    ds = datasets.DocArtefacts(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        cache_dir="/".join(mock_doc_artefacts.split("/")[:-2]),
        cache_subdir=mock_doc_artefacts.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"DocArtefacts(train={True})"
    _validate_dataset(ds, input_size, class_indices=True, is_polygons=rotate)


# NOTE: following datasets support also recognition task


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 3, False, False],  # Actual set has 626 training samples and 360 test samples
        [[32, 128], 15, True, False],  # recognition
        [[512, 512], 3, False, True],  # detection
    ],
)
def test_sroie(input_size, num_samples, rotate, recognition, detection, mock_sroie_dataset):
    # monkeypatch the path to temporary dataset
    datasets.SROIE.TRAIN = (mock_sroie_dataset, None, "sroie2019_train_task1.zip")

    ds = datasets.SROIE(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
        cache_dir="/".join(mock_sroie_dataset.split("/")[:-2]),
        cache_subdir=mock_sroie_dataset.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"SROIE(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.SROIE(
            train=True,
            download=True,
            recognition_task=True,
            detection_task=True,
            cache_dir="/".join(mock_sroie_dataset.split("/")[:-2]),
            cache_subdir=mock_sroie_dataset.split("/")[-2],
        )


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 5, False, False],  # Actual set has 229 train and 233 test samples
        [[32, 128], 25, True, False],  # recognition
        [[512, 512], 5, False, True],  # detection
    ],
)
def test_ic13_dataset(input_size, num_samples, rotate, recognition, detection, mock_ic13):
    ds = datasets.IC13(
        *mock_ic13,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
    )

    assert len(ds) == num_samples
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.IC13(*mock_ic13, recognition_task=True, detection_task=True)


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 3, False, False],  # Actual set has 7149 train and 796 test samples
        [[32, 128], 5, True, False],  # recognition
        [[512, 512], 3, False, True],  # detection
    ],
)
def test_imgur5k_dataset(input_size, num_samples, rotate, recognition, detection, mock_imgur5k):
    ds = datasets.IMGUR5K(
        *mock_imgur5k,
        train=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
    )

    assert len(ds) == num_samples - 1  # -1 because of the test set 90 / 10 split
    assert repr(ds) == f"IMGUR5K(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.IMGUR5K(*mock_imgur5k, train=True, recognition_task=True, detection_task=True)


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[32, 128], 3, False, False],  # Actual set has 33402 training samples and 13068 test samples
        [[32, 128], 12, True, False],  # recognition
        [[32, 128], 3, False, True],  # detection
    ],
)
def test_svhn(input_size, num_samples, rotate, recognition, detection, mock_svhn_dataset):
    # monkeypatch the path to temporary dataset
    datasets.SVHN.TRAIN = (mock_svhn_dataset, None, "svhn_train.tar")

    ds = datasets.SVHN(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
        cache_dir="/".join(mock_svhn_dataset.split("/")[:-2]),
        cache_subdir=mock_svhn_dataset.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"SVHN(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.SVHN(
            train=True,
            download=True,
            recognition_task=True,
            detection_task=True,
            cache_dir="/".join(mock_svhn_dataset.split("/")[:-2]),
            cache_subdir=mock_svhn_dataset.split("/")[-2],
        )


@pytest.mark.parametrize("recognition", [True, False])
def test_svhn_digit_zero(recognition, tmp_path, monkeypatch):
    # The classes of SVHN go from 1 to 10, where 10 is the digit 0: the house numbers 100 and 0
    house_numbers = {"1.png": [1, 10, 10], "2.png": [10]}
    train_root = tmp_path / "svhn" / "train"
    train_root.mkdir(parents=True)
    # Same layout as the original file: the values are references, except the ones of an image with a single digit
    with h5py.File(train_root / "digitStruct.mat", "w") as f:
        names = f.create_dataset("digitStruct/name", (len(house_numbers), 1), dtype=h5py.ref_dtype)
        bboxes = f.create_dataset("digitStruct/bbox", (len(house_numbers), 1), dtype=h5py.ref_dtype)
        for idx, (img_name, digits) in enumerate(house_numbers.items()):
            Image.new("RGB", (64, 32)).save(train_root / img_name)
            name = f.create_dataset(f"refs/name_{idx}", data=np.array([[ord(char)] for char in img_name], np.uint16))
            names[idx, 0] = name.ref
            bbox = f.create_group(f"refs/bbox_{idx}")
            bboxes[idx, 0] = bbox.ref
            num_digits = len(digits)
            for key, values in {
                "height": [20] * num_digits,
                "label": digits,
                "left": [5 + 15 * pos for pos in range(num_digits)],
                "top": [5] * num_digits,
                "width": [10] * num_digits,
            }.items():
                if num_digits == 1:
                    bbox.create_dataset(key, data=np.array([values], np.float64))
                    continue
                refs = bbox.create_dataset(key, (num_digits, 1), dtype=h5py.ref_dtype)
                for pos, value in enumerate(values):
                    refs[pos, 0] = f.create_dataset(f"refs/{key}_{idx}_{pos}", data=np.array([[value]], np.float64)).ref

    archive_path = make_archive(str(tmp_path / "svhn_train"), "tar", tmp_path / "svhn")
    monkeypatch.setattr(datasets.SVHN, "TRAIN", (archive_path, None, "svhn_train.tar"))
    ds = datasets.SVHN(
        train=True,
        download=True,
        recognition_task=recognition,
        cache_dir=str(tmp_path.parent),
        cache_subdir=tmp_path.name,
    )

    targets = [ds[idx].target for idx in range(len(ds))]
    if recognition:
        assert targets == ["1", "0", "0", "0"]
    else:
        assert [target["labels"] for target in targets] == [["1", "0", "0"], ["0"]]


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 3, False, False],  # Actual set has 149 training samples and 50 test samples
        [[32, 128], 9, True, False],  # recognition
        [[512, 512], 3, False, True],  # detection
    ],
)
def test_funsd(input_size, num_samples, rotate, recognition, detection, mock_funsd_dataset):
    # monkeypatch the path to temporary dataset
    datasets.FUNSD.URL = mock_funsd_dataset
    datasets.FUNSD.SHA256 = None
    datasets.FUNSD.FILE_NAME = "funsd.zip"

    ds = datasets.FUNSD(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
        cache_dir="/".join(mock_funsd_dataset.split("/")[:-2]),
        cache_subdir=mock_funsd_dataset.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"FUNSD(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.FUNSD(
            train=True,
            download=True,
            recognition_task=True,
            detection_task=True,
            cache_dir="/".join(mock_funsd_dataset.split("/")[:-2]),
            cache_subdir=mock_funsd_dataset.split("/")[-2],
        )


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 3, False, False],  # Actual set has 800 training samples and 100 test samples
        [[32, 128], 9, True, False],  # recognition
        [[512, 512], 3, False, True],  # detection
    ],
)
def test_cord(input_size, num_samples, rotate, recognition, detection, mock_cord_dataset):
    # monkeypatch the path to temporary dataset
    datasets.CORD.TRAIN = (mock_cord_dataset, None, "cord_train.zip")

    ds = datasets.CORD(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
        cache_dir="/".join(mock_cord_dataset.split("/")[:-2]),
        cache_subdir=mock_cord_dataset.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"CORD(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.CORD(
            train=True,
            download=True,
            recognition_task=True,
            detection_task=True,
            cache_dir="/".join(mock_cord_dataset.split("/")[:-2]),
            cache_subdir=mock_cord_dataset.split("/")[-2],
        )


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 2, False, False],  # Actual set has 772875 training samples and 85875 test samples
        [[32, 128], 10, True, False],  # recognition
        [[512, 512], 2, False, True],  # detection
    ],
)
def test_synthtext(input_size, num_samples, rotate, recognition, detection, mock_synthtext_dataset):
    # monkeypatch the path to temporary dataset
    datasets.SynthText.URL = mock_synthtext_dataset
    datasets.SynthText.SHA256 = None

    ds = datasets.SynthText(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
        cache_dir="/".join(mock_synthtext_dataset.split("/")[:-2]),
        cache_subdir=mock_synthtext_dataset.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"SynthText(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.SynthText(
            train=True,
            download=True,
            recognition_task=True,
            detection_task=True,
            cache_dir="/".join(mock_synthtext_dataset.split("/")[:-2]),
            cache_subdir=mock_synthtext_dataset.split("/")[-2],
        )


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[32, 128], 1, False, False],  # Actual set has 2000 training samples and 3000 test samples
        [[32, 128], 1, True, False],  # recognition
        [[32, 128], 1, False, True],  # detection
    ],
)
def test_iiit5k(input_size, num_samples, rotate, recognition, detection, mock_iiit5k_dataset):
    # monkeypatch the path to temporary dataset
    datasets.IIIT5K.URL = mock_iiit5k_dataset
    datasets.IIIT5K.SHA256 = None

    ds = datasets.IIIT5K(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
        cache_dir="/".join(mock_iiit5k_dataset.split("/")[:-2]),
        cache_subdir=mock_iiit5k_dataset.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"IIIT5K(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size, batch_size=1)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, batch_size=1, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, batch_size=1, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.IIIT5K(
            train=True,
            download=True,
            recognition_task=True,
            detection_task=True,
            cache_dir="/".join(mock_iiit5k_dataset.split("/")[:-2]),
            cache_subdir=mock_iiit5k_dataset.split("/")[-2],
        )


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 3, False, False],  # Actual set has 100 training samples and 249 test samples
        [[32, 128], 3, True, False],  # recognition
        [[512, 512], 3, False, True],  # detection
    ],
)
def test_svt(input_size, num_samples, rotate, recognition, detection, mock_svt_dataset):
    # monkeypatch the path to temporary dataset
    datasets.SVT.URL = mock_svt_dataset
    datasets.SVT.SHA256 = None

    ds = datasets.SVT(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
        cache_dir="/".join(mock_svt_dataset.split("/")[:-2]),
        cache_subdir=mock_svt_dataset.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"SVT(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.SVT(
            train=True,
            download=True,
            recognition_task=True,
            detection_task=True,
            cache_dir="/".join(mock_svt_dataset.split("/")[:-2]),
            cache_subdir=mock_svt_dataset.split("/")[-2],
        )


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 3, False, False],  # Actual set has 246 training samples and 249 test samples
        [[32, 128], 3, True, False],  # recognition
        [[512, 512], 3, False, True],  # detection
    ],
)
def test_ic03(input_size, num_samples, rotate, recognition, detection, mock_ic03_dataset):
    # monkeypatch the path to temporary dataset
    datasets.IC03.TRAIN = (mock_ic03_dataset, None, "ic03_train.zip")

    ds = datasets.IC03(
        train=True,
        download=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
        cache_dir="/".join(mock_ic03_dataset.split("/")[:-2]),
        cache_subdir=mock_ic03_dataset.split("/")[-2],
    )

    assert len(ds) == num_samples
    assert repr(ds) == f"IC03(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.IC03(
            train=True,
            download=True,
            recognition_task=True,
            detection_task=True,
            cache_dir="/".join(mock_ic03_dataset.split("/")[:-2]),
            cache_subdir=mock_ic03_dataset.split("/")[-2],
        )


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 2, False, False],  # Actual set has 1268 training samples and 472 test samples
        [[32, 128], 3, True, False],  # recognition
        [[512, 512], 2, False, True],  # detection
    ],
)
def test_wildreceipt_dataset(input_size, num_samples, rotate, recognition, detection, mock_wildreceipt_dataset):
    ds = datasets.WILDRECEIPT(
        *mock_wildreceipt_dataset,
        train=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
    )
    assert len(ds) == num_samples
    assert repr(ds) == f"WILDRECEIPT(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.WILDRECEIPT(*mock_wildreceipt_dataset, train=True, recognition_task=True, detection_task=True)


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize(
    "input_size, num_samples, recognition, detection",
    [
        [[512, 512], 3, False, False],  # Actual set has 13880 training samples and 3261 test samples
        [[32, 128], 3, True, False],  # recognition
        [[512, 512], 3, False, True],  # detection
    ],
)
def test_cocotext_dataset(input_size, num_samples, rotate, recognition, detection, mock_cocotext_dataset):
    ds = datasets.COCOTEXT(
        *mock_cocotext_dataset,
        train=True,
        img_transforms=Resize(input_size),
        use_polygons=rotate,
        recognition_task=recognition,
        detection_task=detection,
    )
    assert len(ds) == num_samples
    assert repr(ds) == f"COCOTEXT(train={True})"
    if recognition:
        _validate_dataset_recognition_part(ds, input_size)
    elif detection:
        _validate_dataset_detection_part(ds, input_size, is_polygons=rotate)
    else:
        _validate_dataset(ds, input_size, is_polygons=rotate)

    with pytest.raises(ValueError):
        datasets.COCOTEXT(*mock_cocotext_dataset, train=True, recognition_task=True, detection_task=True)


# NOTE: following datasets are only for recognition task


def test_mjsynth_dataset(mock_mjsynth_dataset):
    input_size = (32, 128)
    ds = datasets.MJSynth(
        *mock_mjsynth_dataset,
        img_transforms=Resize(input_size, preserve_aspect_ratio=True),
    )

    assert len(ds) == 4  # Actual set has 7581382 train and 1337891 test samples
    assert repr(ds) == f"MJSynth(train={True})"
    _validate_dataset_recognition_part(ds, input_size)


def test_iiithws_dataset(mock_iiithws_dataset):
    input_size = (32, 128)
    ds = datasets.IIITHWS(
        *mock_iiithws_dataset,
        img_transforms=Resize(input_size, preserve_aspect_ratio=True),
    )

    assert len(ds) == 4  # Actual set has 7141797 train and 793533 test samples
    assert repr(ds) == f"IIITHWS(train={True})"
    _validate_dataset_recognition_part(ds, input_size)


@pytest.mark.parametrize("use_polygons", [False, True])
def test_detection_dataset_multiclass_missing_classes(mock_image_folder, tmpdir_factory, use_polygons):
    # Multi-class labels where some classes are absent (or every class is absent) in a given image
    poly_a = [[[10, 20], [60, 20], [60, 40], [10, 40]]]
    poly_b = [[[100, 200], [160, 200], [160, 240], [100, 240]]]
    per_image = [{"a": poly_a, "b": poly_b}, {"a": poly_a}, {"b": poly_b, "a": []}, {"a": [], "b": []}]
    labels = {
        f"mock_image_file_{idx}.jpeg": {"img_dimensions": (800, 600), "img_hash": "h", "polygons": polygons}
        for idx, polygons in enumerate(per_image)
    }
    label_path = tmpdir_factory.mktemp("labels_mc").join("labels.json")
    with open(label_path, "w") as f:
        json.dump(labels, f)

    ds = datasets.DetectionDataset(
        img_folder=mock_image_folder,
        label_path=str(label_path),
        img_transforms=Resize((512, 512)),
        use_polygons=use_polygons,
    )
    assert ds.class_names == ["a", "b"]
    box_shape = (4, 2) if use_polygons else (4,)
    expected_counts = [{"a": 1, "b": 1}, {"a": 1, "b": 0}, {"a": 0, "b": 1}, {"a": 0, "b": 0}]
    for idx, counts in enumerate(expected_counts):
        target = ds[idx].target
        # Every sample exposes every class, in the same order, so channel indices never shift
        assert list(target.keys()) == ["a", "b"]
        for cls_name, n_boxes in counts.items():
            assert target[cls_name].dtype == np.float32
            assert target[cls_name].shape == (n_boxes, *box_shape)
            assert np.all((target[cls_name] >= 0) & (target[cls_name] <= 1))

    loader = DataLoader(ds, batch_size=4, collate_fn=ds.collate_fn)
    images, targets = next(iter(loader))
    assert images.shape == (4, 3, 512, 512)
    assert all(list(t.keys()) == ["a", "b"] for t in targets)


def test_layout_dataset_empty_image(mock_image_folder, tmpdir_factory):
    # An image without any region is a valid all-background sample and must expose every class
    poly = [[[10, 20], [60, 20], [60, 40], [10, 40]]]
    labels = {
        "mock_image_file_0.jpeg": {"img_dimensions": (800, 600), "img_hash": "h", "polygons": poly, "classes": ["a"]},
        "mock_image_file_1.jpeg": {"img_dimensions": (800, 600), "img_hash": "h", "polygons": [], "classes": []},
    }
    label_path = tmpdir_factory.mktemp("labels_layout_empty").join("labels.json")
    with open(label_path, "w") as f:
        json.dump(labels, f)
    ds = datasets.LayoutDataset(img_folder=mock_image_folder, label_path=str(label_path))
    assert ds.class_names == ["a"]
    assert ds[1].target["a"].shape == (0, 4)
