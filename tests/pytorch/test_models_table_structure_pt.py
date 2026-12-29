import importlib

import numpy as np
import pytest
import torch

from doctr.io import read_img_as_numpy
from doctr.models import detection, ocr_predictor, recognition, table_predictor, table_structure
from doctr.models.table_structure import LynxTSR, TableCenterNet
from doctr.models.table_structure.predictor import TablePredictor
from doctr.transforms import Resize

_HEADS = {"hm": 2, "reg": 2, "ct2cn": 8, "cn2ct": 8, "lc": 2, "sp": 2}


def _grid_target(rows=2, cols=3, use_polygons=True):
    """A relative-coordinate {"cells", "logic"} target for a rows x cols grid."""
    xs, ys = np.linspace(0.1, 0.9, cols + 1), np.linspace(0.1, 0.9, rows + 1)
    cells, logic = [], []
    for r in range(rows):
        for c in range(cols):
            cells.append([[xs[c], ys[r]], [xs[c + 1], ys[r]], [xs[c + 1], ys[r + 1]], [xs[c], ys[r + 1]]])
            logic.append([c, c, r, r])

    cell_array = np.asarray(cells, dtype=np.float32).reshape(-1, 4, 2)
    if not use_polygons:
        cell_array = np.concatenate([cell_array.min(axis=1), cell_array.max(axis=1)], axis=1)
    return {"cells": cell_array, "logic": np.asarray(logic, dtype=np.int64).reshape(-1, 4)}


@pytest.mark.parametrize("train_mode", [True, False])
@pytest.mark.parametrize("assume_straight_pages", [True, False])
@pytest.mark.parametrize(
    "arch_name, input_shape",
    [
        ["tablecenternet", (3, 1024, 1024)],
    ],
)
def test_table_models(arch_name, input_shape, train_mode, assume_straight_pages):
    batch_size = 2
    model = table_structure.__dict__[arch_name](
        pretrained=True,
        assume_straight_pages=assume_straight_pages,
    )
    model = model.train() if train_mode else model.eval()
    assert isinstance(model, TableCenterNet)
    input_tensor = torch.rand((batch_size, *input_shape))
    target = [
        _grid_target(use_polygons=not assume_straight_pages),
        _grid_target(use_polygons=not assume_straight_pages),
    ]

    if torch.cuda.is_available():
        model.cuda()
        input_tensor = input_tensor.cuda()
    out = model(input_tensor, target, return_model_output=True, return_preds=not train_mode)
    assert isinstance(out, dict)
    assert len(out) == 3 if not train_mode else len(out) == 2
    # Check head maps
    assert "out_map" in out
    for name, channels in _HEADS.items():
        assert out["out_map"][name].shape[:2] == (batch_size, channels)
        assert out["out_map"][name].dtype == torch.float32

    # Check Preds
    if not train_mode:
        assert len(out["preds"]) == batch_size
        expected_shape = (4,) if assume_straight_pages else (4, 2)
        for pred in out["preds"]:
            assert set(pred) == {"polygons", "scores", "logical"}
            # Check logical coordinates have 4 entries per cell (start/end col, start/end row)
            assert pred["logical"].shape[1] == 4
            # Check that the number of cells, scores and logical coordinates are the same
            assert len(pred["polygons"]) == len(pred["scores"]) == len(pred["logical"])
            assert pred["polygons"].shape[1:] == expected_shape
            if pred["polygons"].size:
                # Check that cells are in the range [0, 1]
                assert np.all(pred["polygons"] >= 0) and np.all(pred["polygons"] <= 1)
                # Check that scores are between 0 and 1
                assert np.all(pred["scores"] >= 0) and np.all(pred["scores"] <= 1)
    # Check loss
    assert isinstance(out["loss"], torch.Tensor)
    assert hasattr(model, "from_pretrained")


@pytest.mark.parametrize("input_shape", [(3, 512, 512), (3, 1000, 1000), (3, 900, 700)])
def test_tablecenternet_input_shape(input_shape):
    # Any input size, also one that is not a multiple of 32 (the decoder crops its upsampled maps)
    model = table_structure.tablecenternet(pretrained=False, pretrained_backbone=False, input_shape=input_shape)
    assert model.cfg["input_shape"] == input_shape
    out = model(torch.rand((1, *input_shape)), [_grid_target()], return_model_output=True)
    assert out["out_map"]["hm"].shape[-2:] == (input_shape[1] // 4, input_shape[2] // 4)
    assert torch.isfinite(out["loss"])


@pytest.mark.parametrize("assume_straight_pages", [True, False])
def test_lynxtsr(assume_straight_pages):
    batch_size = 2
    model = table_structure.lynxtsr(pretrained=True, assume_straight_pages=assume_straight_pages).eval()
    assert isinstance(model, LynxTSR)
    # Two canvases (the default size of the model): a picture at the top left (a tall one and a wide one), black
    # padding elsewhere
    size = model.cfg["input_shape"][-1]
    shapes = [(size, 2 * size // 3), (size // 3, size)]
    canvases = torch.zeros((batch_size, 3, size, size))
    for idx, (h, w) in enumerate(shapes):
        canvases[idx, :, :h, :w] = torch.rand((3, h, w)).clamp(min=0.01)
    mean, std = (torch.tensor(model.cfg[key]).view(1, 3, 1, 1) for key in ("mean", "std"))
    input_tensor = (canvases - mean) / std
    if torch.cuda.is_available():
        model.cuda()
        input_tensor = input_tensor.cuda()
    with torch.no_grad():
        out = model(input_tensor, return_model_output=True, return_preds=True)
    assert set(out) == {"out_map", "preds"}
    # The splitter's separator logits on its row and column positions (one every 2 pixels), and the column counts
    assert out["out_map"]["rows"].shape == out["out_map"]["cols"].shape == (batch_size, size // 2)
    assert out["out_map"]["counts"].shape == (batch_size, 64)
    assert all(t.dtype == torch.float32 for t in out["out_map"].values())
    expected_shape = (4,) if assume_straight_pages else (4, 2)
    assert len(out["preds"]) == batch_size
    for pred, (h, w) in zip(out["preds"], shapes):
        assert set(pred) == {"polygons", "scores", "logical"}
        assert len(pred["polygons"]) == len(pred["scores"]) == len(pred["logical"]) > 0
        assert pred["polygons"].shape[1:] == expected_shape
        assert pred["logical"].shape[1] == 4
        assert np.all(pred["polygons"] >= 0) and np.all(pred["scores"] >= 0) and np.all(pred["scores"] <= 1)
        # The cells stay within the picture, whose extent is read from the padding
        xy = pred["polygons"].reshape(-1, 2)
        assert np.all(xy[:, 0] <= w / size + 1e-6) and np.all(xy[:, 1] <= h / size + 1e-6)
        # The cells tile the grid: every place belongs to exactly one cell
        n_rows, n_cols = pred["logical"][:, 3].max() + 1, pred["logical"][:, 1].max() + 1
        covered = np.zeros((n_rows, n_cols), dtype=np.int64)
        for start_col, end_col, start_row, end_row in pred["logical"]:
            covered[start_row : end_row + 1, start_col : end_col + 1] += 1
        assert np.all(covered == 1)
    # Training: one loss for the splitter and the merger, whose gradient reaches the splitter
    model.train()
    target = [
        _grid_target(use_polygons=not assume_straight_pages),
        _grid_target(rows=3, cols=2, use_polygons=not assume_straight_pages),
    ]
    out = model(input_tensor, target, return_preds=True)
    assert set(out) == {"preds", "loss"} and len(out["preds"]) == batch_size
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.splitter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.merger.parameters())
    assert set(model(input_tensor, target)) == {"loss"}
    model.eval()
    # The exportable model returns the splitter's maps and the two neck maps the merger reads
    model.exportable = True
    with torch.no_grad():
        exported = model(input_tensor)
    assert list(exported) == ["rows", "cols", "counts", "f0", "f1"]
    assert exported["f0"].shape == (batch_size, 96, size // 4, size // 4)
    assert exported["f1"].shape == (batch_size, 96, size // 8, size // 8)
    assert hasattr(model, "from_pretrained")


@pytest.mark.parametrize("input_shape", [(3, 384, 384), (3, 512, 768), (3, 768, 512)])
def test_lynxtsr_canvas_size(input_shape):
    # The released weights load on another canvas: the splitter scores one position every 2 pixels along each axis
    model = table_structure.lynxtsr(pretrained=True, input_shape=input_shape).eval()
    assert model.cfg["input_shape"] == input_shape and model.canvas_size == input_shape[1:]
    h, w = input_shape[1:]
    # A picture at the top left of the canvas, covering 3 / 4 of each axis
    canvases = torch.zeros((2, *input_shape))
    canvases[:, :, : 3 * h // 4, : 3 * w // 4] = torch.rand((2, 3, 3 * h // 4, 3 * w // 4)).clamp(min=0.01)
    mean, std = (torch.tensor(model.cfg[key]).view(1, 3, 1, 1) for key in ("mean", "std"))
    input_tensor = (canvases - mean) / std
    with torch.no_grad():
        out = model(input_tensor, return_model_output=True, return_preds=True)
    assert out["out_map"]["rows"].shape == (2, h // 2) and out["out_map"]["cols"].shape == (2, w // 2)
    for pred in out["preds"]:
        assert len(pred["polygons"]) > 0
        # Relative to the canvas: the cells stay within the picture
        assert np.all(pred["polygons"] >= 0) and np.all(pred["polygons"] <= 0.75 + 1e-6)
    model.train()
    out = model(input_tensor, [_grid_target(use_polygons=False), _grid_target(rows=3, cols=2, use_polygons=False)])
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    # The predictor resizes to the canvas
    predictor = table_structure.zoo.table_predictor(model.eval())
    assert tuple(predictor.pre_processor.resize.size) == (h, w)


def test_lynxtsr_large_grids_and_empty_tables():
    model = table_structure.lynxtsr(pretrained=False, input_shape=(3, 256, 256)).eval()
    input_tensor = torch.rand((2, 3, 256, 256))
    # A grid with more cells than the merger reads: every place is its own cell, with a score of 1, and the merger
    # leaves it out of the loss
    model.merger.max_rows = 0
    with torch.no_grad():
        preds = model(input_tensor, return_preds=True)["preds"]
    assert all(len(pred["scores"]) and np.all(pred["scores"] == 1) for pred in preds)
    model.train()
    assert torch.isfinite(model(input_tensor, [_grid_target(), _grid_target()])["loss"])
    # Tables without any cell give the merger nothing to learn
    model.merger.max_rows = 64
    empty = {"cells": np.zeros((0, 4), dtype=np.float32), "logic": np.zeros((0, 4), dtype=np.int64)}
    assert torch.isfinite(model(input_tensor, [empty, empty])["loss"])


def test_lynxtsr_helpers():
    from doctr.models.table_structure.lynxtsr.pytorch import _fit, _focal_binary

    # A profile covering fewer positions than the canvas is padded with zeros
    profile = torch.ones((1, 2, 3))
    out = _fit(profile, 32, 50)
    assert out.shape == (1, 2, 50) and out[..., :48].eq(1).all() and out[..., 48:].eq(0).all()
    # Without any labelled entry, the binary focal loss is 0 and still has a gradient path
    logits = torch.zeros(4, requires_grad=True)
    loss = _focal_binary(logits, torch.full((4,), -1))
    assert loss.item() == 0 and loss.requires_grad


def test_table_predictor_unknown_arch():
    with pytest.raises(ValueError, match="unknown architecture"):
        table_structure.zoo.table_predictor("unknown_arch", pretrained=False)
    with pytest.raises(ValueError, match="unknown architecture"):
        table_structure.zoo.table_predictor(torch.nn.Identity(), pretrained=False)


@pytest.mark.parametrize("input_shape", [(3, 487, 488), (3, 32, 32), (488, 488)])
def test_lynxtsr_invalid_canvas_size(input_shape):
    with pytest.raises(ValueError, match="even canvas"):
        table_structure.lynxtsr(pretrained=False, input_shape=input_shape)


def test_lynxtsr_predictor_resize():
    # LynxTSR uses docTR's Resize with the table at the top left of the canvas, whatever padding the caller asks for
    predictor = table_structure.zoo.table_predictor(
        "lynxtsr", pretrained=False, preserve_aspect_ratio=False, symmetric_pad=True
    )
    resize = predictor.pre_processor.resize
    assert type(resize) is Resize and tuple(resize.size) == tuple(predictor.model.cfg["input_shape"][1:])
    assert resize.preserve_aspect_ratio and not resize.symmetric_pad
    # The other architectures keep the caller's padding
    resize = table_structure.zoo.table_predictor("tablecenternet", pretrained=False).pre_processor.resize
    assert resize.symmetric_pad


@pytest.mark.parametrize("assume_straight_pages", [True, False])
@pytest.mark.parametrize(
    "arch_name",
    [
        "tablecenternet",
        "lynxtsr",
    ],
)
@pytest.mark.parametrize("input_shape", [(512, 512), (768, 384), (300, 900)])  # square, portrait, landscape
def test_table_structure_zoo(arch_name, assume_straight_pages, input_shape, mock_table_image, resized_batch):
    predictor = table_structure.zoo.table_predictor(
        arch_name,
        pretrained=True,
        assume_straight_pages=assume_straight_pages,
    )
    predictor.model = predictor.model.eval()
    # object check
    assert isinstance(predictor, TablePredictor)
    input_tensor = resized_batch(mock_table_image, input_shape)
    if torch.cuda.is_available():
        predictor.model.cuda()

    with torch.no_grad():
        out = predictor(input_tensor)
        list_out = predictor(list(input_tensor))
    assert isinstance(out, list) and len(out) == 2
    assert all(isinstance(page, dict) for page in out)
    assert all({"cells", "num_rows", "num_cols"} <= set(page) for page in out)
    expected_shape = (4,) if assume_straight_pages else (4, 2)
    for page in out:
        assert all(np.asarray(cell["geometry"]).shape == expected_shape for cell in page["cells"])
        assert all({"score", "row_start", "row_end", "col_start", "col_end"} <= set(cell) for cell in page["cells"])
        assert all(0 <= cell["score"] <= 1 for cell in page["cells"])

    # The tables of an array give the same predictions as the same tables passed as a list, whatever their aspect
    # ratio: both are padded alike, and the predictor removes this padding from the cells (tolerance for
    # non-deterministic GPU kernels)
    assert all(len(page["cells"]) > 0 for page in out)
    for page, list_page in zip(out, list_out):
        assert (page["num_rows"], page["num_cols"]) == (list_page["num_rows"], list_page["num_cols"])
        assert len(page["cells"]) == len(list_page["cells"])
        for cell, list_cell in zip(page["cells"], list_page["cells"]):
            np.testing.assert_allclose(cell["geometry"], list_cell["geometry"], atol=1e-5)


@pytest.mark.parametrize("arch_name", ["tablecenternet", "lynxtsr"])
def test_table_predictor_regions(arch_name, monkeypatch):
    predictor = table_structure.zoo.table_predictor(arch_name, pretrained=False)
    crops = []

    def fake_forward(images, **kwargs):
        # A fixed grid (crop-relative cells) for every crop: 2 cells, and 1 of the context margin, above the region
        crops.extend(images)
        h, w = images[0].shape[:2]
        pad = 20  # the context margin of a region smaller than 2000 px

        def cell(x0, y0, x1, y1, r, c):
            box = [(pad + x0) / w, (pad + y0) / h, (pad + x1) / w, (pad + y1) / h]
            return {"geometry": box, "score": 0.9, "row_start": r, "row_end": r, "col_start": c, "col_end": c}

        cells = [cell(0, 0, 100, 30, 1, 0), cell(100, 0, 200, 30, 1, 1), cell(0, -18, 200, -4, 0, 0)]
        return [{"cells": cells, "num_rows": 2, "num_cols": 2} for _ in images]

    monkeypatch.setattr(predictor, "forward", fake_forward)
    page = np.full((400, 600, 3), 255, dtype=np.uint8)
    x0, y0, x1 = 0.1, 0.25, 0.1 + 200 / 600  # a 200 x 50 px table region, its cells cover its top 30 px
    regions = [{"class_names": ["Text", "Table"], "boxes": np.array([[0, 0, 0.1, 0.1], [x0, y0, x1, 0.375]])}, None]
    # Words in each cell, one in the region below the cells, and one outside of the region
    words = np.array([
        [0.12, 0.27, 0.15, 0.29],
        [0.30, 0.27, 0.33, 0.29],
        [0.12, 0.345, 0.15, 0.365],
        [0.12, 0.80, 0.15, 0.82],
    ])
    tables = predictor.predict_regions([page, page], regions, [words, words[:0]])
    # Only the table region is cropped, with a context margin
    assert len(crops) == 1 and crops[0].shape[:2] == (90, 240)
    assert len(tables) == 2 and len(tables[0]) == 1 and tables[1] == []
    table = tables[0][0]
    # The cell of the context margin is dropped, the word below the cells makes a new row
    assert (table["num_rows"], table["num_cols"]) == (2, 2)
    cells = sorted(table["cells"], key=lambda c: (c["row_start"], c["col_start"]))
    assert [(c["row_start"], c["col_start"], c["words"], c["score"]) for c in cells] == [
        (0, 0, [0], 0.9),
        (0, 1, [1], 0.9),
        (1, 0, [2], None),
    ]
    # The cells are mapped back to page-relative coordinates
    expected = [[x0, y0], [x0 + 100 / 600, y0], [x0 + 100 / 600, 0.325], [x0, 0.325]]
    np.testing.assert_allclose(cells[0]["geometry"], expected, atol=1e-5)
    # Without words, the cells are empty
    tables = predictor.predict_regions([page], regions[:1])
    assert all(cell["words"] == [] for cell in tables[0][0]["cells"])


def test_lynxtsr_predict_regions(mock_table_image):
    # The page mode with the model itself: the table region is cropped, read, and the page's words go into its cells
    predictor = table_structure.zoo.table_predictor("lynxtsr", pretrained=True)
    assert not predictor.pre_processor.resize.symmetric_pad
    page = read_img_as_numpy(mock_table_image)
    regions = [{"class_names": ["Table"], "boxes": np.array([[0.02, 0.02, 0.98, 0.98]])}]
    words = np.array([[0.1, 0.1, 0.2, 0.15], [0.6, 0.7, 0.7, 0.75]])
    tables = predictor.predict_regions([page], regions, [words])
    assert len(tables) == 1 and len(tables[0]) == 1
    table = tables[0][0]
    assert table["num_rows"] >= 1 and table["num_cols"] >= 1 and len(table["cells"]) > 0
    assert all("words" in cell for cell in table["cells"])
    assert sorted(w for cell in table["cells"] for w in cell["words"]) == [0, 1]


@pytest.mark.parametrize("arch_name", ["tablecenternet", "lynxtsr"])
@pytest.mark.parametrize("pretrained_backbone", [True, False])
def test_table_predictor_pretrained_backbone(arch_name, pretrained_backbone, monkeypatch):
    backbones = {"tablecenternet": "starnet", "lynxtsr": "pplcnet"}
    module = importlib.import_module(f"doctr.models.classification.{backbones[arch_name]}.pytorch")
    loaded = []
    monkeypatch.setattr(module, "load_pretrained_params", lambda *args, **kwargs: loaded.append(args[1]))

    table_predictor(arch_name, pretrained=False, pretrained_backbone=pretrained_backbone)
    assert bool(loaded) == pretrained_backbone

    loaded.clear()
    # Model instances for the detection and recognition models, so that only the table backbone is at play
    ocr_predictor(
        detection.db_mobilenet_v3_large(pretrained=False, pretrained_backbone=False),
        recognition.crnn_mobilenet_v3_small(pretrained=False, pretrained_backbone=False),
        pretrained_backbone=pretrained_backbone,
        detect_tables=True,
        table_arch=arch_name,
    )
    assert bool(loaded) == pretrained_backbone
