import numpy as np
import pytest

from doctr.contrib import artefacts
from doctr.contrib.base import _BasePredictor
from doctr.io import DocumentFile
from doctr.utils.data import download_from_url


def test_base_predictor():
    # check that we need to provide either a url or a model_path
    with pytest.raises(ValueError):
        _ = _BasePredictor(batch_size=2)

    predictor = _BasePredictor(batch_size=2, url=artefacts.default_cfgs["yolov8_artefact"]["url"])
    # a local model is loaded as it is
    model_path = download_from_url(artefacts.default_cfgs["yolov8_artefact"]["url"], cache_subdir="models")
    local_predictor = _BasePredictor(batch_size=2, model_path=str(model_path))
    assert [i.name for i in local_predictor.session.get_inputs()] == [i.name for i in predictor.session.get_inputs()]
    # check that we need to implement preprocess and postprocess
    with pytest.raises(NotImplementedError):
        predictor.preprocess(np.zeros((10, 10, 3)))
    with pytest.raises(NotImplementedError):
        predictor.postprocess([np.zeros((10, 10, 3))], [[np.zeros((10, 10, 3))]])


def test_artefact_detector_nms():
    detector = artefacts.ArtefactDetector(batch_size=2, conf_threshold=0.5, iou_threshold=0.5)
    # Raw predictions (x, y, w, h, class scores): 2 artefacts next to each other which do not overlap,
    # and a duplicate of the first one
    rows = np.array(
        [
            [320, 320, 40, 40, 0.0, 0.9, 0.0, 0.0],
            [365, 320, 40, 40, 0.0, 0.8, 0.0, 0.0],
            [321, 320, 40, 40, 0.0, 0.7, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    results = detector.postprocess([[rows.T[None]]], [[np.zeros((1024, 1024, 3), dtype=np.uint8)]])
    # Only the duplicate is filtered out
    assert sorted(artefact["box"] for artefact in results[0]) == [[300, 300, 340, 340], [345, 300, 385, 340]]


def test_artefact_detector(mock_artefact_image_stream):
    doc = DocumentFile.from_images([mock_artefact_image_stream])
    detector = artefacts.ArtefactDetector(batch_size=2, conf_threshold=0.5, iou_threshold=0.5)
    results = detector(doc)
    assert isinstance(results, list) and len(results) == 1 and isinstance(results[0], list)
    assert all(isinstance(artefact, dict) for artefact in results[0])
    # check result keys
    assert all(key in results[0][0] for key in ["label", "confidence", "box"])
    assert all(len(artefact["box"]) == 4 for artefact in results[0])
    assert all(isinstance(coord, int) for box in results[0] for coord in box["box"])
    assert all(isinstance(artefact["confidence"], float) for artefact in results[0])
    assert all(isinstance(artefact["label"], str) for artefact in results[0])
    # check results for the mock image are 9 artefacts
    assert len(results[0]) == 9
    # test visualization non-blocking for tests
    detector.show(block=False)


def test_artefact_detector_batch_scale(mock_artefact_image_stream):
    # The boxes of each page of a batch are scaled to the size of that page, not to the one of the first page
    detector = artefacts.ArtefactDetector(batch_size=2, conf_threshold=0.5, iou_threshold=0.5)
    # The same raw prediction for 2 pages: a box in the middle of the model input (x, y, w, h, class scores),
    # and one below the confidence threshold
    rows = np.array(
        [[512, 512, 256, 256, 0.0, 0.9, 0.0, 0.0], [100, 100, 50, 50, 0.1, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    pages = [np.zeros((1024, 2048, 3), dtype=np.uint8), np.zeros((512, 256, 3), dtype=np.uint8)]
    results = detector.postprocess([[np.stack([rows.T, rows.T])]], [pages])
    assert [[artefact["label"] for artefact in page_results] for page_results in results] == [["qr_code"], ["qr_code"]]
    assert results[0][0]["box"] == [768, 384, 1280, 640]
    assert results[1][0]["box"] == [96, 192, 160, 320]

    # A page and the same page at half its size: the small one gives the same result as on its own
    page = DocumentFile.from_images([mock_artefact_image_stream])[0]
    small_page = np.ascontiguousarray(page[::2, ::2])
    results = detector([page, small_page])
    assert len(results[1]) > 0
    assert results[1] == detector([small_page])[0]
