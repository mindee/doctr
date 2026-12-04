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
