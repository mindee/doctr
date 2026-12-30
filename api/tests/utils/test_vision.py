from app.schemas import DetectionIn, KIEIn, OCRIn, RecognitionIn
from app.vision import init_predictor
from doctr.models.builder import DocumentBuilder
from doctr.models.detection import db_resnet50
from doctr.models.detection.predictor import DetectionPredictor
from doctr.models.kie_predictor import KIEPredictor
from doctr.models.predictor import OCRPredictor
from doctr.models.recognition.predictor import RecognitionPredictor


def _thresholds(det_model):
    return det_model.postprocessor.bin_thresh, det_model.postprocessor.box_thresh


def test_vision():
    # Without any parameter, the predictors keep the defaults of the library
    default_thresholds = _thresholds(db_resnet50(pretrained=False, pretrained_backbone=False))

    predictor = init_predictor(OCRIn())
    assert isinstance(predictor, OCRPredictor)
    assert _thresholds(predictor.det_predictor.model) == default_thresholds
    assert predictor.doc_builder.paragraph_break == DocumentBuilder().paragraph_break

    predictor = init_predictor(DetectionIn())
    assert isinstance(predictor, DetectionPredictor)
    assert _thresholds(predictor.model) == default_thresholds

    assert isinstance(init_predictor(RecognitionIn()), RecognitionPredictor)

    predictor = init_predictor(KIEIn())
    assert isinstance(predictor, KIEPredictor)
    assert _thresholds(predictor.det_predictor.model) == default_thresholds


def test_vision_thresholds():
    predictor = init_predictor(DetectionIn(bin_thresh=0.6, box_thresh=0.0))
    assert _thresholds(predictor.model) == (0.6, 0.0)
