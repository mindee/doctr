import numpy as np
import pytest
import torch
from torchvision.models._utils import IntermediateLayerGetter

from doctr.models import recognition
from doctr.models.preprocessor import PreProcessor
from doctr.models.recognition.crnn.pytorch import CTCPostProcessor
from doctr.models.recognition.master.pytorch import MASTERPostProcessor
from doctr.models.recognition.parseq.pytorch import PARSeqPostProcessor
from doctr.models.recognition.predictor import RecognitionPredictor
from doctr.models.recognition.predictor._utils import split_crops
from doctr.models.recognition.sar.pytorch import SARPostProcessor
from doctr.models.recognition.viptr.pytorch import VIPTRPostProcessor
from doctr.models.recognition.vitstr.pytorch import ViTSTRPostProcessor


@pytest.mark.parametrize("train_mode", [True, False])
@pytest.mark.parametrize(
    "arch_name, input_shape",
    [
        ["crnn_vgg16_bn", (3, 32, 128)],
        ["crnn_mobilenet_v3_small", (3, 32, 128)],
        ["crnn_mobilenet_v3_large", (3, 32, 128)],
        ["sar_resnet31", (3, 32, 128)],
        ["master", (3, 32, 128)],
        ["vitstr_small", (3, 32, 128)],
        ["vitstr_base", (3, 32, 128)],
        ["parseq", (3, 32, 128)],
        ["viptr_tiny", (3, 32, 128)],
    ],
)
def test_recognition_models(arch_name, input_shape, train_mode, mock_vocab):
    batch_size = 4
    model = recognition.__dict__[arch_name](vocab=mock_vocab, pretrained=True, input_shape=input_shape)
    model = model.train() if train_mode else model.eval()
    assert isinstance(model, torch.nn.Module)
    # A backbone layer shared with an earlier one is dropped by IntermediateLayerGetter: no layer index may be missing
    if isinstance(model.feat_extractor, IntermediateLayerGetter):
        assert list(model.feat_extractor) == [str(idx) for idx in range(len(model.feat_extractor))]
    input_tensor = torch.rand((batch_size, *input_shape))
    target = ["i", "am", "a", "jedi"]

    if torch.cuda.is_available():
        model.cuda()
        input_tensor = input_tensor.cuda()
    out = model(input_tensor, target, return_model_output=True, return_preds=not train_mode)
    assert isinstance(out, dict)
    assert len(out) == 3 if not train_mode else len(out) == 2
    if not train_mode:
        assert isinstance(out["preds"], list)
        assert len(out["preds"]) == batch_size
        assert all(isinstance(word, str) and isinstance(conf, float) and 0 <= conf <= 1 for word, conf in out["preds"])
    assert isinstance(out["out_map"], torch.Tensor)
    assert out["out_map"].dtype == torch.float32
    assert isinstance(out["loss"], torch.Tensor)
    # test model in train mode needs targets
    with pytest.raises(ValueError):
        model.train()
        model(input_tensor, None)
    # Check from pretrained is a class method
    assert hasattr(model, "from_pretrained")


@pytest.mark.parametrize("arch_name", ["crnn_mobilenet_v3_small", "vitstr_small", "master", "parseq"])
@pytest.mark.parametrize(
    "vocab, label, length",
    [
        ["cafe\u0301\u00e9", "cafe\u0301", 5],  # in the vocab: encoded as it is
        ["caf\u00e9", "cafe\u0301", 4],  # NFC composes the accent
        ["\u0915\u093c\u0932\u092e", "\u0958\u0932\u092e", 4],  # NFC decomposes the nukta letter
    ],
)
def test_recognition_target_lengths(arch_name, vocab, label, length):
    model = recognition.__dict__[arch_name](pretrained=False, pretrained_backbone=False, vocab=vocab)
    encoded, seq_len = model.build_target([label, vocab[0]])
    assert seq_len == [length, 1]
    # The lengths are the number of characters in the encoded labels
    assert (encoded < len(vocab)).sum(axis=1).tolist() == seq_len


@pytest.mark.parametrize(
    "post_processor, input_shape",
    [
        [CTCPostProcessor, [2, 119, 30]],
        [SARPostProcessor, [2, 119, 30]],
        [ViTSTRPostProcessor, [2, 119, 30]],
        [MASTERPostProcessor, [2, 119, 30]],
        [PARSeqPostProcessor, [2, 119, 30]],
        [VIPTRPostProcessor, [2, 119, 30]],
    ],
)
def test_reco_postprocessors(post_processor, input_shape, mock_vocab):
    processor = post_processor(mock_vocab)
    decoded = processor(torch.rand(*input_shape))
    assert isinstance(decoded, list)
    assert all(isinstance(word, str) and isinstance(conf, float) and 0 <= conf <= 1 for word, conf in decoded)
    assert len(decoded) == input_shape[0]
    assert all(char in mock_vocab for word, _ in decoded for char in word)
    # Repr
    default = "mean" if post_processor in (ViTSTRPostProcessor, PARSeqPostProcessor) else "min"
    assert repr(processor) == (
        f"{post_processor.__name__}(vocab_size={len(mock_vocab)}, confidence_aggregation={default!r})"
    )
    assert "confidence_aggregation=<lambda>" in repr(post_processor(mock_vocab, confidence_aggregation=lambda p: 1.0))


def _logits(probs: list[list[float]], num_classes: int) -> torch.Tensor:
    probs_ = torch.zeros((1, len(probs), num_classes))
    probs_[0, :, : len(probs[0])] = torch.tensor(probs)
    return probs_.clamp_min(1e-9).log()


@pytest.mark.parametrize(
    "confidence_aggregation, ctc_conf, attention_conf",
    [
        ("mean", 0.75, 0.7),
        ("min", 0.6, 0.5),
        ("geometric_mean", 0.54**0.5, 0.45**0.5),
        (lambda probs: 1.0, 1.0, 1.0),
    ],
)
@pytest.mark.parametrize(
    "post_processor, num_classes",
    [
        [CTCPostProcessor, 4],
        [VIPTRPostProcessor, 4],
        [SARPostProcessor, 4],
        [ViTSTRPostProcessor, 5],
        [MASTERPostProcessor, 6],
        [PARSeqPostProcessor, 6],
    ],
)
def test_reco_postprocessors_confidence_aggregation(
    post_processor, num_classes, confidence_aggregation, ctc_conf, attention_conf
):
    processor = post_processor("abc", confidence_aggregation=confidence_aggregation)
    if post_processor in (CTCPostProcessor, VIPTRPostProcessor):
        # "a a <blank> b b <blank>": a character probability is the highest one within its run, blanks are ignored
        probs = [[0.5, 0.2, 0.1, 0.2], [0.9, 0.05, 0.0, 0.05], [0.1, 0.1, 0.1, 0.7], [0.1, 0.4, 0.2, 0.3]]
        probs += [[0.2, 0.6, 0.1, 0.1], [0.0, 0.0, 0.0, 1.0]]
        word, conf = processor(_logits(probs, num_classes))[0]
        assert (word, conf) == ("ab", pytest.approx(ctc_conf, abs=1e-5))
    else:
        # "a b <eos> a": the probabilities after the <eos> token are ignored
        probs = [[0.9, 0.05, 0.03, 0.02], [0.1, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.7], [0.4, 0.2, 0.2, 0.2]]
        word, conf = processor(_logits(probs, num_classes))[0]
        assert (word, conf) == ("ab", pytest.approx(attention_conf, abs=1e-5))
    # Empty word
    assert processor(_logits([[0.1, 0.1, 0.1, 0.7]] * 3, num_classes)) == [("", 0.0)]
    for invalid in ["average", ["mean"], None]:
        with pytest.raises(ValueError, match="Unknown confidence aggregation"):
            post_processor("abc", confidence_aggregation=invalid)


class _MockRecoModel(torch.nn.Module):
    """Recognition model returning a predefined confidence for each crop it receives"""

    def __init__(self, confidences: list[float], postprocessor=None) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.confidences = confidences
        if postprocessor is not None:
            self.postprocessor = postprocessor

    def forward(self, x: torch.Tensor, return_preds: bool = False, **kwargs):
        return {"preds": [("ab", conf) for conf in self.confidences[: x.shape[0]]]}


@pytest.mark.parametrize(
    "postprocessor",
    [
        # The aggregation of the split parts is independent from the one of the character probabilities
        CTCPostProcessor("abc", confidence_aggregation="max"),
        PARSeqPostProcessor("abc"),
        # A custom model does not have to provide a postprocessor with a confidence aggregation
        None,
    ],
)
def test_recognition_predictor_split_confidence_aggregation(postprocessor):
    confidences = [0.9, 0.2, 0.7, 0.8, 0.6, 0.5]
    predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=32, preserve_aspect_ratio=True),
        _MockRecoModel(confidences, postprocessor),
    )
    # A wide crop split into several parts
    wide_crop = np.zeros((32, 32 * 20, 3), dtype=np.uint8)
    num_parts = len(split_crops([wide_crop], predictor.critical_ar, predictor.target_ar, predictor.overlap_ratio)[0])
    assert 2 <= num_parts <= len(confidences)
    confidences = confidences[:num_parts]

    # The lowest confidence of the parts by default
    assert predictor.split_confidence_aggregation == "min"
    assert predictor([wide_crop])[0][1] == pytest.approx(min(confidences))
    predictor.split_confidence_aggregation = "mean"
    assert predictor([wide_crop])[0][1] == pytest.approx(np.mean(confidences))
    predictor.split_confidence_aggregation = lambda confs: float(confs.max())
    assert predictor([wide_crop])[0][1] == pytest.approx(max(confidences))
    # A crop which is not split keeps the confidence of the model
    assert predictor([np.zeros((32, 128, 3), dtype=np.uint8)]) == [("ab", confidences[0])]
    # An invalid method is rejected at the first call, even without a crop to split
    predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=32, preserve_aspect_ratio=True),
        _MockRecoModel(confidences, postprocessor),
    )
    predictor.split_confidence_aggregation = "average"
    with pytest.raises(ValueError, match="Unknown confidence aggregation"):
        predictor([np.zeros((32, 128, 3), dtype=np.uint8)])


@pytest.mark.parametrize("empty_shape", [(0, 0, 3), (0, 20, 3), (20, 0, 3), (32, 128, 0)])
def test_recognition_predictor_empty_crop(empty_shape):
    predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=32, preserve_aspect_ratio=True),
        _MockRecoModel([0.9, 0.8]),
    )
    crop = np.zeros((32, 128, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match=r"non-empty, got shape \(" + ", ".join(map(str, empty_shape)) + r"\)"):
        predictor([crop, np.zeros(empty_shape, dtype=np.uint8)])
    # The OCR predictor drops empty crops before recognition, so valid crops are unaffected
    assert predictor([crop]) == [("ab", 0.9)]


class _ScriptedRecoModel(torch.nn.Module):
    """Reads the crops as the next `readings`: the parts with a confidence of 0.9, the regions of 0.1"""

    def __init__(self, readings: list[str], max_length: int | None) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.readings = iter(readings)
        self.batch_sizes: list[int] = []
        if max_length is not None:
            self.max_length = max_length

    def forward(self, x: torch.Tensor, return_preds: bool = False, **kwargs):
        self.batch_sizes.append(x.shape[0])
        conf = 0.9 if len(self.batch_sizes) == 1 else 0.1
        return {"preds": [(next(self.readings), conf) for _ in range(x.shape[0])]}


# The parts of a 154 x 14 crop of "WARMUP-0000001": merge_strings adds a zero to the run
_PARTS = ["WARMUP-0", "MUP-00000", "-0000001"]


@pytest.mark.parametrize(
    "width, readings, resolve, max_length, text, batch_sizes",
    [
        (154, [*_PARTS, "MUP-0000001"], True, 32, "WARMUP-0000001", [3, 1]),
        (154, [*_PARTS, "MUP-0000001"], True, None, "WARMUP-0000001", [3, 1]),
        # A region reading of `max_length - 2` chars or more may be cut short
        (154, [*_PARTS, "MUP-0000001"], True, 13, "WARMUP-00000001", [3, 1]),
        (154, [*_PARTS, "MUP-0000001"], True, 14, "WARMUP-0000001", [3, 1]),
        (154, [*_PARTS, "MUP-00000001"], True, 32, "WARMUP-00000001", [3, 1]),
        (154, _PARTS, False, 32, "WARMUP-00000001", [3]),
        (154, ["WARMUP-1", "MUP-1234", "-1234567"], True, 32, "WARMUP-1234567", [3]),
        (98, ["WARMUP-0000001"], True, 32, "WARMUP-0000001", [1]),
    ],
)
def test_recognition_predictor_resolve_ambiguous_overlaps(width, readings, resolve, max_length, text, batch_sizes):
    model = _ScriptedRecoModel(readings, max_length)
    predictor = RecognitionPredictor(
        PreProcessor(output_size=(32, 128), batch_size=32, preserve_aspect_ratio=True),
        model,
        resolve_ambiguous_overlaps=resolve,
    )
    assert predictor([np.zeros((14, width, 3), dtype=np.uint8)]) == [(text, 0.9)]
    assert model.batch_sizes == batch_sizes


@pytest.mark.parametrize(
    "arch_name", ["crnn_mobilenet_v3_small", "sar_resnet31", "master", "vitstr_small", "parseq", "viptr_tiny"]
)
def test_recognition_models_confidence_aggregation(arch_name, mock_vocab):
    model = recognition.__dict__[arch_name](vocab=mock_vocab, pretrained_backbone=False, confidence_aggregation="max")
    assert model.postprocessor.confidence_aggregation == "max"


@pytest.mark.parametrize(
    "input_shape",
    [
        (64, 64),  # square
        (128, 32),  # portrait
        (32, 256),  # landscape
        (32, 1024),  # test case split wide crops
    ],
)
@pytest.mark.parametrize(
    "arch_name",
    [
        "crnn_vgg16_bn",
        "crnn_mobilenet_v3_small",
        "crnn_mobilenet_v3_large",
        "sar_resnet31",
        "master",
        "vitstr_small",
        "vitstr_base",
        "parseq",
        "viptr_tiny",
    ],
)
def test_recognition_zoo(arch_name, input_shape, mock_text_box, resized_batch):
    batch_size = 2
    # Model
    predictor = recognition.zoo.recognition_predictor(arch_name, pretrained=True)
    predictor.model.eval()
    # object check
    assert isinstance(predictor, RecognitionPredictor)

    input_tensor = resized_batch(mock_text_box, input_shape)
    if torch.cuda.is_available():
        predictor.model.cuda()

    with torch.no_grad():
        out = predictor(input_tensor)
        list_out = predictor(list(input_tensor))
    assert isinstance(out, list) and len(out) == batch_size
    assert all(isinstance(word, str) and isinstance(conf, float) for word, conf in out)
    # The crops of an array are read like the same crops passed as a list, whatever their aspect ratio
    assert out == list_out


@pytest.mark.parametrize("arch_name, head", [["master", "linear"], ["parseq", "head"]])
@pytest.mark.parametrize("exportable", [False, True])
def test_autoregressive_decoding_early_stop(arch_name, head, exportable):
    # Decoding stops once every sequence has emitted EOS, except when the model is exportable: tracing would
    # freeze the number of decoding steps to the one the dummy input needed
    model = recognition.__dict__[arch_name](pretrained=False, pretrained_backbone=False, exportable=exportable).eval()
    input_tensor = torch.rand((2, 3, 32, 128))

    def _decoder_calls(eos_bias: float) -> int:
        calls = []
        with torch.no_grad():
            getattr(model, head).bias[model.vocab_size] = eos_bias
        hook = model.decoder.register_forward_hook(lambda *_: calls.append(1))
        try:
            with torch.no_grad():
                model(input_tensor)
        finally:
            hook.remove()
        return len(calls)

    # EOS emitted at the first step vs. never emitted
    early, full = _decoder_calls(1e4), _decoder_calls(-1e4)
    assert early == full if exportable else early < full
