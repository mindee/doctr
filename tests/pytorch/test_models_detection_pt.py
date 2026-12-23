import math

import numpy as np
import pytest
import torch

from doctr.file_utils import CLASS_NAME
from doctr.models import detection
from doctr.models.detection._utils import dilate, erode
from doctr.models.detection.fast.pytorch import reparameterize
from doctr.models.detection.predictor import DetectionPredictor


@pytest.mark.parametrize("train_mode", [True, False])
@pytest.mark.parametrize(
    "arch_name, input_shape, output_size, out_prob",
    [
        ["db_resnet34", (3, 512, 512), (1, 512, 512), True],
        ["db_resnet50", (3, 512, 512), (1, 512, 512), True],
        ["db_mobilenet_v3_large", (3, 512, 512), (1, 512, 512), True],
        ["linknet_resnet18", (3, 512, 512), (1, 512, 512), True],
        ["linknet_resnet34", (3, 512, 512), (1, 512, 512), True],
        ["linknet_resnet50", (3, 512, 512), (1, 512, 512), True],
        ["fast_tiny", (3, 512, 512), (1, 512, 512), True],
        ["fast_tiny_rep", (3, 512, 512), (1, 512, 512), True],  # Reparameterized model
        ["fast_small", (3, 512, 512), (1, 512, 512), True],
        ["fast_base", (3, 512, 512), (1, 512, 512), True],
    ],
)
def test_detection_models(arch_name, input_shape, output_size, out_prob, train_mode):
    batch_size = 2
    if arch_name == "fast_tiny_rep":
        model = reparameterize(detection.fast_tiny(pretrained=True).eval())
        train_mode = False  # Reparameterized model is not trainable
    else:
        model = detection.__dict__[arch_name](pretrained=True)
        model = model.train() if train_mode else model.eval()
    assert isinstance(model, torch.nn.Module)
    input_tensor = torch.rand((batch_size, *input_shape))
    target = [
        {CLASS_NAME: np.array([[0.5, 0.5, 1, 1], [0.5, 0.5, 0.8, 0.8]], dtype=np.float32)},
        {CLASS_NAME: np.array([[0.5, 0.5, 1, 1], [0.5, 0.5, 0.8, 0.9]], dtype=np.float32)},
    ]
    if torch.cuda.is_available():
        model.cuda()
        input_tensor = input_tensor.cuda()
    out = model(input_tensor, target, return_model_output=True, return_preds=not train_mode)
    assert isinstance(out, dict)
    assert len(out) == 3 if not train_mode else len(out) == 2
    # Check proba map
    assert out["out_map"].shape == (batch_size, *output_size)
    assert out["out_map"].dtype == torch.float32
    if out_prob:
        assert torch.all((out["out_map"] >= 0) & (out["out_map"] <= 1))
    # Check boxes
    if not train_mode:
        for boxes_dict in out["preds"]:
            for boxes in boxes_dict.values():
                assert boxes.shape[1] == 5
                assert np.all(boxes[:, :2] < boxes[:, 2:4])
                assert np.all(boxes[:, :4] >= 0) and np.all(boxes[:, :4] <= 1)
    # Check loss
    assert isinstance(out["loss"], torch.Tensor)
    # Check the rotated case (same targets)
    target = [
        {
            CLASS_NAME: np.array(
                [[[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 1]], [[0.5, 0.5], [0.8, 0.5], [0.8, 0.8], [0.5, 0.8]]],
                dtype=np.float32,
            )
        },
        {
            CLASS_NAME: np.array(
                [[[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 1]], [[0.5, 0.5], [0.8, 0.5], [0.8, 0.9], [0.5, 0.9]]],
                dtype=np.float32,
            )
        },
    ]
    loss = model(input_tensor, target)["loss"]
    assert isinstance(loss, torch.Tensor) and ((loss - out["loss"]).abs() / loss).item() < 1
    # Check from pretrained is a class method
    assert hasattr(model, "from_pretrained")


@pytest.mark.parametrize(
    "arch_name",
    [
        "db_resnet34",
        "db_resnet50",
        "db_mobilenet_v3_large",
        "linknet_resnet18",
        "fast_tiny",
    ],
)
@pytest.mark.parametrize("input_shape", [(1024, 1024), (1024, 724), (724, 1024)])  # square, portrait, landscape
def test_detection_zoo(arch_name, input_shape, mock_payslip, resized_batch):
    # Model
    predictor = detection.zoo.detection_predictor(arch_name, pretrained=True)
    predictor.model.eval()
    # object check
    assert isinstance(predictor, DetectionPredictor)
    input_tensor = resized_batch(mock_payslip, input_shape)
    if torch.cuda.is_available():
        predictor.model.cuda()

    with torch.no_grad():
        out, seg_maps = predictor(input_tensor, return_maps=True)
        list_out, list_seg_maps = predictor(list(input_tensor), return_maps=True)
    assert all(isinstance(boxes, dict) for boxes in out)
    assert all(isinstance(boxes[CLASS_NAME], np.ndarray) and boxes[CLASS_NAME].shape[1] == 5 for boxes in out)
    assert all(isinstance(seg_map, np.ndarray) for seg_map in seg_maps)
    assert all(seg_map.shape[:2] == (1024, 1024) for seg_map in seg_maps)
    # check that all values in the seg_maps are between 0 and 1
    assert all((seg_map >= 0).all() and (seg_map <= 1).all() for seg_map in seg_maps)
    # The pages of an array give the same predictions as the same pages passed as a list, whatever their aspect ratio:
    # both are padded alike, and the predictor removes this padding from the boxes (tolerance for non-deterministic
    # GPU kernels)
    assert all(len(boxes[CLASS_NAME]) > 0 for boxes in out)
    for boxes, list_boxes, seg_map, list_seg_map in zip(out, list_out, seg_maps, list_seg_maps):
        np.testing.assert_allclose(boxes[CLASS_NAME], list_boxes[CLASS_NAME], atol=1e-5)
        np.testing.assert_allclose(seg_map, list_seg_map, atol=1e-5)


@pytest.mark.parametrize("arch", ["fast_tiny", "db_resnet34", "linknet_resnet18"])
@torch.inference_mode()
def test_detector_probability_map(arch):
    model = detection.__dict__[arch](pretrained=False, pretrained_backbone=False).eval()
    batch = torch.rand(2, 3, 64, 96)
    expected = model(batch, return_model_output=True)["out_map"]
    model.exportable = True
    logits = model(batch)["logits"]
    reference = torch.sigmoid(model.pooling(logits) if arch == "fast_tiny" else logits)
    torch.testing.assert_close(expected, reference, rtol=0, atol=0)
    torch.testing.assert_close(model._compute_probability_map(logits), reference, rtol=0, atol=0)


def test_fast_reparameterization():
    dummy_input = torch.rand((1, 3, 1024, 1024), dtype=torch.float32)
    base_model = detection.fast_tiny(pretrained=True, exportable=True).eval()
    base_model_params = sum(p.numel() for p in base_model.parameters())
    assert math.isclose(base_model_params, 13535296)  # base model params
    base_out = base_model(dummy_input)["logits"]
    rep_model = reparameterize(base_model)
    rep_model_params = sum(p.numel() for p in rep_model.parameters())
    assert math.isclose(rep_model_params, 8521920)  # reparameterized model params
    rep_out = rep_model(dummy_input)["logits"]
    diff = base_out - rep_out
    assert diff.mean() < 5e-2


def test_erode():
    x = torch.zeros((1, 1, 3, 3))
    x[..., 1, 1] = 1
    expected = torch.zeros((1, 1, 3, 3))
    out = erode(x, 3)
    assert torch.equal(out, expected)


def test_dilate():
    x = torch.zeros((1, 1, 3, 3))
    x[..., 1, 1] = 1
    expected = torch.ones((1, 1, 3, 3))
    out = dilate(x, 3)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("arch_name", ["db_mobilenet_v3_large", "fast_tiny", "linknet_resnet18"])
@pytest.mark.parametrize("mask_empty_classes", [False, True])
def test_detection_multiclass_empty_class_target(arch_name, mask_empty_classes):
    class_names = ["cuenta", "fecha", "valor"]
    model = detection.__dict__[arch_name](
        pretrained=False, pretrained_backbone=False, class_names=class_names, mask_empty_classes=mask_empty_classes
    ).train()
    assert model.mask_empty_classes is mask_empty_classes
    box = np.array([[0.1, 0.1, 0.5, 0.3]], dtype=np.float32)
    empty = np.zeros((0, 4), dtype=np.float32)
    target = [
        {"cuenta": box, "fecha": empty, "valor": box},
        {"cuenta": empty, "fecha": empty, "valor": empty},  # image without any box
    ]

    built = model.build_target(target, (len(class_names), 128, 128))
    seg_target, seg_mask = built[0], built[1]
    assert seg_target.shape == seg_mask.shape == (2, 3, 128, 128)
    # Channels with boxes are supervised and contain positives
    assert seg_mask[0, 0].all() and seg_target[0, 0].any()
    # Channels without boxes: supervised as background by default, ignored with mask_empty_classes
    assert not seg_target[0, 1].any() and not seg_target[1].any()
    assert bool(seg_mask[0, 1].any()) == (not mask_empty_classes)
    assert bool(seg_mask[1].any()) == (not mask_empty_classes)

    out = model(torch.rand((2, 3, 128, 128)), target)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # A batch made only of empty images must not crash, whatever the masking mode
    out = model(torch.rand((1, 3, 128, 128)), [target[1]])
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


@pytest.mark.parametrize("arch_name", ["db_mobilenet_v3_large", "fast_tiny", "linknet_resnet18"])
def test_detection_multiclass_target_channels_by_name(arch_name):
    # Channels follow the model's class names, not the order of the target dict; wrong keys are rejected
    model = detection.__dict__[arch_name](pretrained=False, pretrained_backbone=False, class_names=["a", "b"])
    box_a = np.array([[0.1, 0.1, 0.4, 0.3]], dtype=np.float32)
    box_b = np.array([[0.6, 0.6, 0.9, 0.9]], dtype=np.float32)
    seg_target = model.build_target([{"b": box_b, "a": box_a}], (2, 64, 64))[0]
    assert seg_target[0, 0, 5:20, 5:26].any() and not seg_target[0, 0, 40:, 40:].any()  # channel 0 = "a"
    assert seg_target[0, 1, 40:, 40:].any() and not seg_target[0, 1, 5:20, 5:26].any()  # channel 1 = "b"
    with pytest.raises(ValueError, match="unknown"):
        model.build_target([{"a": box_a, "b": box_b, "c": box_a}], (2, 64, 64))
    with pytest.raises(ValueError, match="missing"):
        model.build_target([{"a": box_a}], (2, 64, 64))
