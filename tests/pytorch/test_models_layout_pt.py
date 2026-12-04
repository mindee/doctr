import numpy as np
import pytest
import torch

from doctr.models import layout
from doctr.models.layout.predictor import LayoutPredictor


@pytest.mark.parametrize("train_mode", [True, False])
@pytest.mark.parametrize("use_polygons", [True, False])
@pytest.mark.parametrize(
    "arch_name, input_shape",
    [
        ["lw_detr_s", (3, 512, 512)],
        ["lw_detr_m", (3, 1024, 1024)],
    ],
)
def test_layout_models(arch_name, input_shape, train_mode, use_polygons):
    batch_size = 2
    model = layout.__dict__[arch_name](pretrained=True)
    model = model.train() if train_mode else model.eval()
    assert isinstance(model, torch.nn.Module)
    input_tensor = torch.rand((batch_size, *input_shape))
    input_masks = torch.ones((batch_size, input_shape[1], input_shape[2]), dtype=torch.bool)

    class_names = model.class_names

    target = []
    for _ in range(batch_size):
        sample_target = {}
        num_boxes = 5
        for _ in range(num_boxes):
            cls_name = np.random.choice(class_names)
            x1, y1 = torch.rand(2) * 0.8
            if use_polygons:
                w, h = 0.1, 0.1

                box = np.array(
                    [
                        [x1, y1],
                        [x1 + w, y1],
                        [x1 + w, y1 + h],
                        [x1, y1 + h],
                    ],
                    dtype=np.float32,
                )  # (4,2)
            else:
                x2, y2 = x1 + 0.1, y1 + 0.1
                box = np.array([x1, y1, x2, y2], dtype=np.float32)  # (4,)
            sample_target.setdefault(cls_name, [])
            sample_target[cls_name].append(box)
        target.append(sample_target)

    if torch.cuda.is_available():
        model.cuda()
        input_tensor = input_tensor.cuda()
        input_masks = input_masks.cuda()
    out = model(input_tensor, input_masks, target, return_model_output=True, return_preds=not train_mode)
    assert isinstance(out, dict)
    assert len(out) == 3 if not train_mode else len(out) == 2
    # Check logits
    assert "logits" in out
    assert isinstance(out["logits"], torch.Tensor)

    # Check Preds
    if not train_mode:
        for results in out["preds"]:
            assert isinstance(results, tuple) and len(results) == 3
            assert isinstance(results[0], list) and all(isinstance(idxs, int) for idxs in results[0])
            assert isinstance(results[1], np.ndarray) and results[1].shape == (len(results[0]), 4)
            assert isinstance(results[2], list) and all(isinstance(scores, float) for scores in results[2])
            # Check class idxs are in the model's num_classes
            assert all(0 <= idx < model.num_classes for idx in results[0])
            # Check scores are between 0 and 1
            assert all(0 <= score <= 1 for score in results[2])
            # Check that the number of boxes, labels and scores are the same
            assert len(results[0]) == len(results[1]) == len(results[2])
            # Check that boxes are in the range [0, 1]
            assert all((box >= 0).all() and (box <= 1).all() for box in results[1])
    # Check loss
    assert isinstance(out["loss"], torch.Tensor)
    assert hasattr(model, "from_pretrained")


@pytest.mark.parametrize(
    "arch_name",
    [
        "lw_detr_s",
        "lw_detr_m",
    ],
)
@pytest.mark.parametrize("input_shape", [(1024, 1024), (1024, 724), (724, 1024)])  # square, portrait, landscape
def test_layout_zoo(arch_name, input_shape, mock_payslip, resized_batch):
    # Model
    predictor = layout.zoo.layout_predictor(arch_name, pretrained=True)
    predictor.model.eval()
    # object check
    assert isinstance(predictor, LayoutPredictor)
    input_tensor = resized_batch(mock_payslip, input_shape)
    if torch.cuda.is_available():
        predictor.model.cuda()

    with torch.no_grad():
        out = predictor(input_tensor)
        list_out = predictor(list(input_tensor))
    assert isinstance(out, list) and len(out) == 2
    assert all(isinstance(sample, dict) for sample in out)
    assert all("class_names" in sample and "boxes" in sample and "scores" in sample for sample in out)
    assert all(isinstance(sample["class_names"], list) for sample in out)
    assert all(isinstance(sample["boxes"], np.ndarray) for sample in out)
    assert all(isinstance(sample["scores"], list) for sample in out)
    assert all(sample["boxes"].shape[1] == 4 for sample in out)
    assert all(len(sample["class_names"]) == len(sample["scores"]) == sample["boxes"].shape[0] for sample in out)
    assert all(all(isinstance(score, float) and 0 <= score <= 1 for score in sample["scores"]) for sample in out)
    # The pages of an array give the same predictions as the same pages passed as a list, whatever their aspect ratio:
    # both are padded alike, and the predictor removes this padding from the boxes (tolerance for non-deterministic
    # GPU kernels)
    assert all(len(sample["boxes"]) > 0 for sample in out)
    for sample, list_sample in zip(out, list_out):
        assert sample["class_names"] == list_sample["class_names"]
        np.testing.assert_allclose(sample["boxes"], list_sample["boxes"], atol=1e-5)
        np.testing.assert_allclose(sample["scores"], list_sample["scores"], atol=1e-5)


def test_lw_detr_batched_loss_matches_per_set():
    # The batched loss over S prediction sets must equal the sum of the per-set losses (up to float ordering)
    torch.manual_seed(0)
    np.random.seed(0)
    model = layout.lw_detr_s(pretrained=False, class_names=["a", "b", "c"]).train()
    n_sets, batch_size, num_queries, num_classes = 4, 3, 20, 3
    logits = torch.randn(n_sets, batch_size, num_queries, num_classes, requires_grad=True)
    boxes = torch.cat(
        [
            torch.rand(n_sets, batch_size, num_queries, 4) * 0.5 + 0.1,
            torch.zeros(n_sets, batch_size, num_queries, 1),
            torch.ones(n_sets, batch_size, num_queries, 1),
        ],
        dim=-1,
    ).requires_grad_(True)

    def boxes_xyxy(n):
        xy = np.random.rand(n, 2).astype(np.float32) * 0.6
        return np.concatenate([xy, xy + 0.1], axis=1)

    empty = np.zeros((0, 4), dtype=np.float32)
    raw = [
        {"a": boxes_xyxy(2), "b": boxes_xyxy(1), "c": empty},
        {"a": empty, "b": empty, "c": empty},
        {"a": boxes_xyxy(3)},
    ]
    targets = model.build_target(raw, model.class_names)

    per_set = sum(model.compute_loss(logits[s], boxes[s], targets) for s in range(n_sets)) * 0.5
    batched = model._compute_sets_loss(logits, boxes, targets, set_weight=0.5)
    assert torch.allclose(per_set, batched, rtol=1e-5, atol=1e-6)
    g_per_set = torch.autograd.grad(per_set, (logits, boxes))
    g_batched = torch.autograd.grad(batched, (logits, boxes))
    for a, b in zip(g_per_set, g_batched):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)


def test_lw_detr_deformable_attention_requires_inputs():
    from doctr.models.layout.lw_detr.layers.pytorch import LWDETRMultiscaleDeformableAttention

    attn = LWDETRMultiscaleDeformableAttention(d_model=32, ca_num_heads=4)
    with pytest.raises(ValueError, match="are required"):
        attn(torch.rand(1, 5, 32))
    with pytest.raises(ValueError, match="are required"):
        attn(torch.rand(1, 5, 32), encoder_hidden_states=torch.rand(1, 10, 32))
