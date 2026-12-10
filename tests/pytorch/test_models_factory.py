import json
import os
import tempfile
from argparse import Namespace

import numpy as np
import pytest
import torch

from doctr import models
from doctr.datasets import FONT_STYLE_ATTRIBUTES, VOCABS
from doctr.models.factory import _save_model_and_config_for_hf_hub, from_hub, hub, push_to_hf_hub
from doctr.models.factory.hub import _model_card


def test_push_to_hf_hub():
    model = models.classification.resnet18(pretrained=False)
    with pytest.raises(ValueError):
        # run_config and/or arch must be specified
        push_to_hf_hub(model, model_name="test", task="classification")
    with pytest.raises(ValueError):
        # task must be one of classification, detection, recognition, obj_detection
        push_to_hf_hub(model, model_name="test", task="invalid_task", arch="mobilenet_v3_small")
    with pytest.raises(ValueError):
        # arch not in available architectures for task
        push_to_hf_hub(model, model_name="test", task="detection", arch="crnn_mobilenet_v3_large")
    with pytest.raises(ValueError):
        # an explicit arch wins over the one of the run configuration
        push_to_hf_hub(
            model,
            model_name="test",
            task="classification",
            run_config=Namespace(arch="resnet18"),
            arch="crnn_mobilenet_v3_large",
        )
    with pytest.raises(ValueError):
        # orientation classifiers are shared as their own task
        push_to_hf_hub(model, model_name="test", task="classification", arch="mobilenet_v3_small_crop_orientation")
    with pytest.raises(ValueError):
        # the orientation predictors only take MobileNetV3 models
        push_to_hf_hub(model, model_name="test", task="crop_orientation", arch="resnet18")
    with pytest.raises(ValueError):
        # unknown license
        push_to_hf_hub(model, model_name="test", task="classification", arch="resnet18", license="mit")
    with pytest.raises(ValueError):
        # a font style model needs its classes grouped by style attribute
        push_to_hf_hub(model, model_name="test", task="font_style", arch="resnet18")


@pytest.mark.parametrize(
    "task, arch, call",
    [
        ["classification", "resnet18", "model(inputs)"],
        ["crop_orientation", "mobilenet_v3_small_crop_orientation", "crop_orientation_predictor(model)"],
        ["page_orientation", "mobilenet_v3_small_page_orientation", "page_orientation_predictor(model)"],
        ["page_orientation", "mobilenet_v3_large", "page_orientation_predictor(model)"],
        ["font_style", "mobilenet_v3_small_font_style", "font_style_predictor(model)"],
        ["detection", "db_mobilenet_v3_large", "detection_predictor(model)"],
        ["recognition", "crnn_mobilenet_v3_small", "recognition_predictor(model)"],
        ["layout", "lw_detr_s", "layout_predictor(model)"],
        ["table_structure", "tablecenternet", "table_predictor(model)"],
        ["formula", "formulanet", "formula_predictor(model)"],
    ],
)
def test_model_card(task, arch, call):
    module = models.__dict__.get(task, models.classification)
    model = module.__dict__[arch](pretrained=False)
    card = _model_card(model, "user/my-model", arch, task, run_config=Namespace(arch=arch, epochs=3))
    metadata = card.split("---")[1]
    assert "library_name: doctr" in metadata and "license: apache-2.0" in metadata
    assert "pipeline_tag: " in metadata and f"- {arch.replace('_', '-')}" in metadata
    assert f"## Task: {task}" in card and "## Model details" in card and "## Run configuration" in card
    assert "Apache License 2.0" in card
    # the usage is valid Python, loads the repository and plugs the model into its predictor
    usage = card.split("```python\n")[1].split("```")[0]
    compile(usage, "<model card>", "exec")
    assert 'from_hub("user/my-model")' in usage and call in usage

    card = _model_card(model, "user/my-model", arch, task, license="cc-by-nc-nd-4.0")
    assert "license: cc-by-nc-nd-4.0" in card and "NonCommercial-NoDerivatives" in card
    assert "## Run configuration" not in card
    with pytest.raises(ValueError):
        _model_card(model, "user/my-model", arch, task, license="mit")


@pytest.mark.parametrize(
    "arch_name, task_name, dummy_model_id",
    [
        # Classification
        ["vgg16_bn_r", "classification", "Felix92/doctr-dummy-torch-vgg16-bn-r"],
        ["resnet18", "classification", "Felix92/doctr-dummy-torch-resnet18"],
        ["resnet31", "classification", "Felix92/doctr-dummy-torch-resnet31"],
        ["resnet34", "classification", "Felix92/doctr-dummy-torch-resnet34"],
        ["resnet34_wide", "classification", "Felix92/doctr-dummy-torch-resnet34-wide"],
        ["resnet50", "classification", "Felix92/doctr-dummy-torch-resnet50"],
        ["magc_resnet31", "classification", "Felix92/doctr-dummy-torch-magc-resnet31"],
        ["mobilenet_v3_small", "classification", "Felix92/doctr-dummy-torch-mobilenet-v3-small"],
        ["mobilenet_v3_large", "classification", "Felix92/doctr-dummy-torch-mobilenet-v3-large"],
        ["vit_s", "classification", "Felix92/doctr-dummy-torch-vit-s"],
        ["vit_det_s", "classification", "Felix92/doctr-dummy-torch-vit-det-s"],
        ["textnet_tiny", "classification", "Felix92/doctr-dummy-torch-textnet-tiny"],
        # Detection
        ["db_resnet34", "detection", "Felix92/doctr-dummy-torch-db-resnet34"],
        ["db_resnet50", "detection", "Felix92/doctr-dummy-torch-db-resnet50"],
        ["db_mobilenet_v3_large", "detection", "Felix92/doctr-dummy-torch-db-mobilenet-v3-large"],
        ["linknet_resnet18", "detection", "Felix92/doctr-dummy-torch-linknet-resnet18"],
        ["linknet_resnet34", "detection", "Felix92/doctr-dummy-torch-linknet-resnet34"],
        ["linknet_resnet50", "detection", "Felix92/doctr-dummy-torch-linknet-resnet50"],
        # Recognition
        ["crnn_vgg16_bn", "recognition", "Felix92/doctr-dummy-torch-crnn-vgg16-bn"],
        ["crnn_mobilenet_v3_small", "recognition", "Felix92/doctr-dummy-torch-crnn-mobilenet-v3-small"],
        ["crnn_mobilenet_v3_large", "recognition", "Felix92/doctr-dummy-torch-crnn-mobilenet-v3-large"],
        ["sar_resnet31", "recognition", "Felix92/doctr-dummy-torch-sar-resnet31"],
        ["master", "recognition", "Felix92/doctr-dummy-torch-master"],
        ["vitstr_small", "recognition", "Felix92/doctr-dummy-torch-vitstr-small"],
        ["parseq", "recognition", "Felix92/doctr-dummy-torch-parseq"],
        ["viptr_tiny", "recognition", "Felix92/doctr-dummy-torch-viptr-tiny"],
        # Layout
        ["lw_detr_s", "layout", "Felix92/doctr-dummy-torch-lw-detr-s"],
        # Table structure
        ["tablecenternet", "table_structure", "Felix92/doctr-dummy-torch-tablecenternet"],
    ],
)
def test_models_huggingface_hub(arch_name, task_name, dummy_model_id, tmpdir):
    with tempfile.TemporaryDirectory() as tmp_dir:
        model = models.__dict__[task_name].__dict__[arch_name](pretrained=True).eval()

        _save_model_and_config_for_hf_hub(model, arch=arch_name, task=task_name, save_dir=tmp_dir)

        assert hasattr(model, "cfg")
        assert len(os.listdir(tmp_dir)) == 2
        assert os.path.exists(tmp_dir + "/pytorch_model.bin")
        assert os.path.exists(tmp_dir + "/config.json")
        tmp_config = json.load(open(tmp_dir + "/config.json", encoding="utf-8"))
        assert arch_name == tmp_config["arch"]
        assert task_name == tmp_config["task"]
        assert all(key in model.cfg.keys() for key in tmp_config.keys())

        # test from hub
        hub_model = from_hub(repo_id=dummy_model_id)
        assert isinstance(hub_model, type(model))


def test_save_config_for_hf_hub_keeps_vocab(tmp_path):
    vocab = VOCABS["multilingual"]
    model = models.recognition.crnn_mobilenet_v3_small(pretrained=False, pretrained_backbone=False, vocab=vocab)

    _save_model_and_config_for_hf_hub(model, arch="crnn_mobilenet_v3_small", task="recognition", save_dir=str(tmp_path))

    # from_hub reads the config in binary mode, so it has to be UTF-8 whatever the locale encoding is
    with open(tmp_path / "config.json", "rb") as f:
        assert json.load(f)["vocab"] == vocab


def test_from_hub_keeps_detection_class_names(tmp_path, monkeypatch):
    # A multi-class detection model has one output channel per class: it has to be rebuilt with its classes
    class_names = ["dates", "words"]
    model = models.detection.db_resnet34(pretrained=False, class_names=class_names)
    _save_model_and_config_for_hf_hub(model, arch="db_resnet34", task="detection", save_dir=str(tmp_path))

    monkeypatch.setattr(hub, "hf_hub_download", lambda repo_id, filename, **kwargs: str(tmp_path / filename))
    hub_model = from_hub(repo_id="dummy/db-resnet34-multiclass")
    assert hub_model.class_names == class_names

    # The classes of a model do not change the default ones of its architecture
    assert models.detection.db_resnet34(pretrained=False).class_names == ["words"]
    for arch_name in ("linknet_resnet18", "fast_tiny"):
        model = models.detection.__dict__[arch_name](
            pretrained=False, pretrained_backbone=False, class_names=class_names
        )
        assert model.cfg["class_names"] == class_names


def test_font_style_own_families_from_hub(tmp_path, monkeypatch):
    # A font style model with your own families, initialized from the crop orientation network as the training
    # script does, and shared as the font style architecture
    families = ["Family A", "Family B", "Family C"]
    classes = {**FONT_STYLE_ATTRIBUTES, "family": families}
    model = models.classification.mobilenet_v3_small_crop_orientation(pretrained=False, classes=classes).eval()
    model.cfg["input_shape"] = (3, 64, 256)
    model.cfg["crop_margin"] = 0.15
    _save_model_and_config_for_hf_hub(
        model, save_dir=str(tmp_path), arch="mobilenet_v3_small_font_style", task="font_style"
    )

    monkeypatch.setattr(
        "doctr.models.factory.hub.hf_hub_download", lambda repo_id, filename, **kwargs: str(tmp_path / filename)
    )
    hub_model = from_hub("user/font-style").eval()
    assert isinstance(hub_model, type(model))
    assert hub_model.cfg["classes"] == classes
    assert hub_model.cfg["num_classes"] == sum(len(group) for group in classes.values())
    assert hub_model.cfg["crop_margin"] == 0.15
    inputs = torch.rand((1, 3, 64, 256))
    with torch.no_grad():
        assert torch.allclose(model(inputs), hub_model(inputs))

    predictor = models.classification.font_style_predictor(hub_model)
    assert predictor.margin == 0.15
    style = predictor([np.full((32, 128, 3), 255, dtype=np.uint8)])[0]
    assert style["family"]["value"] in families

    card = _model_card(model, "user/font-style", "mobilenet_v3_small_font_style", "font_style")
    assert "`family`: 3 classes (`Family A`, `Family B`, `Family C`)" in card


@pytest.mark.parametrize(
    "task, arch, input_shape, kwargs",
    [
        ["classification", "mobilenet_v3_small", (3, 48, 48), {}],
        ["classification", "vit_s", (3, 64, 64), {}],  # its positional embedding depends on the input size
        ["classification", "pplcnet_x1_0", (3, 64, 64), {}],
        ["crop_orientation", "mobilenet_v3_small_crop_orientation", (3, 128, 128), {}],
        ["detection", "fast_tiny", (3, 512, 512), {"pretrained_backbone": False}],
        ["layout", "lw_detr_s", (3, 512, 512), {}],
        ["table_structure", "tablecenternet", (3, 512, 512), {"pretrained_backbone": False}],
        ["recognition", "crnn_mobilenet_v3_small", (3, 48, 192), {"pretrained_backbone": False}],
        ["recognition", "vitstr_small", (3, 48, 192), {}],  # its positional embedding depends on the input size
        ["formula", "formulanet", (3, 128, 384), {}],
    ],
)
def test_from_hub_keeps_input_shape(task, arch, input_shape, kwargs, tmp_path, monkeypatch):
    # A model trained with another input size than the default one is rebuilt with it
    module = {
        "classification": models.classification,
        "crop_orientation": models.classification,
        "detection": models.detection,
        "layout": models.layout,
        "table_structure": models.table_structure,
        "recognition": models.recognition,
        "formula": models.formula,
    }[task]
    model = module.__dict__[arch](pretrained=False, input_shape=input_shape, **kwargs).eval()
    assert tuple(model.cfg["input_shape"]) == input_shape
    _save_model_and_config_for_hf_hub(model, save_dir=str(tmp_path), arch=arch, task=task)

    monkeypatch.setattr(hub, "hf_hub_download", lambda repo_id, filename, **kwargs: str(tmp_path / filename))
    hub_model = from_hub(f"user/{arch}").eval()
    assert tuple(hub_model.cfg["input_shape"]) == input_shape
    assert {k: v.shape for k, v in hub_model.state_dict().items()} == {
        k: v.shape for k, v in model.state_dict().items()
    }
    if task in ("classification", "crop_orientation"):
        inputs = torch.rand((1, *input_shape))
        with torch.no_grad():
            assert torch.allclose(model(inputs), hub_model(inputs))
    # The default input size of the architecture does not change
    assert tuple(module.__dict__[arch](pretrained=False, **kwargs).cfg["input_shape"]) != input_shape


def test_from_hub_lynxtsr(tmp_path, monkeypatch):
    # A LynxTSR trained on another canvas is rebuilt with it, and its predictor reads the table at the top left
    model = models.table_structure.lynxtsr(pretrained=False, input_shape=(3, 512, 512)).eval()
    _save_model_and_config_for_hf_hub(model, save_dir=str(tmp_path), arch="lynxtsr", task="table_structure")

    monkeypatch.setattr(hub, "hf_hub_download", lambda repo_id, filename, **kwargs: str(tmp_path / filename))
    hub_model = from_hub("user/lynxtsr").eval()
    assert isinstance(hub_model, models.table_structure.LynxTSR)
    assert tuple(hub_model.cfg["input_shape"]) == (3, 512, 512) and hub_model.canvas_size == (512, 512)
    hub_state = hub_model.state_dict()
    assert all(torch.equal(v, hub_state[k]) for k, v in model.state_dict().items())
    predictor = models.table_predictor(hub_model)
    assert tuple(predictor.pre_processor.resize.size) == (512, 512)
    assert not predictor.pre_processor.resize.symmetric_pad
