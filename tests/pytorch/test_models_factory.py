import json
import os
import tempfile

import pytest

from doctr import models
from doctr.datasets import VOCABS
from doctr.models.factory import _save_model_and_config_for_hf_hub, from_hub, hub, push_to_hf_hub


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
