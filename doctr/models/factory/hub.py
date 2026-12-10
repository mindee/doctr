# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

# Inspired by: https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/hub.py

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import (
    HfApi,
    get_token,
    hf_hub_download,
    login,
)

from doctr import models

__all__ = ["login_to_hub", "push_to_hf_hub", "from_hub", "_save_model_and_config_for_hf_hub"]

logger = logging.getLogger(__name__)


_MOBILENET_ARCHS = [arch for arch in models.classification.zoo.ARCHS if arch.startswith("mobilenet_v3")]

AVAILABLE_ARCHS = {
    "classification": models.classification.zoo.ARCHS,
    # the orientation predictors only take MobileNetV3 models (cf. references/classification/train_orientation.py)
    "crop_orientation": models.classification.zoo.ORIENTATION_ARCHS + _MOBILENET_ARCHS,
    "page_orientation": models.classification.zoo.ORIENTATION_ARCHS + _MOBILENET_ARCHS,
    # any classification backbone, its outputs grouped by style attribute (cf. `cfg["classes"]`)
    "font_style": models.classification.zoo.FONT_STYLE_ARCHS + models.classification.zoo.ARCHS,
    "detection": models.detection.zoo.ARCHS,
    "recognition": models.recognition.zoo.ARCHS,
    "layout": models.layout.zoo.ARCHS,
    "table_structure": models.table_structure.zoo.ARCHS,
    "formula": models.formula.zoo.ARCHS,
}

# The licenses of a shared model: open by default, or non-commercial without derivatives
LICENSES = {
    "apache-2.0": "[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)",
    "cc-by-nc-nd-4.0": "[Creative Commons Attribution-NonCommercial-NoDerivatives 4.0]"
    "(https://creativecommons.org/licenses/by-nc-nd/4.0/): no commercial use, no redistribution of modified versions",
}

# The model card of each task: Hub pipeline tag, extra tags, short description and usage ({repo_id} is filled in)
_TASK_CARDS: dict[str, dict[str, Any]] = {
    "classification": {
        "pipeline_tag": "image-classification",
        "tags": ["image-classification"],
        "description": "Image classification: the class of each input image, in the order of `model.cfg['classes']`.",
        "usage": """import torch
from doctr.models import from_hub

model = from_hub("{repo_id}").eval()

# Standalone: images resized to `model.cfg["input_shape"]` and normalized with `model.cfg["mean"]` / `["std"]`
inputs = torch.rand((1, *model.cfg["input_shape"]))
with torch.no_grad():
    logits = model(inputs)
print(model.cfg["classes"][logits.argmax(-1).item()])""",
    },
    "crop_orientation": {
        "pipeline_tag": "image-classification",
        "tags": ["image-classification", "orientation-classification"],
        "description": "Crop orientation classification: the rotation of each word crop (0, -90, 180 or 90 degrees), "
        "used by the OCR predictor to straighten the words of rotated documents.",
        "usage": """from doctr.io import DocumentFile
from doctr.models import crop_orientation_predictor, from_hub, ocr_predictor

model = from_hub("{repo_id}")

# In the OCR predictor
predictor = ocr_predictor(pretrained=True, assume_straight_pages=False)
predictor.crop_orientation_predictor = crop_orientation_predictor(model)
result = predictor(DocumentFile.from_pdf("<path/to/document.pdf>"))

# Standalone: the class indices, angles and confidences of word crops
classifier = crop_orientation_predictor(model)
class_idxs, angles, confidences = classifier(DocumentFile.from_images(["<path/to/word_crop.jpg>"]))""",
    },
    "page_orientation": {
        "pipeline_tag": "image-classification",
        "tags": ["image-classification", "orientation-classification"],
        "description": "Page orientation classification: the rotation of each page (0, -90, 180 or 90 degrees), used "
        "by the OCR predictor to straighten the pages.",
        "usage": """from doctr.io import DocumentFile
from doctr.models import from_hub, ocr_predictor, page_orientation_predictor

model = from_hub("{repo_id}")

# In the OCR predictor
predictor = ocr_predictor(pretrained=True, detect_orientation=True)
predictor.page_orientation_predictor = page_orientation_predictor(model)
result = predictor(DocumentFile.from_pdf("<path/to/document.pdf>"))

# Standalone: the class indices, angles and confidences of pages
classifier = page_orientation_predictor(model)
class_idxs, angles, confidences = classifier(DocumentFile.from_images(["<path/to/page.jpg>"]))""",
    },
    "font_style": {
        "pipeline_tag": "image-classification",
        "tags": ["image-classification", "font-classification", "font-style"],
        "description": "Font style classification of word crops: emphasis (bold, italic, underline, strikethrough), "
        "text and highlight colors, handwriting, font category and closest font family, each with a confidence.",
        "usage": """from doctr.io import DocumentFile
from doctr.models import font_style_predictor, from_hub, ocr_predictor

model = from_hub("{repo_id}")

# In the OCR predictor: the style of each word in `word.font_style`, marked up in the text exports
predictor = ocr_predictor(pretrained=True, detect_font_style=True)
predictor.font_style_predictor = font_style_predictor(model)
result = predictor(DocumentFile.from_pdf("<path/to/document.pdf>"))
print(result.export_as_markdown())

# Standalone: {{attribute: {{"value", "confidence"}}}} for each word crop
classifier = font_style_predictor(model)
styles = classifier(DocumentFile.from_images(["<path/to/word_crop.jpg>"]))
print(styles[0]["bold"], styles[0]["family"])""",
    },
    "detection": {
        "pipeline_tag": "object-detection",
        "tags": ["text-detection"],
        "description": "Text detection: the boxes of the words of each page.",
        "usage": """from doctr.io import DocumentFile
from doctr.models import detection_predictor, from_hub, ocr_predictor

model = from_hub("{repo_id}")
doc = DocumentFile.from_pdf("<path/to/document.pdf>")

# In the OCR predictor
predictor = ocr_predictor(det_arch=model, reco_arch="crnn_vgg16_bn", pretrained=True)
result = predictor(doc)

# Standalone: the word boxes of each page
detector = detection_predictor(model)
out = detector(doc)""",
    },
    "recognition": {
        "pipeline_tag": "image-to-text",
        "tags": ["text-recognition"],
        "description": "Text recognition: the text of each word crop.",
        "usage": """from doctr.io import DocumentFile
from doctr.models import from_hub, ocr_predictor, recognition_predictor

model = from_hub("{repo_id}")

# In the OCR predictor
predictor = ocr_predictor(det_arch="fast_base", reco_arch=model, pretrained=True)
result = predictor(DocumentFile.from_pdf("<path/to/document.pdf>"))

# Standalone: the (text, confidence) of each word crop
recognizer = recognition_predictor(model)
out = recognizer(DocumentFile.from_images(["<path/to/word_crop.jpg>"]))""",
    },
    "layout": {
        "pipeline_tag": "object-detection",
        "tags": ["layout-analysis", "document-layout"],
        "description": "Layout analysis: the regions of each page (text, title, table, picture, ...), in the classes "
        "of `model.cfg['class_names']`.",
        "usage": """from doctr.io import DocumentFile
from doctr.models import from_hub, layout_predictor, ocr_predictor

model = from_hub("{repo_id}")
doc = DocumentFile.from_pdf("<path/to/document.pdf>")

# In the OCR predictor: the words grouped into the layout regions
predictor = ocr_predictor(pretrained=True, detect_layout=True, layout_arch=model)
result = predictor(doc)

# Standalone: the layout regions of each page
analyzer = layout_predictor(model)
out = analyzer(doc)""",
    },
    "table_structure": {
        "pipeline_tag": "object-detection",
        "tags": ["table-structure-recognition"],
        "description": "Table structure recognition: the rows, columns and cells of each table image.",
        "usage": """from doctr.io import DocumentFile
from doctr.models import from_hub, ocr_predictor, table_predictor

model = from_hub("{repo_id}")

# In the OCR predictor: the table regions found by the layout model are parsed into cells
predictor = ocr_predictor(pretrained=True, detect_tables=True)
predictor.table_predictor = table_predictor(model)
result = predictor(DocumentFile.from_pdf("<path/to/document.pdf>"))

# Standalone: the structure of table images
parser = table_predictor(model)
out = parser(DocumentFile.from_images(["<path/to/table.jpg>"]))""",
    },
    "formula": {
        "pipeline_tag": "image-to-text",
        "tags": ["formula-recognition", "latex"],
        "description": "Formula recognition: the LaTeX of each image of a mathematical formula.",
        "usage": """from doctr.io import DocumentFile
from doctr.models import formula_predictor, from_hub, ocr_predictor

model = from_hub("{repo_id}")

# In the OCR predictor: the formula regions found by the layout model are turned into LaTeX
predictor = ocr_predictor(pretrained=True, detect_formulas=True)
predictor.formula_predictor = formula_predictor(model)
result = predictor(DocumentFile.from_pdf("<path/to/document.pdf>"))

# Standalone: the LaTeX of formula images
recognizer = formula_predictor(model)
out = recognizer(DocumentFile.from_images(["<path/to/formula.jpg>"]))""",
    },
}


def _model_details(model: Any, arch: str, task: str) -> list[str]:
    """The lines describing the architecture, input and classes of a model"""
    cfg = getattr(model, "cfg", None) or {}
    lines = [f"- Architecture: `{arch}`", f"- Task: `{task}`"]
    if "input_shape" in cfg:
        lines.append(f"- Input shape: `{tuple(cfg['input_shape'])}`")
    classes = cfg.get("classes")
    if isinstance(classes, dict):
        lines.append("- Classes of each attribute:")
        lines.extend(
            f"  - `{attribute}`: {len(group)} classes"
            + (f" ({', '.join(f'`{c}`' for c in group)})" if len(group) <= 12 else "")
            for attribute, group in classes.items()
        )
    elif isinstance(classes, (list, tuple)):
        lines.append(
            f"- Classes: {', '.join(f'`{c}`' for c in classes)}" if len(classes) <= 20 else f"- Classes: {len(classes)}"
        )
    if isinstance(cfg.get("class_names"), (list, tuple)):
        lines.append(f"- Classes: {', '.join(f'`{c}`' for c in cfg['class_names'])}")
    if isinstance(cfg.get("vocab"), str):
        lines.append(f"- Vocabulary: {len(cfg['vocab'])} characters")
    # the long class lists (e.g. the font families), collapsed
    long_groups = (
        {attribute: group for attribute, group in classes.items() if len(group) > 12}
        if isinstance(classes, dict)
        else {"classes": classes}
        if isinstance(classes, (list, tuple)) and len(classes) > 20
        else {}
    )
    for name, group in long_groups.items():
        lines.extend([
            "",
            f"<details><summary>The {len(group)} {name} classes</summary>",
            "",
            ", ".join(f"`{c}`" for c in group),
            "",
            "</details>",
        ])
    return lines


def _model_card(
    model: Any,
    repo_id: str,
    arch: str,
    task: str,
    license: str = "apache-2.0",
    run_config: Any = None,
) -> str:
    """The README of a model shared on the Hub: metadata, task description, usage, details and license

    Args:
        model: the model to share
        repo_id: the Hub repository of the model (e.g. "user/my-model")
        arch: the architecture name
        task: the task name
        license: "apache-2.0" (open, default) or "cc-by-nc-nd-4.0" (non-commercial, no derivatives)
        run_config: the arguments of the training run (`argparse.Namespace`), shown in the card if given

    Returns:
        the model card in Markdown
    """
    if license not in LICENSES:
        raise ValueError(f"license must be one of {', '.join(LICENSES)}")
    card = _TASK_CARDS[task]
    tags = ["doctr", "ocr", "pytorch", task.replace("_", "-"), *card["tags"], arch.replace("_", "-")]
    metadata = "\n".join([
        "---",
        "library_name: doctr",
        f"license: {license}",
        f"pipeline_tag: {card['pipeline_tag']}",
        "tags:",
        *(f"- {tag}" for tag in dict.fromkeys(tags)),
        "---",
    ])
    details = "\n".join(_model_details(model, arch, task))
    readme = f"""{metadata}

<p align="center">
<img src="https://doctr-static.mindee.com/models?id=v0.3.1/Logo_doctr.gif&src=0" width="60%">
</p>

**Optical Character Recognition made seamless & accessible to anyone, powered by PyTorch**

https://github.com/mindee/doctr

## Task: {task}

{card["description"]}

## Usage

```shell
pip install python-doctr
```

```python
{card["usage"].format(repo_id=repo_id)}
```

## Model details

{details}

## License

{LICENSES[license]}
"""
    if run_config is not None:
        readme += f"""
## Run configuration

```json
{json.dumps(vars(run_config), indent=2, ensure_ascii=False, default=str)}
```
"""
    return readme


def login_to_hub() -> None:  # pragma: no cover
    """Login to huggingface hub"""
    access_token = get_token()
    if access_token is not None:
        logger.info("Huggingface Hub token found and valid")
        login(token=access_token)
    else:
        login()
    # check if git lfs is installed
    try:
        subprocess.call(["git", "lfs", "version"])
    except FileNotFoundError:
        raise OSError(
            "Looks like you do not have git-lfs installed, please install. \
                      You can install from https://git-lfs.github.com/. \
                      Then run `git lfs install` (you only have to do this once)."
        )


def _save_model_and_config_for_hf_hub(model: Any, save_dir: str, arch: str, task: str) -> None:
    """Save model and config to disk for pushing to huggingface hub

    Args:
        model: PyTorch model to be saved
        save_dir: directory to save model and config
        arch: architecture name
        task: task name
    """
    save_directory = Path(save_dir)
    weights_path = save_directory / "pytorch_model.bin"
    torch.save(model.state_dict(), weights_path)

    config_path = save_directory / "config.json"

    # add model configuration
    model_config = model.cfg
    model_config["arch"] = arch
    model_config["task"] = task

    with config_path.open("w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2, ensure_ascii=False)


def push_to_hf_hub(
    model: Any, model_name: str, task: str, license: str = "apache-2.0", **kwargs
) -> None:  # pragma: no cover
    """Save model and its configuration on HF hub

    >>> from doctr.models import login_to_hub, push_to_hf_hub
    >>> from doctr.models.recognition import crnn_mobilenet_v3_small
    >>> login_to_hub()
    >>> model = crnn_mobilenet_v3_small(pretrained=True)
    >>> push_to_hf_hub(model, 'my-model', 'recognition', arch='crnn_mobilenet_v3_small')

    Args:
        model: PyTorch model to be saved
        model_name: name of the model which is also the repository name
        task: task name (classification, crop_orientation, page_orientation, font_style, detection, recognition,
            layout, table_structure, formula)
        license: license of the model: "apache-2.0" (open, default) or "cc-by-nc-nd-4.0" (non-commercial, no
            derivatives)
        **kwargs: keyword arguments for push_to_hf_hub: `run_config` (the arguments of the training run, shown in
            the model card) and / or `arch` (the architecture name, by default the one of `run_config`)
    """
    run_config = kwargs.get("run_config", None)
    # an explicit arch wins (e.g. a font style model initialized from an orientation classifier)
    arch = kwargs.get("arch", None) or (run_config.arch if run_config is not None else None)

    if arch is None:
        raise ValueError("run_config or arch must be specified")
    if task not in AVAILABLE_ARCHS:
        raise ValueError(f"task must be one of {', '.join(AVAILABLE_ARCHS)}")
    if license not in LICENSES:
        raise ValueError(f"license must be one of {', '.join(LICENSES)}")
    if arch not in AVAILABLE_ARCHS[task]:
        raise ValueError(
            f"Architecture: {arch} for task: {task} not found.\nAvailable architectures: {AVAILABLE_ARCHS[task]}"
        )
    if task == "font_style" and not isinstance(getattr(model, "cfg", {}).get("classes"), dict):
        raise ValueError("a font style model must map each style attribute to its classes in `model.cfg['classes']`")

    commit_message = f"Add {model_name} model"

    # Create repository
    api = HfApi()
    repo_url = api.create_repo(model_name, token=get_token(), repo_type="model", exist_ok=False)
    full_repo_id = repo_url.repo_id
    readme = _model_card(model, full_repo_id, arch, task, license=license, run_config=run_config)

    # Save model files to a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        _save_model_and_config_for_hf_hub(model, tmp_dir, arch=arch, task=task)
        readme_path = Path(tmp_dir) / "README.md"
        readme_path.write_text(readme, encoding="utf-8")

        # Upload all files to the hub
        api.upload_folder(
            folder_path=tmp_dir,
            repo_id=full_repo_id,
            repo_type="model",
            commit_message=commit_message,
            token=get_token(),
        )


def from_hub(repo_id: str, **kwargs: Any):
    """Instantiate & load a pretrained model from HF hub.

    >>> from doctr.models import from_hub
    >>> model = from_hub("mindee/fasterrcnn_mobilenet_v3_large_fpn")

    Args:
        repo_id: HuggingFace model hub repo
        kwargs: kwargs of `hf_hub_download` or `snapshot_download`

    Returns:
        Model loaded with the checkpoint
    """
    # Get the config
    with open(hf_hub_download(repo_id, filename="config.json", **kwargs), "rb") as f:
        cfg = json.load(f)

    arch = cfg["arch"]
    task = cfg["task"]
    cfg.pop("arch")
    cfg.pop("task")

    # Every model is rebuilt with the input size it was trained with
    shape = {"input_shape": tuple(cfg["input_shape"])} if "input_shape" in cfg else {}
    if task in ("classification", "crop_orientation", "page_orientation", "font_style"):
        model = models.classification.__dict__[arch](
            pretrained=False, classes=cfg["classes"], num_classes=cfg["num_classes"], **shape
        )
    elif task == "detection":
        model = models.detection.__dict__[arch](pretrained=False, class_names=cfg.get("class_names"), **shape)
    elif task == "recognition":
        model = models.recognition.__dict__[arch](pretrained=False, vocab=cfg["vocab"], **shape)
    elif task == "layout":
        model = models.layout.__dict__[arch](pretrained=False, class_names=cfg["class_names"], **shape)
    elif task == "table_structure":
        model = models.table_structure.__dict__[arch](pretrained=False, **shape)
    elif task == "formula":
        model = models.formula.__dict__[arch](pretrained=False, vocab=cfg["vocab"], **shape)

    # update model cfg
    model.cfg = cfg
    # load the weights
    weights = hf_hub_download(repo_id, filename="pytorch_model.bin", **kwargs)
    model.from_pretrained(weights)

    return model
