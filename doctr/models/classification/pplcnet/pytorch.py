# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

# Credits: architecture of PP-LCNet from PaddleClas / PaddleOCR (https://github.com/PaddlePaddle/PaddleOCR, Apache 2.0),
# as used by LynxTSR (https://github.com/torvexlabs/lynxtsr, Apache 2.0).

from collections import OrderedDict
from copy import deepcopy
from typing import Any

import torch
from torch import nn

from doctr.datasets import VOCABS

from ...utils import load_pretrained_params

__all__ = ["PPLCNet", "pplcnet_x1_0"]


default_cfgs: dict[str, dict[str, Any]] = {
    "pplcnet_x1_0": {
        "mean": (0.694, 0.695, 0.693),
        "std": (0.299, 0.296, 0.301),
        "input_shape": (3, 32, 32),
        "classes": list(VOCABS["french"]),
        "url": None,
    },
}


def _make_divisible(value: float, divisor: int = 8) -> int:
    """Round a channel number to the nearest multiple of `divisor`, never going below 90% of it"""
    new_value = max(divisor, int(value + divisor / 2) // divisor * divisor)
    return new_value + divisor if new_value < 0.9 * value else new_value


class ConvBNAct(nn.Sequential):
    """A convolution (without bias) followed by batch-norm and a hard-swish activation

    Args:
        in_channels: number of input channels
        out_channels: number of output channels
        kernel_size: size of the convolution kernel
        stride: stride of the convolution
        groups: number of groups of the convolution
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=(kernel_size - 1) // 2,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(),
        )


class SEModule(nn.Module):
    """Squeeze-and-excitation: channel weights from the global average, through a bottleneck and a hard sigmoid

    Args:
        channels: number of input (and output) channels
        reduction: reduction ratio of the bottleneck
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(channels, channels // reduction, 1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels // reduction, channels, 1)
        self.gate = nn.Hardsigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(self.conv2(self.relu(self.conv1(self.pool(x)))))


class DepthwiseSeparable(nn.Sequential):
    """A depth-wise convolution, an optional squeeze-and-excitation and a point-wise convolution

    Args:
        in_channels: number of input channels
        out_channels: number of output channels
        kernel_size: size of the depth-wise kernel
        stride: stride of the depth-wise convolution
        use_se: whether to add the squeeze-and-excitation module
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, use_se: bool) -> None:
        layers: OrderedDict[str, nn.Module] = OrderedDict()
        layers["dw_conv"] = ConvBNAct(in_channels, in_channels, kernel_size, stride, groups=in_channels)
        if use_se:
            layers["se"] = SEModule(in_channels)
        layers["pw_conv"] = ConvBNAct(in_channels, out_channels, 1)
        super().__init__(layers)


class PPLCNet(nn.Sequential):
    """Implements the PP-LCNet architecture from `"PP-LCNet: A Lightweight CPU Convolutional Neural Network"
    <https://arxiv.org/abs/2109.15099>`_.

    The model is a stem (stride 2) followed by 4 stages (strides 4, 8, 16 and 32).

    Args:
        blocks: the configuration of the depth-wise separable blocks `(kernel_size, in_channels, out_channels, stride,
            use_se)`, in 5 groups: the first group closes the stem, the other 4 make the stages
        scale: width multiplier of all the channels
        num_classes: number of output classes of the classification head
        include_top: whether to add the classification head
        cfg: the configuration dict of the model
    """

    def __init__(
        self,
        blocks: list[list[tuple[int, int, int, int, bool]]],
        scale: float = 1.0,
        num_classes: int = 1000,
        include_top: bool = True,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        def _group(group: list[tuple[int, int, int, int, bool]]) -> list[nn.Module]:
            return [
                DepthwiseSeparable(
                    _make_divisible(in_ch * scale), _make_divisible(out_ch * scale), kernel_size, stride, use_se
                )
                for kernel_size, in_ch, out_ch, stride, use_se in group
            ]

        _layers: list[nn.Module] = [
            nn.Sequential(ConvBNAct(3, _make_divisible(16 * scale), 3, stride=2), *_group(blocks[0])),
            *(nn.Sequential(*_group(group)) for group in blocks[1:]),
        ]
        # Output channels of the stem and of each stage
        channels = [_make_divisible(group[-1][2] * scale) for group in blocks]

        if include_top:
            _layers.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(1),
                    nn.Linear(channels[-1], num_classes),
                )
            )

        super().__init__(*_layers)
        self.channels = channels
        self.cfg = cfg

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def from_pretrained(self, path_or_url: str, **kwargs: Any) -> None:
        """Load pretrained parameters onto the model

        Args:
            path_or_url: the path or URL to the model parameters (checkpoint)
            **kwargs: additional arguments to be passed to `doctr.models.utils.load_pretrained_params`
        """
        load_pretrained_params(self, path_or_url, **kwargs)


def _pplcnet(
    arch: str,
    pretrained: bool,
    ignore_keys: list[str] | None = None,
    **kwargs: Any,
) -> PPLCNet:
    kwargs["num_classes"] = kwargs.get("num_classes", len(default_cfgs[arch]["classes"]))
    kwargs["classes"] = kwargs.get("classes", default_cfgs[arch]["classes"])

    _cfg = deepcopy(default_cfgs[arch])
    _cfg["num_classes"] = kwargs["num_classes"]
    _cfg["classes"] = kwargs["classes"]
    kwargs.pop("classes")

    # Build the model
    model = PPLCNet(**kwargs)
    # Load pretrained parameters
    if pretrained:
        # The number of classes is not the same as the number of classes in the pretrained model =>
        # remove the last layer weights
        _ignore_keys = ignore_keys if kwargs["num_classes"] != len(default_cfgs[arch]["classes"]) else None
        model.from_pretrained(default_cfgs[arch]["url"], ignore_keys=_ignore_keys)

    model.cfg = _cfg

    return model


def pplcnet_x1_0(pretrained: bool = False, **kwargs: Any) -> PPLCNet:
    """PP-LCNet x1.0 from `"PP-LCNet: A Lightweight CPU Convolutional Neural Network"
    <https://arxiv.org/abs/2109.15099>`_.

    >>> import torch
    >>> from doctr.models import pplcnet_x1_0
    >>> model = pplcnet_x1_0(pretrained=False)
    >>> input_tensor = torch.rand((1, 3, 32, 32), dtype=torch.float32)
    >>> out = model(input_tensor)

    Args:
        pretrained: boolean, True if model is pretrained
        **kwargs: keyword arguments of the PPLCNet architecture

    Returns:
        A PP-LCNet x1.0 model
    """
    return _pplcnet(
        "pplcnet_x1_0",
        pretrained,
        blocks=[
            [(3, 16, 32, 1, False)],
            [(3, 32, 64, 2, False), (3, 64, 64, 1, False)],
            [(3, 64, 128, 2, False), (3, 128, 128, 1, False)],
            [(3, 128, 256, 2, False), *[(5, 256, 256, 1, False)] * 5],
            [(5, 256, 512, 2, True), (5, 512, 512, 1, True)],
        ],
        scale=1.0,
        ignore_keys=["5.2.weight", "5.2.bias"],
        **kwargs,
    )
