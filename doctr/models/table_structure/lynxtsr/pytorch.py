# Copyright (C) 2021-2026, Mindee.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

# Credits: ported from LynxTSR (https://github.com/torvexlabs/lynxtsr, Apache 2.0). Its neck is the CSP-PAN of PicoDet,
# from PaddleDetection / PaddleOCR (https://github.com/PaddlePaddle/PaddleOCR, Apache 2.0).

import math
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops import roi_align

from doctr.transforms import Resize
from doctr.utils import Sample

from ...classification import pplcnet_x1_0
from ...utils import load_pretrained_params
from .base import MAX_CELLS, START, LynxTSRPostProcessor, build_target, cell_boxes, merger_labels, printer

__all__ = ["LynxTSR", "LynxTSRResize", "lynxtsr"]

default_cfgs: dict[str, dict[str, Any]] = {
    "lynxtsr": {
        # LynxTSR reads a BGR canvas normalized with the ImageNet statistics: docTR feeds RGB, so the statistics are
        # given in RGB order and the input channels of the first convolution are reversed in the weights
        "mean": (0.406, 0.456, 0.485),
        "std": (0.225, 0.224, 0.229),
        "input_shape": (3, 488, 488),
        "url": None,
    },
}

CANVAS = 488  # the networks read a 488 x 488 canvas

# The splitter reads a 488 x 488 canvas: 244 positions down (rows) and across (columns), 2 pixels each
POSITIONS = 244
# Neck levels 0-3 (strides 4, 8, 16, 32) and, for the rows only, the stem map (stride 2) as a fifth level:
# each level's profile is repeated to reach the 244 positions
_ROW_UPS = (2, 4, 8, 16, 1)
_COL_UPS = (2, 4, 8, 16)
_SEGMENTS = 4  # segment means kept when a map is collapsed along its messaging axis
# Messaging-axis downsampling of each level on the 488 canvas (levels of 122, 61, 31 and 16 positions, the stem 244):
# min(4, positions // 16), never below 16 positions, and 8 for the stem
_ROW_DOWNS = (4, 3, 1, 1, 8)
_COL_DOWNS = (4, 3, 1, 1)


class _ConvBNAct(nn.Module):
    """A convolution (without bias) followed by batch-norm and a hard-swish activation

    Args:
        in_channels: number of input channels
        out_channels: number of output channels
        kernel_size: size of the convolution kernel
        stride: stride of the convolution
        groups: number of groups of the convolution
    """

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 1, stride: int = 1, groups: int = 1
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _DPModule(nn.Module):
    """A depth-wise convolution and a point-wise convolution, each followed by batch-norm and a hard-swish activation

    Args:
        channels: number of input (and output) channels
        kernel_size: size of the depth-wise kernel
        stride: stride of the depth-wise convolution
    """

    def __init__(self, channels: int, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(
            channels, channels, kernel_size, stride=stride, padding=(kernel_size - 1) // 2, groups=channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.pwconv = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dwconv(x)))
        return self.act(self.bn2(self.pwconv(x)))


class _Bottleneck(nn.Module):
    """A point-wise convolution followed by a depth-wise separable one (no residual connection)

    Args:
        channels: number of input (and output) channels
        kernel_size: size of the depth-wise kernel
    """

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.conv1 = _ConvBNAct(channels, channels, 1)
        self.conv2 = _DPModule(channels, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class _CSPLayer(nn.Module):
    """Cross Stage Partial layer: a main branch through the bottlenecks and a shortcut branch, concatenated and fused

    Args:
        in_channels: number of input channels
        out_channels: number of output channels
        kernel_size: size of the depth-wise kernels
        num_blocks: number of bottlenecks in the main branch
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, num_blocks: int = 1) -> None:
        super().__init__()
        mid_channels = out_channels // 2
        self.main_conv = _ConvBNAct(in_channels, mid_channels, 1)
        self.short_conv = _ConvBNAct(in_channels, mid_channels, 1)
        self.final_conv = _ConvBNAct(2 * mid_channels, out_channels, 1)
        self.blocks = nn.Sequential(*[_Bottleneck(mid_channels, kernel_size) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_conv(torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), 1))


class CSPPAN(nn.Module):
    """Path aggregation network with CSP layers, from `"PP-PicoDet" <https://arxiv.org/abs/2111.00902>`_: every
    backbone map is projected to the same width, merged top-down (nearest upsampling) then bottom-up (strided
    depth-wise separable convolutions)

    Args:
        in_channels: number of channels of each backbone map, from the largest map to the smallest
        out_channels: number of channels of every output map
        kernel_size: size of the depth-wise kernels
        num_csp_blocks: number of bottlenecks in each CSP layer
    """

    def __init__(
        self, in_channels: list[int], out_channels: int, kernel_size: int = 5, num_csp_blocks: int = 1
    ) -> None:
        super().__init__()
        self.conv_t = nn.ModuleList([_ConvBNAct(ch, out_channels, 1) for ch in in_channels])
        self.top_down_blocks = nn.ModuleList([
            _CSPLayer(2 * out_channels, out_channels, kernel_size, num_csp_blocks) for _ in range(len(in_channels) - 1)
        ])
        self.downsamples = nn.ModuleList([
            _DPModule(out_channels, kernel_size, stride=2) for _ in range(len(in_channels) - 1)
        ])
        self.bottom_up_blocks = nn.ModuleList([
            _CSPLayer(2 * out_channels, out_channels, kernel_size, num_csp_blocks) for _ in range(len(in_channels) - 1)
        ])

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        feats = [conv(feat) for conv, feat in zip(self.conv_t, feats)]
        # Top-down: from the smallest map, upsample to the size of the next larger one and fuse
        inner = [feats[-1]]
        for idx, block in zip(range(len(feats) - 1, 0, -1), self.top_down_blocks):
            upsampled = F.interpolate(inner[0], size=feats[idx - 1].shape[-2:], mode="nearest")
            inner.insert(0, block(torch.cat([upsampled, feats[idx - 1]], 1)))
        # Bottom-up: from the largest map, downsample and fuse with the next smaller one
        outs = [inner[0]]
        for idx, (down, block) in enumerate(zip(self.downsamples, self.bottom_up_blocks)):
            outs.append(block(torch.cat([down(outs[-1]), inner[idx + 1]], 1)))
        return outs


class _RESA(nn.Module):
    """Recurrent feature-shift aggregator, from `"RESA" <https://arxiv.org/abs/2008.13719>`_: each position repeatedly
    adds what lies `L / 2^k` positions away along the messaging axis, in both directions

    Args:
        channels: number of input (and output) channels
        axis: the messaging axis, 2 (height) or 3 (width)
        iters: number of shifts in each direction
        kernel_size: size of the convolution kernel across the other axis
    """

    def __init__(self, channels: int, axis: int, iters: int = 4, kernel_size: int = 9) -> None:
        super().__init__()
        self.axis, self.iters = axis, iters
        ks, pad = ((1, kernel_size), (0, kernel_size // 2)) if axis == 2 else ((kernel_size, 1), (kernel_size // 2, 0))
        self.fwd = nn.ModuleList([nn.Conv2d(channels, channels, ks, padding=pad) for _ in range(iters)])
        self.bwd = nn.ModuleList([nn.Conv2d(channels, channels, ks, padding=pad) for _ in range(iters)])
        self.o = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[self.axis]
        shifts = [max(1, length // 2 ** (self.iters - i)) for i in range(self.iters)]
        h = x
        for shift, conv in zip(shifts, self.fwd):
            h = h + F.relu(conv(torch.roll(h, -shift, self.axis)))
        for shift, conv in zip(shifts, self.bwd):
            h = h + F.relu(conv(torch.roll(h, shift, self.axis)))
        return x + self.o(h)


def _collapse(x: torch.Tensor) -> torch.Tensor:
    """[B, C, A, M] -> [B, (segments + 2) * C, A]: the means of the segments of the last axis, its mean and its max"""
    m = x.shape[-1]
    cuts = [k * m // _SEGMENTS for k in range(_SEGMENTS + 1)]
    parts = [x[..., cuts[k] : max(cuts[k + 1], cuts[k] + 1)].mean(-1) for k in range(_SEGMENTS)]
    return torch.cat([*parts, x.mean(-1), x.amax(-1)], 1)


def _fit(profile: torch.Tensor, up: int) -> torch.Tensor:
    """Repeat a [B, C, A] profile `up` times along A and crop (or pad) it to the 244 positions"""
    if up > 1:
        profile = torch.repeat_interleave(profile, up, 2)
    profile = profile[:, :, :POSITIONS]
    if profile.shape[2] < POSITIONS:
        profile = F.pad(profile, (0, POSITIONS - profile.shape[2]))
    return profile


class _MultiHeadAttention(nn.Module):
    """Multi-head self-attention with separate query, key, value and output projections

    Args:
        d_model: width of the input
        num_heads: number of attention heads
    """

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (d_model // num_heads) ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length, d = x.shape
        q, k, v = (
            proj(x).reshape(b, length, self.num_heads, d // self.num_heads).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        weights = torch.softmax((q * self.scale) @ k.transpose(-1, -2), -1)
        return self.out_proj((weights @ v).transpose(1, 2).reshape(b, length, d))


class _EncoderLayer(nn.Module):
    """Pre-norm transformer encoder layer (self-attention, then a ReLU feed-forward network)

    Args:
        d_model: width of the input
        num_heads: number of attention heads
        dim_feedforward: width of the feed-forward network
    """

    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int) -> None:
        super().__init__()
        self.self_attn = _MultiHeadAttention(d_model, num_heads)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        return x + self.linear2(F.relu(self.linear1(self.norm2(x))))


class _DeltaFusion(nn.Module):
    """Adds to every position a projection of the mean over all positions"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mt = nn.Linear(channels, channels)
        self.pt = nn.Linear(channels, channels)
        self.fu = nn.Linear(channels, channels)

    def forward(self, mean: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        return self.fu(self.mt(mean).unsqueeze(1) + self.pt(points))


class _Branch(nn.Module):
    """One axis of the splitter: a 1D encoder over the 244 positions, a separator logit at each position and,
    optionally, the logits of the number of lines

    Args:
        in_channels: number of channels of the input profile
        d_model: width of the encoder
        num_counts: number of classes of the count head (None for no count head)
    """

    def __init__(self, in_channels: int, d_model: int = 192, num_counts: int | None = None) -> None:
        super().__init__()
        self.inp = nn.Conv1d(in_channels, d_model, 1)
        self.fuse = _DeltaFusion(d_model)
        self.dws = nn.ModuleList([nn.Conv1d(d_model, d_model, 5, padding=2, groups=d_model) for _ in range(3)])
        self.pws = nn.ModuleList([nn.Conv1d(d_model, d_model, 1) for _ in range(3)])
        self.tf = nn.ModuleList([_EncoderLayer(d_model, 6, 2 * d_model) for _ in range(3)])
        # Sinusoidal position encoding, built in float32 as during training
        pe = np.zeros((POSITIONS, d_model), np.float32)
        pos = np.arange(POSITIONS)[:, None].astype(np.float32)
        div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = np.sin(pos * div), np.cos(pos * div)
        self.register_buffer("pe", torch.from_numpy(pe), persistent=False)
        self.bnd = nn.Linear(d_model, 1)
        self.cnt = (
            nn.Sequential(nn.Linear(2 * d_model + 4, d_model), nn.GELU(), nn.Linear(d_model, num_counts))
            if num_counts
            else None
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.inp(x).transpose(1, 2)
        h = (h + self.fuse(h.mean(1), h)).transpose(1, 2)
        for dw, pw in zip(self.dws, self.pws):
            h = F.gelu(pw(dw(h))) + h
        h = h.transpose(1, 2) + self.pe
        for layer in self.tf:
            h = layer(h)
        logits = self.bnd(h).squeeze(-1)
        if self.cnt is None:
            return logits, None
        # The count reads the mean, a separator-weighted pooling and soft statistics of the separator probabilities
        p = torch.sigmoid(logits)
        pooled = (h * (p / p.sum(1, keepdim=True).clamp(min=1e-6)).unsqueeze(-1)).sum(1)
        soft = torch.stack([p.sum(1), p.amax(1), p.mean(1), (p > 0.5).to(p.dtype).sum(1)], 1)
        return logits, self.cnt(torch.cat([h.mean(1), pooled, soft], 1))


class _Splitter(nn.Module):
    """The splitter of LynxTSR: a separator logit at each of the 244 row positions and 244 column positions, and the
    number of columns. Each neck level is downsampled and messaged (RESA) along one axis, collapsed into a profile
    indexed by the other axis and brought to the 244 positions; the rows also read the stem map, the columns a vote
    map scored on the finest level.

    Args:
        channels: number of channels of the neck levels
        stem_channels: number of channels of the stem map
        num_col_counts: number of classes of the column count
    """

    def __init__(self, channels: int = 96, stem_channels: int = 32, num_col_counts: int = 64) -> None:
        super().__init__()
        width = (_SEGMENTS + 2) * channels
        self.tap_proj = nn.Conv2d(stem_channels, channels, 1)
        self.colvote = nn.Conv2d(channels, 1, 1)
        self.resa_row = nn.ModuleList([_RESA(channels, axis=3) for _ in _ROW_UPS])
        self.resa_col = nn.ModuleList([_RESA(channels, axis=2) for _ in _COL_UPS])
        self.row = _Branch(width * len(_ROW_UPS))
        self.col = _Branch(width * len(_COL_UPS) + _SEGMENTS + 2, num_counts=num_col_counts)

    def _row_profile(self, feats: list[torch.Tensor]) -> torch.Tensor:
        levels = [*feats[:4], self.tap_proj(feats[4])]
        profiles = []
        for level, up, down, resa in zip(levels, _ROW_UPS, _ROW_DOWNS, self.resa_row):
            if down > 1:
                level = F.avg_pool2d(level, (1, down), (1, down))
            profiles.append(_fit(_collapse(resa(level)), up))
        return torch.cat(profiles, 1)

    def _col_profile(self, feats: list[torch.Tensor]) -> torch.Tensor:
        profiles = []
        for idx, (level, up, down, resa) in enumerate(zip(feats[:4], _COL_UPS, _COL_DOWNS, self.resa_col)):
            if down > 1:
                level = F.avg_pool2d(level, (down, 1), (down, 1))
            level = resa(level)
            if idx == 0:
                vote = torch.sigmoid(self.colvote(level))
            profiles.append(_fit(_collapse(level.transpose(2, 3)), up))
        profiles.append(_fit(_collapse(vote.transpose(2, 3)), 2))
        return torch.cat(profiles, 1)

    def forward(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """feats: the 4 neck levels (strides 4 to 32) and the stem map (stride 2)

        Returns:
            the row separator logits (B, 244), the column separator logits (B, 244) and the column count logits
        """
        row_logits, _ = self.row(self._row_profile(feats))
        col_logits, col_counts = self.col(self._col_profile(feats))
        return row_logits, col_logits, col_counts


class _Merger(nn.Module):
    """The merger of LynxTSR: for every cell of the grid the splitter drew, which neighbours it joins. Each cell is read
    by a 3 x 3 RoIAlign on the two finest neck levels, given its row and column position, and passed through axial
    layers (the cells of each row attend to each other, then the cells of each column).

    Args:
        channels: number of channels of the neck levels
        d_model: width of the cell states
        num_layers: number of (row, column) layer pairs
        max_rows: number of row position embeddings (larger grids reuse the last one)
        max_cols: number of column position embeddings (larger grids reuse the last one)
    """

    def __init__(
        self, channels: int = 96, d_model: int = 128, num_layers: int = 3, max_rows: int = 64, max_cols: int = 40
    ) -> None:
        super().__init__()
        self.max_rows, self.max_cols = max_rows, max_cols
        self.inp = nn.Sequential(nn.LayerNorm(2 * 9 * channels), nn.Linear(2 * 9 * channels, d_model))
        self.rpe = nn.Embedding(max_rows, d_model // 2)
        self.cpe = nn.Embedding(max_cols, d_model // 2)
        self.rows = nn.ModuleList([_EncoderLayer(d_model, 4, 2 * d_model) for _ in range(num_layers)])
        self.cols = nn.ModuleList([_EncoderLayer(d_model, 4, 2 * d_model) for _ in range(num_layers)])
        self.aux = nn.Linear(d_model, 1)
        self.out = nn.Linear(d_model + 1, 4)
        self.row = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1)
        )

    def forward(
        self, f0: torch.Tensor, f1: torch.Tensor, boxes: torch.Tensor, return_aux: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """One table: f0 (1, C, 122, 122) and f1 (1, C, 61, 61) the two finest neck levels, boxes (rows, cols, 4) the
        cells' (x0, y0, x1, y1) on the canvas

        Returns:
            the cell logits (rows, cols, 4: start, joins left, joins up, joins both), the row logits (rows,: the row
            joins the one above entirely) and, with `return_aux`, the auxiliary logits (rows, cols: a cell starts here)
        """
        nr, nc = boxes.shape[0], boxes.shape[1]
        rois = torch.cat([boxes.new_zeros(nr * nc, 1), boxes.reshape(-1, 4)], 1)
        x = torch.cat(
            [
                roi_align(f, rois, 3, spatial_scale=f.shape[-1] / CANVAS, sampling_ratio=2, aligned=True).flatten(1)
                for f in (f0, f1)
            ],
            1,
        )
        # Trained on float16 features: the same rounding here
        h = self.inp(x.to(torch.float16).to(x.dtype)).reshape(nr, nc, -1)
        rows = torch.arange(nr, device=h.device).clamp(max=self.max_rows - 1)
        cols = torch.arange(nc, device=h.device).clamp(max=self.max_cols - 1)
        h = h + torch.cat([self.rpe(rows)[:, None].expand(nr, nc, -1), self.cpe(cols)[None].expand(nr, nc, -1)], -1)
        for row_layer, col_layer in zip(self.rows, self.cols):
            h = row_layer(h)
            h = col_layer(h.transpose(0, 1)).transpose(0, 1)
        aux_logits = self.aux(h)
        cell_logits = self.out(torch.cat([h, torch.sigmoid(aux_logits)], -1))
        if return_aux:
            # The auxiliary head: does a cell start here (trained with the cell head)
            return cell_logits, self.row(h.mean(1)).squeeze(-1), aux_logits.squeeze(-1)
        return cell_logits, self.row(h.mean(1)).squeeze(-1)


def _focal_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, pos_weight: float) -> torch.Tensor:
    """Focal loss (gamma 2) on a position-weighted binary cross-entropy, averaged over the masked positions"""
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=torch.tensor(pos_weight, device=logits.device), reduction="none"
    )
    p = torch.sigmoid(logits)
    pt = p * target + (1 - p) * (1 - target)
    return ((1 - pt) ** 2 * bce * mask).sum() / mask.sum().clamp(min=1)


def _focal_binary(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Binary focal loss (gamma 2) on the labelled entries (labels 0 / 1, -1 left out)"""
    known = labels >= 0
    if not bool(known.any()):
        return logits.sum() * 0.0
    target = labels[known].to(logits.dtype)
    p = torch.sigmoid(logits[known])
    pt = p * target + (1 - p) * (1 - target)
    return ((1 - pt) ** 2 * F.binary_cross_entropy_with_logits(logits[known], target, reduction="none")).mean()


def _focal(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Focal loss (gamma 2) on the labelled cells of a (rows, cols, 4) logit map (labels -1 left out)"""
    known = labels >= 0
    log_p = F.log_softmax(logits[known], -1).gather(1, labels[known][:, None]).squeeze(1)
    return (-((1 - log_p.exp()) ** 2) * log_p).mean()


class LynxTSRResize(Resize):
    """LynxTSR's canvas, in place of `Resize` in the table predictor: the picture scaled to fit 488 x 488 with OpenCV's
    bilinear resize (no antialiasing), placed at the top left, black elsewhere - the canvas LynxTSR was trained and
    released with. On OmniDocBench's 665 tables, the antialiased `Resize` changes the structure LynxTSR reads on 128
    tables (without antialiasing on 22), this canvas on none.

    Args:
        size: the side of the canvas
    """

    def __init__(self, size: int = CANVAS) -> None:
        super().__init__((size, size), preserve_aspect_ratio=True, symmetric_pad=False)

    def _canvas(self, img: torch.Tensor) -> torch.Tensor:
        """(C, H, W) -> (C, size, size)"""
        picture = np.ascontiguousarray(img.permute(1, 2, 0).cpu().numpy())
        h, w = picture.shape[:2]
        ratio = float(self.size[0]) / max(h, w)
        # The training canvas's own rounding: the long side can come out one pixel short
        nh, nw = max(1, int(h * ratio)), max(1, int(w * ratio))
        canvas = np.zeros((*self.size, picture.shape[2]), picture.dtype)
        canvas[:nh, :nw] = cv2.resize(picture, (nw, nh), interpolation=cv2.INTER_LINEAR).reshape(nh, nw, -1)
        return torch.from_numpy(canvas).permute(2, 0, 1)

    def forward(self, sample: Sample) -> Sample:
        img = sample.image
        out = torch.stack([self._canvas(i) for i in img]) if img.ndim == 4 else self._canvas(img)
        return sample.replace(image=out.to(img.device))


class LynxTSR(nn.Module):
    """LynxTSR, table structure recognition in one pass: a splitter predicts every row and column separator at once on a
    488 x 488 canvas (the table at its top left), the cell grid they draw is read by a merger that joins the cells that
    span, and a printer turns its scores into a legal grid (`<https://github.com/torvexlabs/lynxtsr>`_).

    Args:
        feat_extractor: the PP-LCNet backbone serving as feature extractor (returns the stem + 4 stage maps)
        assume_straight_pages: if True, the predictor will fit straight boxes to the cells
        exportable: onnx exportable returns only the splitter's scores and the two neck maps the merger reads
        cfg: the configuration dict of the model
    """

    # The table predictor passes the pages' sizes (`page_shapes`): the table's bottom and right edges on the canvas
    needs_page_shapes = True
    # The normalization the canvases are recovered with (buffers)
    _mean: torch.Tensor
    _std: torch.Tensor

    def __init__(
        self,
        feat_extractor: IntermediateLayerGetter,
        assume_straight_pages: bool = True,
        exportable: bool = False,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.feat_extractor = feat_extractor
        self.neck = CSPPAN([64, 128, 256, 512], 96)
        self.splitter = _Splitter()
        self.merger = _Merger()
        self.postprocessor = LynxTSRPostProcessor(assume_straight_pages)
        self.assume_straight_pages = assume_straight_pages
        self.exportable = exportable
        self.cfg = cfg
        mean, std = (cfg or default_cfgs["lynxtsr"])["mean"], (cfg or default_cfgs["lynxtsr"])["std"]
        self.register_buffer("_mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def from_pretrained(self, path_or_url: str, **kwargs: Any) -> None:
        """Load pretrained parameters onto the model

        Args:
            path_or_url: the path or URL to the model parameters (checkpoint)
            **kwargs: additional arguments to be passed to `doctr.models.utils.load_pretrained_params`
        """
        load_pretrained_params(self, path_or_url, **kwargs)

    def _forward_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feats = self.feat_extractor(x)
        levels = self.neck([feats[str(idx)] for idx in range(1, 5)])
        rows, cols, counts = self.splitter([*levels, feats["0"]])
        return rows, cols, counts, levels[0], levels[1]

    def _canvases(self, x: torch.Tensor) -> np.ndarray:
        """The canvases as uint8 BGR pictures (B, 488, 488, 3), recovered exactly from the normalized input"""
        pixels = ((x.float() * self._std + self._mean) * 255).round().clamp(0, 255).to(torch.uint8)
        return np.ascontiguousarray(pixels.flip(1).permute(0, 2, 3, 1).cpu().numpy())

    @staticmethod
    def _extents(canvases: np.ndarray, page_shapes: list[tuple[int, int]] | None) -> list[tuple[float, float]]:
        """The pictures' height and width on the canvas: exact from the page shapes, else where the padding starts"""
        if page_shapes is not None:
            return [(h * CANVAS / max(h, w), w * CANVAS / max(h, w)) for h, w in page_shapes]
        extents = []
        for canvas in canvases:
            ink = canvas.any(-1)
            rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
            extents.append((float(rows[-1] + 1) if len(rows) else 1.0, float(cols[-1] + 1) if len(cols) else 1.0))
        return extents

    @torch.no_grad()
    def _postprocess(
        self,
        x: torch.Tensor,
        maps: tuple[torch.Tensor, ...],
        page_shapes: list[tuple[int, int]] | None,
    ) -> list[dict[str, Any]]:
        rows, cols, counts, f0, f1 = maps
        canvases = self._canvases(x)
        extents = self._extents(canvases, page_shapes)
        rows_, cols_, counts_ = (t.float().cpu().numpy() for t in (rows, cols, counts))
        preds = []
        for idx, (canvas, extent) in enumerate(zip(canvases, extents)):
            xe, ye = self.postprocessor.cuts(rows_[idx], cols_[idx], int(counts_[idx].argmax()), canvas, extent)
            nr, nc = len(ye) - 1, len(xe) - 1
            if nr * nc > MAX_CELLS:
                grid, kept_rows, kept_cols, probs = np.zeros((nr, nc), np.int64), list(range(nr)), list(range(nc)), None
            else:
                boxes = torch.from_numpy(cell_boxes(xe, ye)).to(device=f0.device, dtype=f0.dtype)
                cell_logits, row_logits = self.merger(f0[idx : idx + 1], f1[idx : idx + 1], boxes)
                cell_logits, row_logits = cell_logits.float().cpu().numpy(), row_logits.float().cpu().numpy()
                grid, kept_rows, kept_cols = printer(cell_logits, row_logits)
                e = np.exp(cell_logits - cell_logits.max(-1, keepdims=True))
                probs = (e / e.sum(-1, keepdims=True))[..., START]
            preds.append(self.postprocessor.cells(grid, kept_rows, kept_cols, xe, ye, probs))
        return preds

    def forward(
        self,
        x: torch.Tensor,
        target: list[dict[str, np.ndarray]] | None = None,
        return_model_output: bool = False,
        return_preds: bool = False,
        page_shapes: list[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """x: (B, 3, 488, 488) tables resized to fit the canvas at its top left and normalized; page_shapes: the
        (height, width) of the original pictures, for the exact position of the table's bottom and right edges"""
        maps = self._forward_maps(x)
        if self.exportable:
            return dict(zip(("rows", "cols", "counts", "f0", "f1"), maps))

        out: dict[str, Any] = {}
        if return_model_output:
            out["out_map"] = dict(zip(("rows", "cols", "counts"), maps[:3]))

        if return_preds or target is None:
            # Disable for torch.compile compatibility (the cuts and the printer are numpy)
            @torch.compiler.disable
            def _postprocess(x, maps, page_shapes):
                return self._postprocess(x, maps, page_shapes)

            out["preds"] = _postprocess(x, maps, page_shapes)

        if target is not None:
            # Disable for torch.compile compatibility (the targets and the merger's grids are built with numpy)
            @torch.compiler.disable
            def _compute_loss(x, maps, target):
                return self.compute_loss(x, maps, target)

            out["loss"] = _compute_loss(x, maps, target)

        return out

    def compute_loss(
        self, x: torch.Tensor, maps: tuple[torch.Tensor, ...], target: list[dict[str, np.ndarray]]
    ) -> torch.Tensor:
        """The losses of the LynxTSR paper. The splitter's rows: no firing on the background and exactly one firing in
        each zone between two rows (SEMv3's loss, CTC over the zone); its columns: a focal loss on the column points and
        the cross-entropy of the column count. The merger is trained on the splitter's predicted grids, its labels built
        by matching them to the true table: a focal loss on the cells' codes, the cross-entropy of the auxiliary head (a
        cell starts here) and a focal loss on the rows that join the row above. The merger reads the neck's maps without
        passing its gradient back to them. The paper's wrap term needs the text lines inside each cell, which docTR's
        labels do not hold: it is left out.

        Args:
            x: the normalized canvases (B, 3, 488, 488)
            maps: the model's maps (`_forward_maps`)
            target: per table, {"cells": (N, 4) boxes or (N, 4, 2) corners relative to the canvas, "logic": (N, 4)}

        Returns:
            the loss
        """
        rows, cols, counts, f0, f1 = maps
        device = rows.device
        canvases = self._canvases(x)
        extents = self._extents(canvases, None)
        targets = [build_target(t, extent) for t, extent in zip(target, extents)]

        def stack(key: str) -> torch.Tensor:
            return torch.from_numpy(np.stack([t[key] for t in targets])).to(device=device, dtype=rows.dtype)

        # Splitter, rows: no firing on the background, exactly one firing in each zone
        background = stack("background")
        loss = (F.softplus(rows) * background).sum() / background.sum().clamp(min=1)
        zones = [(b, j0, j1) for b, t in enumerate(targets) for j0, j1 in t["zones"]]
        if zones:
            length = max(j1 - j0 for _, j0, j1 in zones)
            index = torch.tensor(
                [[b * POSITIONS + min(j, j1 - 1) for j in range(j0, j0 + length)] for b, j0, j1 in zones], device=device
            )
            picked = rows.reshape(-1)[index]
            # Two symbols per position: the blank (no separator) and the separator
            log_probs = torch.stack([F.logsigmoid(-picked), F.logsigmoid(picked)], -1).transpose(0, 1).float()
            n = len(zones)
            ctc = F.ctc_loss(
                log_probs,
                torch.ones((n, 1), dtype=torch.long, device=device),
                torch.tensor([j1 - j0 for _, j0, j1 in zones], device=device),
                torch.ones(n, dtype=torch.long, device=device),
                blank=0,
                reduction="none",
                zero_infinity=True,
            )
            loss = loss + ctc.mean()
        # Splitter, columns: the column points and the column count
        loss = loss + _focal_bce(cols, stack("col_points"), stack("col_mask"), pos_weight=10.0)
        n_cols = torch.tensor([min(t["n_cols"], counts.shape[1] - 1) for t in targets], device=device)
        loss = loss + 0.1 * F.cross_entropy(counts, n_cols)

        # Merger, on the splitter's predicted grids
        rows_, cols_, counts_ = (t.detach().float().cpu().numpy() for t in (rows, cols, counts))
        merger_losses = []
        for idx, (canvas, tgt) in enumerate(zip(canvases, targets)):
            xe, ye = self.postprocessor.cuts(rows_[idx], cols_[idx], int(counts_[idx].argmax()), canvas, tgt["extent"])
            if (len(ye) - 1) * (len(xe) - 1) > MAX_CELLS:
                continue
            codes, row_labels = merger_labels(xe, ye, tgt)
            if not (codes >= 0).any():
                continue
            boxes = torch.from_numpy(cell_boxes(xe, ye)).to(device=f0.device, dtype=f0.dtype)
            cell_logits, row_logits, aux_logits = self.merger(
                f0[idx : idx + 1].detach(), f1[idx : idx + 1].detach(), boxes, return_aux=True
            )
            labels = torch.from_numpy(codes).to(device)
            known = labels >= 0
            starts = (labels[known] == START).to(aux_logits.dtype)
            merger_losses.append(
                _focal(cell_logits, labels)
                + 0.5 * F.binary_cross_entropy_with_logits(aux_logits[known], starts)
                + _focal_binary(row_logits, torch.from_numpy(row_labels).to(device))
            )
        if merger_losses:
            loss = loss + torch.stack(merger_losses).mean()
        return loss


def _lynxtsr(
    arch: str,
    pretrained: bool,
    backbone_fn: Callable[..., nn.Module],
    pretrained_backbone: bool = False,
    **kwargs: Any,
) -> LynxTSR:
    pretrained_backbone = pretrained_backbone and not pretrained
    backbone = backbone_fn(pretrained_backbone)
    # The stem and the 4 stages
    feat_extractor = IntermediateLayerGetter(backbone, {str(idx): str(idx) for idx in range(5)})

    model = LynxTSR(feat_extractor, cfg=default_cfgs[arch], **kwargs)
    # Load pretrained parameters
    if pretrained:
        model.from_pretrained(default_cfgs[arch]["url"], ignore_keys=None)

    return model


def lynxtsr(pretrained: bool = False, **kwargs: Any) -> LynxTSR:
    """LynxTSR from `"LynxTSR: An 11.9M-Parameter Table Structure Recognizer That Holds Up Away From Its Training Data"
    <https://github.com/torvexlabs/lynxtsr>`_, with a PP-LCNet x1.0 backbone, matching the released model.

    >>> import torch
    >>> from doctr.models import lynxtsr
    >>> model = lynxtsr(pretrained=False)
    >>> out = model(torch.rand((1, 3, 488, 488), dtype=torch.float32), return_preds=True)

    Args:
        pretrained: boolean, True if model is pretrained
        **kwargs: keyword arguments of the LynxTSR architecture

    Returns:
        A LynxTSR model with a PP-LCNet x1.0 backbone
    """
    return _lynxtsr("lynxtsr", pretrained, pplcnet_x1_0, **kwargs)
