import pytest
import torch
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

from doctr.models.modules.layers import AdaptiveAvgPool2d
from doctr.models.modules.layers.pytorch import _deform_conv2d
from doctr.models.modules.transformer import dot_product_attention


def _reference_attention(q, k, v, scale, attn_mask=None):
    scores = (q @ k.transpose(-2, -1)) * scale
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf"))
    return scores.softmax(-1) @ v


@pytest.mark.parametrize(
    "q_len, k_len",
    [
        [8, 8],  # explicit attention weights
        [128, 32],  # fused kernels (from FUSED_ATTENTION_MIN_SIZE attention weights on)
        [256, 256],
    ],
)
@pytest.mark.parametrize("masked", [False, True])
def test_dot_product_attention(q_len, k_len, masked):
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 3, q_len, 16), torch.randn(2, 3, k_len, 16), torch.randn(2, 3, k_len, 16)
    attn_mask = None
    if masked:
        # True on the keys to attend to: the last quarter of the keys of the second sample are masked
        attn_mask = torch.ones(2, 1, 1, k_len, dtype=torch.bool)
        attn_mask[1, ..., -(k_len // 4) :] = False
    out = dot_product_attention(q, k, v, 16**-0.5, attn_mask=attn_mask)
    assert out.shape == (2, 3, q_len, 16)
    assert torch.allclose(out, _reference_attention(q, k, v, 16**-0.5, attn_mask), atol=1e-5)
    # Dropout on the attention weights (training)
    out = dot_product_attention(q, k, v, 16**-0.5, attn_mask=attn_mask, dropout_p=0.5)
    assert out.shape == (2, 3, q_len, 16) and torch.isfinite(out).all()


@pytest.mark.parametrize(
    "input_shape, output_size",
    [
        [(2, 8, 256, 2), (256, 1)],  # windows of a single size (ViP head)
        [(2, 8, 8, 12), (4, 3)],
        [(2, 8, 7, 5), (3, 2)],  # windows of different sizes
    ],
)
def test_adaptive_avg_pool2d(input_shape, output_size):
    x = torch.randn(input_shape, requires_grad=True)
    out = AdaptiveAvgPool2d(output_size)(x)
    assert out.shape == (*input_shape[:2], *output_size)
    assert torch.allclose(out, F.adaptive_avg_pool2d(x, output_size), atol=1e-6)
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape


@pytest.mark.parametrize(
    "stride, padding, dilation",
    [
        [1, 1, 1],
        [2, 1, 1],
        [1, 2, 2],
    ],
)
def test_deform_conv2d(stride, padding, dilation):
    torch.manual_seed(0)
    x = torch.randn(2, 8, 11, 13)
    weight, bias = torch.randn(4, 8, 3, 3) * 0.1, torch.randn(4)
    ho = (11 + 2 * padding - dilation * 2 - 1) // stride + 1
    wo = (13 + 2 * padding - dilation * 2 - 1) // stride + 1
    offset, mask = torch.randn(2, 18, ho, wo) * 2, torch.rand(2, 9, ho, wo)
    args = ((stride, stride), (padding, padding), (dilation, dilation))
    out = _deform_conv2d(x, offset, weight, bias, *args, mask)
    ref = deform_conv2d(x, offset, weight, bias, *args, mask=mask)
    assert out.shape == ref.shape == (2, 4, ho, wo)
    assert torch.allclose(out, ref, atol=1e-4)
