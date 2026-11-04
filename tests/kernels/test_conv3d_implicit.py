#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Correctness test for the bf16 implicit-GEMM conv3d kernel.

Compares ``conv3d_implicit`` against ``torch.nn.functional.conv3d`` on
NCDHW/OIDHW bf16 inputs across stride/padding and M%TILE_M / K%TILE_N tail paths.
Any channel count and spatial extent is supported.
"""

import pytest
import torch
import torch.nn.functional as F

from flydsl.runtime.device import get_rocm_arch
from kernels.conv.conv3d_implicit import conv3d_implicit

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

_ARCH = get_rocm_arch()
# mfma_f32_16x16x32_bf16 is only available on CDNA4 (gfx95x)
_skip_non_cdna4 = pytest.mark.skipif(
    not (isinstance(_ARCH, str) and _ARCH.startswith("gfx95")),
    reason=f"conv3d BF16 needs mfma_f32_16x16x32_bf16 (CDNA4 gfx95x), got {_ARCH}",
)


# (N, C, T, H, W, K), kernel 3x3x3. Covers stride/padding and tile-tail paths.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "n,c,t,h,w,k,stride,padding",
    [
        (1, 32, 8, 16, 16, 64, 1, 0),
        (1, 32, 9, 17, 17, 96, 1, 1),
        (2, 64, 6, 18, 18, 192, 1, 1),
        (1, 32, 10, 20, 20, 64, 2, 1),
        # Partial K-tile: C=16 -> CRS=432, 432 % TILE_K(32) = 16 (masked).
        (1, 16, 6, 16, 20, 16, 1, 1),
        (1, 16, 4, 12, 16, 384, 1, 1),
        (1, 3, 4, 12, 12, 32, 1, 1),
        (1, 12, 4, 12, 12, 32, 1, 1),
        (2, 5, 4, 10, 14, 48, 1, 1),
        (1, 6, 3, 11, 11, 32, 1, 1),
    ],
)
def test_conv3d_vs_torch(n, c, t, h, w, k, stride, padding):
    torch.manual_seed(2000 + h + w + k)
    x = torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, c, 3, 3, 3), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((k,), device="cuda", dtype=torch.float32)

    y = conv3d_implicit(x, weight, bias=bias, stride=stride, padding=padding)
    y_ref = F.conv3d(x, weight, bias=bias.to(torch.bfloat16), stride=stride, padding=padding)
    torch.cuda.synchronize()

    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


@_skip_non_cdna4
@pytest.mark.parametrize(
    "kernel_shape,padding",
    [
        ((1, 3, 3), (0, 1, 1)),
        ((3, 1, 1), (1, 0, 0)),
    ],
)
def test_conv3d_factorized_filters_vs_torch(kernel_shape, padding):
    """Cover the spatial-only and temporal-only filter dispatch paths."""
    torch.manual_seed(3100 + sum(kernel_shape))
    n, c, t, h, w, k = 1, 64, 6, 18, 20, 128
    x = torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, c, *kernel_shape), device="cuda", dtype=torch.bfloat16)

    y = conv3d_implicit(x, weight, stride=1, padding=padding)
    y_ref = F.conv3d(x, weight, stride=1, padding=padding)
    torch.cuda.synchronize()

    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


@_skip_non_cdna4
@pytest.mark.parametrize("c", [16, 64])
def test_conv3d_runtime_k_loop_short_problems(c):
    """Exercise one- and two-K-tile runtime-pipeline epilogues."""
    torch.manual_seed(3200 + c)
    n, t, h, w, k = 1, 3, 8, 8, 64
    x = torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, c, 1, 1, 1), device="cuda", dtype=torch.bfloat16)

    y = conv3d_implicit(x, weight)
    y_ref = F.conv3d(x, weight)
    torch.cuda.synchronize()

    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


# Tile-size sweep: each forced (TILE_M, TILE_N, WAVE_M, WAVE_N) must stay correct.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "tile",
    [
        (128, 128, 2, 4),  # default
        (128, 256, 2, 4),
        (256, 128, 2, 4),
        (256, 256, 2, 4),
        (256, 256, 4, 4),
        (128, 128, 4, 2),
        (64, 128, 1, 4),
        (64, 64, 2, 2),
    ],
)
def test_conv3d_tile_configs(tile):
    torch.manual_seed(4000 + sum(tile))
    n, c, t, h, w, k, stride, padding = 2, 64, 6, 18, 18, 192, 1, 1
    x = torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, c, 3, 3, 3), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((k,), device="cuda", dtype=torch.float32)

    y = conv3d_implicit(x, weight, bias=bias, stride=stride, padding=padding, tile=tile)
    y_ref = F.conv3d(x, weight, bias=bias.to(torch.bfloat16), stride=stride, padding=padding)
    torch.cuda.synchronize()

    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


@_skip_non_cdna4
def test_conv3d_autotune(tmp_path, monkeypatch):
    monkeypatch.setenv("FLYDSL_AUTOTUNE_CACHE_DIR", str(tmp_path / "at"))
    from kernels.conv import conv3d_autotune

    conv3d_autotune._MEM_CACHE.clear()
    # Every BF16 tile is checked immediately above.  The autotune integration
    # only needs representative tile extremes while retaining every WGM value;
    # sweeping the full 8 x 3 product recompiles already-covered kernels.
    monkeypatch.setattr(
        conv3d_autotune,
        "BF16_CANDIDATES",
        [(128, 128, 2, 4), (64, 64, 2, 2)],
    )

    torch.manual_seed(4242)
    # Match test_conv3d_tile_configs so its WGM=1 compilations are reusable.
    n, c, t, h, w, k = 2, 64, 6, 18, 18, 192
    x = torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, c, 3, 3, 3), device="cuda", dtype=torch.bfloat16)

    y = conv3d_implicit(x, weight, stride=1, padding=1, autotune=True)
    y_ref = F.conv3d(x, weight, stride=1, padding=1)
    torch.cuda.synchronize()
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)

    # A tile was chosen and persisted; the second call must hit the cache.
    assert len(conv3d_autotune._MEM_CACHE) == 1
    calls = {"n": 0}
    orig = conv3d_autotune.do_bench

    def _counting(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    monkeypatch.setattr(conv3d_autotune, "do_bench", _counting)
    y2 = conv3d_implicit(x, weight, stride=1, padding=1, autotune=True)
    torch.cuda.synchronize()
    assert torch.allclose(y2, y_ref, rtol=2e-2, atol=2e-2)
    assert calls["n"] == 0  # cached, no re-benchmark


# 2D conv via the depth-1 degenerate path through the 3D kernel.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "kernel_shape,stride,padding",
    [
        ((3, 3), 1, 1),
        ((1, 1), 1, 0),  # 1x1 -> temporal_only_fast-style vectorized epilogue
        ((5, 5), 1, 2),
        ((3, 3), 2, 1),
    ],
)
def test_conv2d_vs_torch(kernel_shape, stride, padding):
    torch.manual_seed(5000 + sum(kernel_shape) + stride + padding)
    n, c, h, w, k = 2, 64, 24, 28, 128
    x = torch.randn((n, c, h, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, c, *kernel_shape), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((k,), device="cuda", dtype=torch.float32)

    y = conv3d_implicit(x, weight, bias=bias, stride=stride, padding=padding)
    y_ref = F.conv2d(x, weight, bias=bias.to(torch.bfloat16), stride=stride, padding=padding)
    torch.cuda.synchronize()

    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


# Unaligned channel counts and spatial extents.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "c,h,w,k,kernel_shape,stride,padding",
    [
        (3, 32, 32, 64, (3, 3), 1, 1),
        (3, 24, 28, 32, (7, 7), 2, 3),
        (1, 24, 24, 32, (3, 3), 1, 1),
        (12, 16, 16, 32, (3, 3), 1, 1),
        (64, 33, 33, 64, (3, 3), 2, 0),
        (128, 17, 17, 64, (3, 3), 2, 0),
        (6, 21, 21, 32, (3, 3), 1, 1),
    ],
)
def test_conv2d_unaligned_channels_and_spatial(c, h, w, k, kernel_shape, stride, padding):
    torch.manual_seed(7000 + c + h + k)
    x = torch.randn((1, c, h, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, c, *kernel_shape), device="cuda", dtype=torch.bfloat16)

    y = conv3d_implicit(x, weight, stride=stride, padding=padding)
    y_ref = F.conv2d(x, weight, stride=stride, padding=padding)
    torch.cuda.synchronize()

    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


# The transpose needs C aligned to the vector width; S may be anything.
@_skip_non_cdna4
@pytest.mark.parametrize("c", [8, 16, 64, 512])
@pytest.mark.parametrize("h,w", [(3, 3), (5, 5), (17, 15), (33, 33), (8, 8)])
def test_transpose_unaligned_spatial(c, h, w):
    from kernels.conv.conv3d_implicit import _ncdhw_to_ndhwc

    torch.manual_seed(8000 + c + h * w)
    x = torch.randn((1, c, 1, h, w), device="cuda", dtype=torch.bfloat16)

    got = _ncdhw_to_ndhwc(x, torch.cuda.current_stream())
    torch.cuda.synchronize()

    assert torch.equal(got, x.permute(0, 2, 3, 4, 1).contiguous())


# 1D conv via the depth/height-1 degenerate path through the 3D kernel.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "s,stride,padding",
    [
        (3, 1, 1),
        (1, 1, 0),
        (5, 2, 2),
    ],
)
def test_conv1d_vs_torch(s, stride, padding):
    torch.manual_seed(6000 + s + stride + padding)
    n, c, w, k = 2, 64, 96, 128
    x = torch.randn((n, c, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, c, s), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((k,), device="cuda", dtype=torch.float32)

    y = conv3d_implicit(x, weight, bias=bias, stride=stride, padding=padding)
    y_ref = F.conv1d(x, weight, bias=bias.to(torch.bfloat16), stride=stride, padding=padding)
    torch.cuda.synchronize()

    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


_CONV_REF = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
_LAYOUTS = {1: ("NCW", "NWC"), 2: ("NCHW", "NHWC"), 3: ("NCDHW", "NDHWC")}


def _to_channels_last(t):
    return t.permute(0, *range(2, t.dim()), 1).contiguous()


def _from_channels_last(t):
    return t.permute(0, t.dim() - 1, *range(1, t.dim() - 1))


# C/groups == 1 runs the direct depthwise kernel instead of the implicit GEMM.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "x_shape,k,kernel_shape,stride,padding,dilation",
    [
        ((1, 16, 4811), 16, (12,), 2, 0, 1),
        ((2, 24, 1603), 24, (12,), 2, 5, 1),
        ((1, 32, 777), 32, (5,), 1, 4, 2),
        ((1, 8, 500), 16, (7,), 1, 3, 1),  # channel multiplier 2
        ((2, 32, 33, 47), 32, (3, 3), 1, 1, 1),
        ((1, 64, 64, 64), 64, (3, 3), 2, 1, 1),
        ((1, 48, 30, 30), 48, (7, 7), 1, 3, 1),
        ((1, 16, 5, 12, 13), 16, (3, 3, 3), 1, 1, 1),
    ],
)
@pytest.mark.parametrize("channels_last", [False, True])
def test_conv_depthwise_vs_torch(x_shape, k, kernel_shape, stride, padding, dilation, channels_last):
    torch.manual_seed(9000 + sum(x_shape) + k)
    rank = len(kernel_shape)
    c = x_shape[1]
    x = torch.randn(x_shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, 1, *kernel_shape), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((k,), device="cuda", dtype=torch.float32)
    layout = _LAYOUTS[rank][int(channels_last)]

    y = conv3d_implicit(
        _to_channels_last(x) if channels_last else x,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=c,
        input_layout=layout,
        output_layout=layout,
    )
    y_ref = _CONV_REF[rank](
        x, weight, bias=bias.to(torch.bfloat16), stride=stride, padding=padding, dilation=dilation, groups=c
    )
    torch.cuda.synchronize()

    if channels_last:
        y = _from_channels_last(y)
    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


# Stride == filter with a C the gather would pad: one GEMM over the patches.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "x_shape,k,kernel_shape",
    [
        ((64, 3, 2, 14, 14), 128, (2, 14, 14)),  # one patch per sample
        ((1, 3, 112, 112), 256, (14, 14)),
        ((2, 3, 115, 113), 64, (14, 14)),  # trailing rows that fit no patch
        ((1, 5, 3, 16, 18), 32, (1, 2, 2)),
    ],
)
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_conv_patch_gemm_vs_torch(x_shape, k, kernel_shape, channels_last, has_bias):
    torch.manual_seed(9500 + sum(x_shape) + k)
    rank = len(kernel_shape)
    x = torch.randn(x_shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, x_shape[1], *kernel_shape), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((k,), device="cuda", dtype=torch.bfloat16) if has_bias else None
    layout = _LAYOUTS[rank][int(channels_last)]

    y = conv3d_implicit(
        _to_channels_last(x) if channels_last else x,
        weight,
        bias=bias,
        stride=kernel_shape,
        input_layout=layout,
        output_layout=layout,
    )
    y_ref = _CONV_REF[rank](x, weight, bias=bias, stride=kernel_shape)
    torch.cuda.synchronize()

    if channels_last:
        y = _from_channels_last(y)
    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


# One input channel in 1-D: the windows are a strided view, so one GEMM.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "n,w,k,s,stride,padding",
    [
        (2, 8059, 514, 512, 80, 0),
        (2, 1000, 64, 7, 1, 3),
        (1, 999, 33, 4, 2, 1),
    ],
)
@pytest.mark.parametrize("channels_last", [False, True])
def test_conv1d_single_channel_vs_torch(n, w, k, s, stride, padding, channels_last):
    torch.manual_seed(9700 + w + k)
    x = torch.randn((n, 1, w), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, 1, s), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((k,), device="cuda", dtype=torch.float32)
    layout = "NWC" if channels_last else "NCW"

    y = conv3d_implicit(
        _to_channels_last(x) if channels_last else x,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        input_layout=layout,
        output_layout=layout,
    )
    y_ref = F.conv1d(x, weight, bias=bias.to(torch.bfloat16), stride=stride, padding=padding)
    torch.cuda.synchronize()

    if channels_last:
        y = _from_channels_last(y)
    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


# Split-K over tiles that do not divide the problem: the masked tail partials
# must not land in the workspace, and the reduction must cover a ragged y.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "x_shape,k,kernel_shape,groups,tile,splitk",
    [
        ((1, 256, 160), 96, (3,), 1, (64, 64, 2, 2), 4),  # M and N tails
        ((1, 512, 126, 16), 16, (3, 3), 1, (32, 32, 1, 2), 8),  # N tail only
        ((1, 128, 37, 29), 48, (3, 3), 2, (64, 64, 2, 2), 2),  # grouped N tail
        ((2, 64, 37), 21, (3,), 1, (32, 32, 1, 2), 3),  # two samples, y not a multiple of 8
    ],
)
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("channels_last", [False, True])
def test_conv_splitk_tile_tails(x_shape, k, kernel_shape, groups, tile, splitk, has_bias, channels_last):
    torch.manual_seed(9900 + sum(x_shape) + k)
    rank = len(kernel_shape)
    x = torch.randn(x_shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, x_shape[1] // groups, *kernel_shape), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((k,), device="cuda", dtype=torch.float32) if has_bias else None
    layout = _LAYOUTS[rank][int(channels_last)]

    y = conv3d_implicit(
        x,
        weight,
        bias=bias,
        padding=1,
        groups=groups,
        tile=tile,
        splitk=splitk,
        output_layout=layout,
    )
    y_ref = _CONV_REF[rank](x, weight, bias=None if bias is None else bias.to(torch.bfloat16), padding=1, groups=groups)
    torch.cuda.synchronize()

    if channels_last:
        y = _from_channels_last(y)
    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=5e-2)


# 1x1 with a bias runs as gemm_a16w16 with the bias fused; the rest stays on torch.matmul.
@_skip_non_cdna4
@pytest.mark.parametrize(
    "x_shape,k",
    [
        ((1, 64, 32, 32), 64),  # 64x64 config: the grid is too small for more
        ((1, 64, 128, 128), 256),  # 128x128 config
        ((2, 128, 24, 40), 96),  # one GEMM per sample
        ((1, 128, 128, 256), 512),  # 256x256 half-tile-interleaved config
        ((1, 128, 4, 16, 18), 256),  # 3-D
        ((1, 64, 15, 15), 64),  # D*H*W not a multiple of 8: NCHW stays on torch.matmul
        ((1, 48, 16, 16), 64),  # C not whole K tiles: NCHW pads K, NHWC stays on torch.matmul
        ((1, 96, 64, 128), 192),  # padded K, 128x128 config
        ((1, 96, 128, 256), 256),  # padded K, 256x256 half-tile-interleaved config
        ((2, 16, 4, 8, 16), 16),  # padded K, one GEMM per sample
    ],
)
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_conv1x1_vs_torch(x_shape, k, channels_last, has_bias):
    torch.manual_seed(9990 + sum(x_shape) + k)
    rank = len(x_shape) - 2
    x = torch.randn(x_shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, x_shape[1], *(1,) * rank), device="cuda", dtype=torch.bfloat16) * 0.1
    bias = torch.randn((k,), device="cuda", dtype=torch.bfloat16) if has_bias else None
    layout = _LAYOUTS[rank][int(channels_last)]

    y = conv3d_implicit(
        _to_channels_last(x) if channels_last else x,
        weight,
        bias=bias,
        input_layout=layout,
        output_layout=layout,
    )
    y_ref = _CONV_REF[rank](x, weight, bias=bias)
    torch.cuda.synchronize()

    if channels_last:
        y = _from_channels_last(y)
    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)


# Convolutions whose GEMM fills the device run on gemm_a16w16 with the input
# gathered im2col-style; check both orientations (A for NDHWC out, B for NCDHW).
@_skip_non_cdna4
@pytest.mark.parametrize(
    "x_shape,k,kernel_shape,stride,padding,dilation",
    [
        ((1, 64, 128, 128), 512, (3, 3), 1, 1, 1),  # 128x128 config (odd K-tile count)
        ((1, 128, 256, 256), 256, (3, 3), 1, 1, 1),  # 256x256 half-tile-interleaved config
        ((1, 128, 256, 256), 512, (3, 3), 2, 1, 1),
        ((1, 128, 256, 256), 512, (3, 3), 2, 2, 2),
        ((1, 128, 4, 64, 64), 512, (3, 3, 3), 1, 1, 1),
    ],
)
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_conv_im2col_gemm_vs_torch(
    monkeypatch, x_shape, k, kernel_shape, stride, padding, dilation, channels_last, has_bias
):
    import kernels.conv.conv3d_implicit as ci

    calls = []
    real_gemm = ci.gemm_a16w16

    def spy(*args, **kwargs):
        calls.append("a" if kwargs.get("im2col_a") else "b" if kwargs.get("im2col_b") else None)
        return real_gemm(*args, **kwargs)

    monkeypatch.setattr(ci, "gemm_a16w16", spy)
    torch.manual_seed(9995 + sum(x_shape) + k + stride)
    rank = len(kernel_shape)
    x = torch.randn(x_shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((k, x_shape[1], *kernel_shape), device="cuda", dtype=torch.bfloat16) * 0.05
    bias = torch.randn((k,), device="cuda", dtype=torch.bfloat16) if has_bias else None
    layout = _LAYOUTS[rank][int(channels_last)]

    y = conv3d_implicit(
        _to_channels_last(x) if channels_last else x,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        input_layout=layout,
        output_layout=layout,
    )
    y_ref = _CONV_REF[rank](x, weight, bias=bias, stride=stride, padding=padding, dilation=dilation)
    torch.cuda.synchronize()

    assert calls == ["a" if channels_last else "b"]
    if channels_last:
        y = _from_channels_last(y)
    assert y.shape == y_ref.shape
    assert torch.allclose(y, y_ref, rtol=2e-2, atol=2e-2)
