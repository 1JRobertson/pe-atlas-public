"""Limit the dense Conv3d columns buffer in native Apple Silicon CPU inference."""
from functools import partial
from itertools import product
from math import prod
from typing import NamedTuple

import torch
import torch.nn.functional as F


MAX_COLUMN_BYTES = 260 * 1024**2


class AxisBlock(NamedTuple):
    output: slice
    source: slice
    before: int
    after: int


def axis_blocks(input_size, output_size, block_size, stride, padding, receptive_size):
    if block_size == output_size:
        # Leave this axis (and its native convolution padding) intact.
        yield AxisBlock(slice(None), slice(None), 0, 0)
        return
    for start in range(0, output_size, block_size):
        stop = min(start + block_size, output_size)
        first = start * stride - padding
        end = (stop - 1) * stride - padding + receptive_size
        clipped_first = min(input_size, max(0, first))
        clipped_end = min(input_size, max(0, end))
        before = max(0, min(0, end) - first)
        after = max(0, end - max(input_size, first))
        yield AxisBlock(slice(start, stop), slice(clipped_first, clipped_end), before, after)


def bounded_conv3d(layer, input, *, max_column_bytes):
    if input.device.type != "cpu" or input.dtype != torch.float32 or input.ndim not in (4, 5):
        return layer._conv_forward(input, layer.weight, layer.bias)
    volume = input.unsqueeze(0) if input.ndim == 4 else input
    kernel, stride, padding = layer.kernel_size, layer.stride, layer.padding
    field = tuple(d * (k - 1) + 1 for d, k in zip(layer.dilation, kernel))
    shape = tuple((size + 2 * pad - extent) // step + 1
                  for size, pad, extent, step in zip(volume.shape[2:], padding, field, stride))
    # The columns matrix holds one kernel footprint per output position, input
    # channel and batch item. ATen handles a 1x1x1 identity-stride footprint directly.
    bytes_per_position = volume.element_size() * volume.shape[0] * volume.shape[1] * prod(kernel)
    direct = kernel == stride == (1, 1, 1) and padding == (0, 0, 0)
    if min(shape) <= 0 or direct or prod(shape) * bytes_per_position <= max_column_bytes:
        return layer._conv_forward(input, layer.weight, layer.bias)
    positions = max(1, max_column_bytes // bytes_per_position)
    width = min(shape[2], positions)
    height = min(shape[1], positions // width)
    depth = min(shape[0], positions // (height * width))
    block = (depth, height, width)
    axes = [axis_blocks(n, out, chunk, s, p, f) for n, out, chunk, s, p, f in
            zip(volume.shape[2:], shape, block, stride, padding, field)]
    native_padding = tuple(p if chunk == out else 0 for chunk, out, p in zip(block, shape, padding))
    output = volume.new_empty((volume.shape[0], layer.out_channels, *shape))
    for z, y, x in product(*axes):
        patch = volume[:, :, z.source, y.source, x.source]
        border = (x.before, x.after, y.before, y.after, z.before, z.after)
        if any(border):
            patch = F.pad(patch, border)
        output[:, :, z.output, y.output, x.output] = F.conv3d(
            patch, layer.weight, layer.bias, stride, native_padding, layer.dilation, layer.groups
        )
    return output.squeeze(0) if input.ndim == 4 else output


def limit_cpu_convolution_workspace(model, max_column_bytes=MAX_COLUMN_BYTES):
    """Split output positions while retaining every original input receptive field."""
    if max_column_bytes <= 0:
        raise ValueError("The CPU convolution workspace must be positive")
    for layer in model.modules():
        if type(layer) is torch.nn.Conv3d and layer.padding_mode == "zeros" and not isinstance(layer.padding, str):
            layer.forward = partial(bounded_conv3d, layer, max_column_bytes=max_column_bytes)
    return model
