"""Bound CPU scratch space while running the released AANet architecture."""

import sys

import torch
import torch.nn.functional as F

from cpu_convolution import bounded_conv3d, limit_cpu_convolution_workspace


class BoundedWeightConv:
    def __init__(self, layer, max_column_bytes):
        self.layer = layer
        self.max_column_bytes = max_column_bytes
        self.weight = F.batch_norm(layer.weight.view(1, layer.out_channels, -1),
                                   None, None, training=True, momentum=0., eps=layer.eps).reshape_as(layer.weight)

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def __call__(self, x):
        return bounded_conv3d(self, x, max_column_bytes=self.max_column_bytes)


class StripedWeightTranspose:
    """The released network uses stride-sized, non-overlapping kernels."""
    def __init__(self, layer):
        assert layer.padding == layer.output_padding == (0,0,0)
        assert layer.kernel_size == layer.stride and layer.dilation == (1,1,1) and layer.groups == 1
        self.layer = layer
        self.weight = F.batch_norm(
            layer.weight.permute(1, 0, 2, 3, 4).reshape(1, layer.out_channels, -1),
            None, None, training=True, momentum=0., eps=layer.eps).permute(1, 0, 2).reshape_as(layer.weight)

    def __call__(self, x):
        y = self.layer
        sz = tuple(size * stride for size, stride in zip(x.shape[-3:], y.stride))
        out = x.new_empty((x.shape[0], y.out_channels, *sz))
        step = y.stride[0]
        for lo in range(0, x.shape[2], 4):
            hi = min(lo + 4, x.shape[2])
            out[:, :, lo * step : hi * step] = F.conv_transpose3d(
                x[:, :, lo:hi], self.weight, y.bias, y.stride, y.padding, y.output_padding, y.groups, y.dilation)
        return out


def load_model(upstream, max_column_bytes=48 * 1024**2):
    sys.path.insert(0, str(upstream))
    from models.AANet import Net
    from models.StdBlocks import StdConv3d, StdConvTranspose3d

    weight_file = upstream / "save_models/aanet.pth"
    model = Net(n_filters=[64,96,128,160], en_blocks=[2,3,3,3], de_blocks=[1,2,2],
                stem_filters=16, aspp_filters=32)
    data = torch.load(weight_file, map_location="cpu", weights_only=True)
    model.load_state_dict(data, strict=True)
    del data
    for layer in model.modules():
        if isinstance(layer, StdConv3d):
            layer.forward = BoundedWeightConv(layer,max_column_bytes)
        elif isinstance(layer, StdConvTranspose3d):
            layer.forward = StripedWeightTranspose(layer)
    return limit_cpu_convolution_workspace(model.eval(), max_column_bytes=max_column_bytes)
