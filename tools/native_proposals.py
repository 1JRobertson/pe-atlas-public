"""Find native artery candidates with the frozen Atlas proposal model."""

from pathlib import Path

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

MODELS = Path(__file__).resolve().parents[1] / "models"


def load_parameters(model, pack):
    state = {key: torch.from_numpy(pack[f"parameter.{key}"]) for key in model.state_dict()}
    return model.load_state_dict(state, strict=True)


def conv(a, b, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, dilation, dilation=dilation, bias=False),
                         nn.BatchNorm2d(b), nn.SiLU(inplace=True))


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(2, 12, 2), conv(12, 12))
        self.level2 = nn.Sequential(conv(12, 20, 2), conv(20, 20))
        self.level3 = nn.Sequential(conv(20, 32, 2), conv(32, 32), conv(32, 32, dilation=2))
        self.middle = nn.Sequential(nn.Conv2d(32, 20, 1, bias=False), nn.BatchNorm2d(20))
        self.shallow = nn.Sequential(nn.Conv2d(20, 12, 1, bias=False), nn.BatchNorm2d(12))
        self.merge = conv(12, 12)
        self.head = nn.Conv2d(12, 4, 1)

    def forward(self, x):
        a = self.stem(x)
        b = self.level2(a)
        b = b + F.interpolate(self.middle(self.level3(b)), size=b.shape[2:], mode="nearest")
        a = a + F.interpolate(self.shallow(b), size=a.shape[2:], mode="nearest")
        return self.head(self.merge(a))


@torch.inference_mode()
def slice_proposals(ct, exclusive, amber, pitch):
    """Keep at most two source points per axial section, before reranking."""
    with np.load(MODELS / "atlas-native-proposals.npz", allow_pickle=False) as pack:
        model = Detector().eval()
        load_parameters(model, pack)

    points = []
    _, height, width = ct.shape
    row, column = np.ogrid[:height, :width]
    window = (3, *(1 + 2 * max(1, round(2.3 / step)) for step in pitch[1:]))
    for start in range(0, len(ct), 8):
        stop = min(len(ct), start + 8)
        if not exclusive[start:stop].any():
            continue
        lo, hi = max(0, start - 1), min(len(ct), stop + 1)
        local_ct = np.asarray(ct[lo:hi], dtype=np.float32)
        bright = ndimage.maximum_filter(np.where(exclusive[lo:hi], local_ct, -1024.), size=window)
        hu = torch.from_numpy(np.array(ct[start:stop], dtype=np.float32, order="C"))
        channels = torch.stack(((hu + 850).clamp(0, 1450) / 725 - 1,
                                (hu + 85).clamp(0, 560) / 280 - 1), dim=1)
        for k, prediction in enumerate(model(channels).numpy(), start):
            if not exclusive[k].any():
                continue
            gap = bright[k - lo] - local_ct[k - lo]
            heat = prediction[0] + .4 * prediction[1]
            y, x = np.indices(heat.shape)
            dx, dy = np.tanh(prediction[2:4]) * .5
            iy = np.floor((y + dy) * 2 + .5).astype(int).clip(0, height - 1)
            ix = np.floor((x + dx) * 2 + .5).astype(int).clip(0, width - 1)
            allowed = exclusive[k] & ~amber[k] & (ct[k] >= -170) & (ct[k] <= 230) & (gap >= 32)
            mapped = allowed[iy, ix]
            peak = (heat == ndimage.maximum_filter(heat, size=3)) & mapped
            if not peak.any():
                peak = mapped
            if peak.any():
                best = np.where(peak, heat + .004 * np.clip(gap[iy, ix], 0, 220), -np.inf).argmax()
                y0, x0 = np.unravel_index(best, heat.shape)
                j, i = iy[y0, x0], ix[y0, x0]
                points.append((i, j, k))
                allowed &= ((row - j) * pitch[1]) ** 2 + ((column - i) * pitch[2]) ** 2 >= 9
            if allowed.any():
                upsampled = np.repeat(np.repeat(heat, 2, axis=0), 2, axis=1)[:height, :width]
                score = .004 * np.clip(gap, 0, 220) + .35 * upsampled
                j, i = np.unravel_index(np.where(allowed, score, -np.inf).argmax(), allowed.shape)
                points.append((i, j, k))
    return np.asarray(points, dtype=int).reshape(-1, 3)


def local_peaks(ct, exclusive, amber, pitch):
    """Find additional local dark peaks without a cap per section."""
    bounds = ndimage.find_objects(exclusive, max_label=1)[0]
    if bounds is None:
        return np.empty((0, 3), dtype=int)
    base = np.asarray([s.start for s in bounds])
    artery = exclusive[bounds]
    hu = np.asarray(ct[bounds], dtype=np.float32)
    gap_window = (3, *(2 * max(1, round(2.3 / step)) + 1 for step in pitch[1:]))
    contrast = ndimage.maximum_filter(np.where(artery, hu, -1024.), size=gap_window) - hu
    depth = ndimage.distance_transform_edt(np.pad(artery, 1), sampling=pitch)[1:-1, 1:-1, 1:-1]
    allowed = artery & ~amber[bounds] & (hu >= -25) & (hu <= 230) & (contrast >= 32)
    score = np.where(allowed, np.minimum(contrast, 210) + 24. * np.minimum(depth, 2.).astype(np.float32), -1024.)
    steps = np.floor(1.25 / pitch + 1e-6).astype(int)
    offsets = np.mgrid[tuple(slice(-step, step + 1) for step in steps)]
    footprint = ((offsets.astype(float) * pitch.reshape(3, 1, 1, 1)) ** 2).sum(0) <= 1.25**2 + 1e-6
    mask = allowed & (score == ndimage.maximum_filter(score, footprint=footprint))
    return np.argwhere(mask) + base


def wide_proposals(ct, exclusive, amber, pitch, slab=24):
    halo = int(np.ceil(2. / pitch[0]) + np.floor(1.25 / pitch[0])) + 3
    result = []
    for start in range(0, len(ct), slab):
        stop = min(len(ct), start + slab)
        lo, hi = max(0, start - halo), min(len(ct), stop + halo)
        points = local_peaks(ct[lo:hi], exclusive[lo:hi], amber[lo:hi], pitch)
        points[:, 0] += lo
        result.append(points[(points[:, 0] >= start) & (points[:, 0] < stop), ::-1])
    return np.concatenate(result, axis=0)
