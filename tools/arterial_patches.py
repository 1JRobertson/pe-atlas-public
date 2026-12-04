"""Score native candidates with the frozen artery-aligned Atlas verifier."""

from itertools import product

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import torch
from torch import nn

from native_proposals import MODELS, load_parameters

AXES = np.array([axis for axis in product((-1, 0, 1), repeat=3) if axis > (0, 0, 0)], np.float32)
AXES /= np.linalg.norm(AXES, axis=1)[:, None]
FLANKS = AXES[:, None, :] * np.array([-4.5, -3.5, -2.5, 2.5, 3.5, 4.5], np.float32)[None, :, None]
GRID = np.stack(np.meshgrid(np.arange(-6, 7, dtype=np.float32) * .8,
                            np.arange(-4, 5, dtype=np.float32) * .65,
                            np.arange(-4, 5, dtype=np.float32) * .65,
                            indexing="ij"), axis=-1)
PATCH_SHAPE = GRID.shape[:-1]
PAIR_CUTOFF = 4.4404802322387695


class PatchVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv3d(3,10,3,padding=1),nn.GroupNorm(2,10),nn.SiLU(),
            nn.Conv3d(10,14,3,stride=(1,2,2),padding=1),nn.GroupNorm(2,14),nn.SiLU(),
            nn.Conv3d(14,18,3,stride=2,padding=1),nn.GroupNorm(3,18),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(60,26),nn.SiLU(),nn.Dropout(.12),nn.Linear(26,1))

    def forward(self,x,aux):
        z=self.encoder(x)
        center=z[:,:,z.shape[2]//2,z.shape[3]//2,z.shape[4]//2]
        return self.head(torch.cat((center,z.mean(dim=(2,3,4)),z.amax(dim=(2,3,4)),aux),dim=1))[:,0]


def sample(volume, points, order, outside):
    if volume is None:
        return np.full(points.shape[:-1], outside, dtype=np.float32)
    values = ndimage.map_coordinates(volume, points.reshape(-1, 3).T, order=order,
                                    output=np.float32, mode="constant", cval=outside, prefilter=False)
    return values.reshape(points.shape[:-1])


def axes(ct, artery, vein, points, pitch):
    places = points[:, None, None, :] + FLANKS[None] / pitch
    hu = sample(ct, places, 1, -1024.)
    a = sample(artery, places, 0, 0.) > 0
    v = sample(vein, places, 0, 0.) > 0
    bright = np.clip((hu + 40.) / 410., 0., 1.)
    support = bright * (.25 + .75 * a) * (1. - .80 * v)
    upstream, downstream = support[:, :, :3].mean(2), support[:, :, 3:].mean(2)
    confidence = np.minimum(upstream, downstream) + .25 * (upstream + downstream)
    selection = confidence.argmax(1)
    rows = np.arange(len(points))
    left = np.median(hu[rows, selection, :3], axis=1)
    right = np.median(hu[rows, selection, 3:], axis=1)
    return AXES[selection], np.maximum(85., np.minimum(left, right)), confidence[rows, selection], np.abs(left - right) / 200.


def encode(volumes, points, pitch):
    ct, artery, vein = volumes
    direction, enhancement, confidence, skew = axes(ct, artery, vein, points, pitch)
    reference = np.eye(3, dtype=np.float32)[np.argmin(np.abs(direction), axis=1)]
    lateral = np.cross(direction, reference)
    lateral /= np.linalg.norm(lateral, axis=1, keepdims=True)
    frame = np.stack((direction, lateral, np.cross(direction, lateral)), axis=1)
    coordinate = points[:, None, :] + np.einsum("kd,bdc->bkc", GRID.reshape(-1, 3), frame) / pitch
    shape = (len(points), *PATCH_SHAPE)
    hu = sample(ct, coordinate, 1, -1024.).reshape(shape)
    a = sample(artery, coordinate, 0, 0.).reshape(shape) > .5
    v = sample(vein, coordinate, 0, 0.).reshape(shape) > .5
    exclusive = a & ~v
    body = np.where(exclusive, hu, -1024.)

    def flank(slices):
        values = slices.reshape(len(points), -1)
        count = (values > -1000).sum(1)
        ordered = np.sort(values, axis=1)
        edge = ordered[np.arange(len(points)), values.shape[1] - 1 - count // 4]
        return np.where(count >= 5, edge, enhancement)

    left, right = flank(body[:, :4]), flank(body[:, 9:13])
    weight = np.linspace(0., 1., PATCH_SHAPE[0], dtype=np.float32)
    profile = np.clip(left[:, None] * (1 - weight) + right[:, None] * weight, 70., 550.)
    profile = profile[:, :, None, None]
    deficit = (profile - hu) / np.maximum(100., profile)
    channels = ((np.clip(hu, -300, 550.) - 150.) / 250.,
                np.clip(deficit, -1.9, 2.5),
                exclusive.astype(np.float32) - v.astype(np.float32))
    patch = np.rint(np.clip(np.stack(channels, axis=1) * 48., -127, 127)).astype(np.int8)
    site = hu[:, PATCH_SHAPE[0] // 2, PATCH_SHAPE[1] // 2, PATCH_SHAPE[2] // 2]
    extra = np.column_stack((site / 300., left / 300., right / 300., confidence, skew,
                             np.full(len(points), pitch[2]))).astype(np.float32)
    return patch, extra


@torch.inference_mode()
def score_patches(volumes, points, pitch):
    model = PatchVerifier().eval()
    with np.load(MODELS / "atlas-arterial-patches.npz", allow_pickle=False) as pack:
        load_parameters(model, pack)
        center, spread = (torch.from_numpy(pack[key]) for key in ("center", "spread"))
    scores = np.empty(len(points), dtype=np.float32)
    for begin in range(0, len(points), 48):
        stop = min(begin + 48, len(points))
        patch, extra = encode(volumes, points[begin:stop].astype(np.float32), pitch)
        x = torch.from_numpy(patch).float() / 48.
        aux = torch.clamp((torch.from_numpy(extra) - center) / spread, -4., 4.)
        scores[begin:stop] = ((model(x, aux) + model(x.flip((-3,)), aux)) / 2).numpy()
    return scores


def spaced_indices(points, scores):
    tree = cKDTree(points)
    blocked = np.zeros(len(points), dtype=bool)
    keep = []
    for index in np.argsort(-scores, kind="stable"):
        if not blocked[index]:
            keep.append(index)
            blocked[tree.query_ball_point(points[index], 2.5 - 1e-8)] = True
    return np.asarray(keep, dtype=int)


def best_pair(volumes, points, scores, pitch, prior=()):
    """Pick the strongest pair with a bright, connected gap between its marks."""
    physical = points * pitch
    eligible = np.flatnonzero(scores >= PAIR_CUTOFF)
    if len(prior) and len(eligible):
        distance = cKDTree(np.asarray(prior) * pitch).query(physical[eligible])[0]
        eligible = eligible[distance >= 4.]
    if len(eligible) < 2:
        return None
    keep = eligible[spaced_indices(physical[eligible], scores[eligible])]
    if len(keep) < 2:
        return None
    pairs = cKDTree(physical[keep]).query_pairs(12., output_type="ndarray")
    t = np.linspace(0., 1., 17, dtype=np.float32)[:, None]
    ct, artery, vein = volumes
    accepted = []
    for i, j in keep[pairs]:
        if np.linalg.norm(physical[i] - physical[j]) < 4.:
            continue
        coords = (points[i] * (1 - t) + points[j] * t).astype(np.float32)
        a = sample(artery, coords, 0, 0.) > 0
        v = sample(vein, coords, 0, 0.) > 0
        if a[0] and a[-1] and np.mean(a & ~v) >= .8 and not v.any():
            hu = sample(ct, coords, 1, -1024.)
            if np.count_nonzero(hu[4:13] >= max(hu[0], hu[-1]) + 32.) >= 3:
                accepted.append((min(scores[i], scores[j]), scores[i] + scores[j], int(i), int(j)))
    if accepted:
        return max(accepted)[2:]
    return None


def continuous_recovery(volumes, points, pitch):
    """Require two native voxel intervals of bright artery between the marks."""
    ct, artery, vein = volumes
    delta = points[1] - points[0]
    distance = float(np.linalg.norm(delta * pitch))
    interval = distance / float(np.max(np.abs(delta)))
    n = max(17, int(np.ceil(distance / (interval * .25))) + 1)
    t = np.linspace(0., 1., n, dtype=np.float32)
    coords = (points[0] + t[:, None] * delta).astype(np.float32)
    hu = sample(ct, coords, 1, -1024.)
    inside = (sample(artery, coords, 0, 0.) > 0) & (sample(vein, coords, 0, 0.) == 0)
    bright = (t >= .25) & (t <= .75) & inside & (hu >= max(hu[0], hu[-1]) + 32.)
    lengths = np.diff(np.flatnonzero(np.diff(np.r_[False, bright, False])))[::2]
    return bool(len(lengths) and (lengths.max() - 1) * distance / (n - 1) >= 2 * interval)


def add_pair(alerts, volumes, points, scores, pitch, prior=()):
    selected = best_pair(volumes, points, scores, pitch, prior)
    if selected is None or not continuous_recovery(volumes, points[list(selected)], pitch):
        return
    for index in selected:
        point = points[index]
        if all(np.linalg.norm((point - saved["ijk"]) * pitch) >= 5. for saved in alerts):
            alerts.append({"ijk": point.tolist(), "atlasScore": float(scores[index]), "stage": "small-clot-search"})
