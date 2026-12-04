"""Run AANet, re-rank its alerts, and search the native CT with Atlas."""

import argparse
import fcntl
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.special import logit
import SimpleITK as sitk

REVISION = "13b1fbcb6c067ef0800070a64e51254accfbfbf2"
RELEASE = f"https://raw.githubusercontent.com/guojiajeremy/AANet/{REVISION}"
ASSETS = {
    "models/AANet.py": "03a11e86023f78226b956486176cdb8d27d36ceafbc92d3d7dc013b8b5333f12",
    "models/StdBlocks.py": "e610ed65393971a0ccd35eb4ca9bc5022d1ec8442a0dd6e1c4018b3aaf95627c",
    "model_utils/utils.py": "8a70b88c3f37bc33cb28e556cfc6db9ea18a0c4f7a27cb6a82ba5f716d8c72e5",
    "model_utils/panchors.py": "53a75c40659d078d8842569eccb2e6a469b889ab0f549773b217e401c93b3849",
    "save_models/aanet.pth": "d03016b853cb6916a532d15a6f80c8c29b72b135997e1a38508a50525d97e84c",
}
PATCH = 128
OVERLAP = 32
VERSION = 2
SOURCE_CUTOFF = 5.600680100025001
RERANK_CUTOFF = 0.05858025643621323
RERANK_WEIGHTS = np.array([
    .4607167699291742, 1.991905827855471, -1.786007704957018, -.14987542244048466,
    -.2827874122125755, .27383062429789834, .68506264542545,
])
RERANK_INTERCEPT = -3.6743759957939544


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def install(runtime):
    from shutil import copyfileobj

    upstream = runtime / "upstream"
    for name, expected in ASSETS.items():
        dest = upstream / name
        if dest.is_file() and sha(dest) == expected:
            continue
        print(f"Downloading AANet {name}", flush=True)
        dest.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            pending = Path(stream.name)
            try:
                with urlopen(f"{RELEASE}/{name}", timeout=60) as source:
                    copyfileobj(source, stream)
                stream.flush()
                if sha(pending) != expected:
                    raise ValueError(f"Unexpected checksum for {name}")
                pending.replace(dest)
            finally:
                pending.unlink(missing_ok=True)


def isotropic(image, interpolation):
    image = sitk.DICOMOrient(image, "LPS")
    spacing = np.asarray(image.GetSpacing())
    size = np.rint(np.asarray(image.GetSize()) * spacing).astype(int)
    # Retain the upstream half-voxel alignment, including on oblique images.
    offset = np.asarray(image.GetDirection()).reshape(3, 3) @ ((1 - spacing) / 2)
    origin = np.asarray(image.GetOrigin()) + offset
    return sitk.Resample(
        image, size.tolist(), sitk.Transform(), interpolation, origin.tolist(),
        (1., 1., 1.), image.GetDirection(), 0., image.GetPixelID(),
    )


def tile_starts(indices, size):
    # The network crops are aligned to multiples of four. Pad only at the
    # high end when the grid or the last covered vessel voxel needs it.
    first, stop = int(indices[0]), int(indices[-1]) + 1
    low = max(0, min(first, size - PATCH))
    high = min(size, max(stop, low + PATCH))
    if size < PATCH:
        return (0,)
    starts = np.clip(np.arange(low, high - OVERLAP, PATCH - OVERLAP), 0, high - PATCH) // 4 * 4
    if starts[-1] + PATCH < high:
        tail = min((high + 3) // 4 * 4 - PATCH, size - PATCH)
        if len(starts) > 1 and tail - starts[-2] < PATCH:
            starts[-1] = tail
        elif len(starts) == 1 and tail <= first:
            starts[-1] = tail
        else:
            starts = np.r_[starts, tail]
    return tuple(map(int, np.unique(starts)))


def aligned(image, mask):
    return image.GetSize() == mask.GetSize() and all(
        np.allclose(a, b, rtol=0, atol=tolerance) for a, b, tolerance in (
            (image.GetOrigin(), mask.GetOrigin(), .02),
            (image.GetSpacing(), mask.GetSpacing(), .001),
            (image.GetDirection(), mask.GetDirection(), .0001),
        )
    )


def predict(ct, artery, runtime):
    import torch
    from aanet_cpu import load_model

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    mask = isotropic(artery, sitk.sitkNearestNeighbor)
    mask_array = sitk.GetArrayViewFromImage(mask)
    axes = [np.flatnonzero(mask_array.any(axis=tuple(j for j in range(3) if j != i)))
            for i in range(3)]
    if not axes[0].size:
        raise ValueError("The artery mask is empty.")
    positions = np.asarray(list(product(*(tile_starts(ids, size) for ids, size in zip(axes, mask_array.shape)))))
    del mask_array, mask
    image = isotropic(ct, sitk.sitkLinear)
    source = sitk.GetArrayViewFromImage(image)
    first, last = positions.min(axis=0), positions.max(axis=0) + PATCH
    shape = tuple(last - first)
    scores = np.zeros(shape, dtype=np.float32)
    weights = np.zeros(shape, dtype=np.float32)
    edge = np.minimum(np.arange(PATCH), PATCH - np.arange(PATCH))
    taper = np.minimum(np.minimum(edge[:, None, None], edge[None, :, None]), edge[None, None, :])
    taper = np.minimum(taper, OVERLAP).astype(np.float32) / OVERLAP
    model = load_model(runtime / "upstream")
    with torch.inference_mode():
        for number, position in enumerate(positions, 1):
            part = source[tuple(slice(n, n + PATCH) for n in position)]
            tile = np.zeros((PATCH,) * 3, dtype=np.float32)
            tile[tuple(slice(0, length) for length in part.shape)] = (np.clip(part, -100, 500) + 100.) / 600.
            result = model(torch.from_numpy(tile)[None, None])["segs"][0, 0].numpy()
            if not np.isfinite(result).all():
                raise ValueError("AANet returned an invalid tile.")
            box = tuple(slice(n, n + PATCH) for n in position - first)
            scores[box] += result * taper
            weights[box] += taper
            print(f"AANet tile {number}/{len(positions)}", flush=True)
    del model, result, tile, source
    weights += 1e-6
    scores /= weights
    del weights
    labels, _ = ndimage.label(scores > .5, structure=np.ones((3, 3, 3), bool))
    peaks = []
    for ident, box in enumerate(ndimage.find_objects(labels), 1):
        region = labels[box] == ident
        strength = np.where(region, scores[box], -1.)
        peak = np.unravel_index(strength.argmax(), strength.shape)
        position = np.asarray(peak) + first + [part.start for part in box]
        peaks.append((float(strength[peak]), position))
    points, marks = [], []
    for probability, position in sorted(peaks, key=lambda item: -item[0]):
        if any(np.linalg.norm(position - prior) < 10 for prior in points):
            continue
        lps = image.TransformIndexToPhysicalPoint(tuple(map(int, position[::-1])))
        xyz = tuple(map(int, np.rint(ct.TransformPhysicalPointToContinuousIndex(lps))))
        if any(i < 0 or i >= n for i, n in zip(xyz, ct.GetSize())):
            continue
        points.append(position)
        marks.append((xyz, probability))
        if len(marks) == 100:
            break
    return marks


def source_score(probability, artery, vein, amber, hu):
    """Score a native alert with the fixed Atlas artery and appearance checks."""
    score = float(logit(np.clip(probability, .001, 1. - 1.e-7)))
    return score + .85 * artery + .5 * amber - 1.3 * vein - 1.6 * (hu < -25)


def rerank_aanet(candidates, atlas_points, pitch):
    """Keep all passing source scores and at most one separated learned alert."""
    source_tree = cKDTree(atlas_points * pitch) if len(atlas_points) else None
    alerts, reserve = [], []
    for point, probability, arterial, venous, amber, hu in candidates:
        source = source_score(probability, arterial, venous, amber, hu)
        if source >= SOURCE_CUTOFF:
            alerts.append({"ijk": point.tolist(), "aanetScore": probability,
                           "atlasScore": source, "stage": "aanet-source"})
            continue
        distance = float(source_tree.query(point * pitch)[0]) if source_tree is not None else 20.
        features = [logit(np.clip(probability, .001, 1. - 1.e-7)), arterial,
                    venous, hu < -25., amber, min(distance, 20.) / 10.,
                    np.clip(hu, -100., 500.) / 300.]
        score = float(RERANK_WEIGHTS @ features + RERANK_INTERCEPT)
        if score >= RERANK_CUTOFF:
            reserve.append((score, point, probability))

    for score, point, probability in sorted(reserve, key=lambda item: -item[0]):
        if all(np.linalg.norm((point - alert["ijk"]) * pitch) >= 5. for alert in alerts):
            alerts.append({"ijk": point.tolist(), "aanetScore": probability,
                           "atlasScore": score, "stage": "aanet-rerank"})
            break
    return alerts


def improve(marks, ct, artery, vein):
    from arterial_patches import add_pair, score_patches
    from native_proposals import slice_proposals, wide_proposals
    from prepare_case import flag

    pitch = np.asarray(ct.GetSpacing())
    source = sitk.GetArrayViewFromImage(ct)
    a = sitk.GetArrayViewFromImage(artery)
    v = sitk.GetArrayViewFromImage(vein) if vein is not None else None
    amber, components = flag(source, a != 0, pitch[::-1])
    exclusive = a != 0
    if v is not None:
        exclusive &= v == 0
    atlas_points = slice_proposals(source, exclusive, amber, pitch[::-1])
    candidates = []
    seen = set()
    for xyz, probability in marks:
        if xyz in seen:
            continue
        seen.add(xyz)
        zyx = xyz[::-1]
        candidates.append((np.asarray(xyz), probability, bool(exclusive[zyx]),
                           v is not None and bool(v[zyx]), bool(amber[zyx]), float(source[zyx])))
    alerts = rerank_aanet(candidates, atlas_points, pitch)
    print(f"AANet source checks and reranking kept {len(alerts)} alerts", flush=True)

    wide = wide_proposals(source, exclusive, amber, pitch[::-1])
    centers = np.asarray([item["centerIJK"] for item in components], dtype=int).reshape(-1, 3)
    points = np.unique(np.concatenate((atlas_points, wide, centers)), axis=0)
    print(f"Atlas small-clot search is checking {len(points)} native candidates", flush=True)
    volumes = (source.T, a.T, v.T if v is not None else None)
    scores = score_patches(volumes, points, pitch)
    add_pair(alerts, volumes, points, scores, pitch)
    return alerts


def run(runtime, case):
    files = [case / "ct.nii.gz", case / "vessels/lung_arteries.nii.gz"]
    optional = case / "vessels/lung_veins.nii.gz"
    if optional.is_file():
        files.append(optional)
    upstream = runtime / "upstream"
    if any(not (upstream / name).is_file() or sha(upstream / name) != expected
           for name, expected in ASSETS.items()):
        raise ValueError("Install the pinned AANet files before running the detector.")
    binding = {str(path.relative_to(case)): sha(path) for path in files}
    ct, artery, *veins = map(lambda path: sitk.ReadImage(str(path)), files)
    if ct.GetDimension() != 3 or any(not aligned(ct, mask) for mask in (artery, *veins)):
        raise ValueError("The artery and vein masks must use the same grid as the CT.")
    marks = improve(predict(ct, artery, runtime), ct, artery, veins[0] if veins else None)
    if any(sha(case / name) != digest for name, digest in binding.items()):
        raise ValueError("The CT or vessel masks changed during analysis.")
    result = {"version": VERSION, "detector": f"aanet-{REVISION[:7]}-atlas-native-review",
              "source": binding, "veinMap": bool(veins), "marks": marks}
    with NamedTemporaryFile("w", dir=case, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(result, stream, indent=2)
            stream.write("\n")
            stream.flush()
            pending.replace(case / "aanet-review.json")
        finally:
            pending.unlink(missing_ok=True)
    print(f"{len(marks)} experimental alerts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("case", type=Path, nargs="?")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    if args.install == (args.case is not None):
        parser.error("Pass a case directory or --install.")
    args.runtime.mkdir(exist_ok=True, parents=True)
    try:
        with (args.runtime / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.install:
                install(args.runtime)
            else:
                run(args.runtime, args.case)
    except BlockingIOError:
        parser.exit(1, "Another AANet job is already running.\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"AANet: {exc}\n")


if __name__ == "__main__":
    main()
