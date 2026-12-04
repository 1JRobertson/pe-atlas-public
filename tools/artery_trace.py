"""Trace between two explicitly selected native artery locations."""

import numpy as np
from scipy import ndimage

from artery_landmarks import clip_native_roundoff


def trace_between(vessels, affine, start, target, *, previous=None, surface=False):
    """Trace a short, face-connected artery path between two native IJK picks."""
    from skimage.graph import MCP_Geometric

    dims = np.asarray(vessels.shape[::-1])
    picks = clip_native_roundoff(np.asarray([start, target], float), dims)
    if picks is None:
        raise ValueError("Choose a point inside the CT.")
    start, target = picks
    linear = affine[:3, :3]
    spacing = np.linalg.norm(linear, axis=0)
    distance = np.linalg.norm(linear @ (target - start))
    if not 2 <= distance <= 45:
        raise ValueError("Choose a point 2–45 mm from the start.")
    margin = np.ceil(7 / spacing).astype(int)
    origin = np.maximum(0, np.floor(np.minimum(start, target)).astype(int) - margin)
    stop = np.minimum(dims, np.ceil(np.maximum(start, target)).astype(int) + margin + 1)
    k, j, i = np.ogrid[origin[2]:stop[2], origin[1]:stop[1], origin[0]:stop[0]]
    bits = 1 << (i % 8)
    artery = (vessels.masks["artery"][k, j, i // 8] & bits) != 0
    if "vein" in vessels.masks:
        vein = (vessels.masks["vein"][k, j, i // 8] & bits) != 0
        artery &= ~vein
    src = tuple((np.rint(start).astype(int) - origin)[::-1])
    dst = tuple((np.rint(target).astype(int) - origin)[::-1])
    if not artery[src]:
        raise ValueError("Select a starting point inside the artery mask.")
    if not artery[dst]:
        # A mesh intersection can fall on the exterior face of an artery voxel.
        if not surface or ("vein" in vessels.masks and vein[dst]):
            raise ValueError("Choose a point inside the artery mask.")
        candidates = np.argwhere(artery)
        distances = np.linalg.norm((candidates[:, ::-1] + origin - target) @ linear.T, axis=1)
        if distances.min() > 0.9:
            raise ValueError("Choose a point closer to the artery surface.")
        dst = tuple(candidates[np.argmin(distances)])
    if src == dst:
        raise ValueError("Choose a different artery voxel.")
    depth = ndimage.distance_transform_edt(np.pad(artery, 1), sampling=spacing[::-1])[1:-1, 1:-1, 1:-1]
    costs = np.where(artery, 1 + 2 / (0.5 + depth) ** 2, np.inf)
    walker = MCP_Geometric(costs, fully_connected=False, sampling=tuple(spacing[::-1]))
    travel, _ = walker.find_costs([src], [dst])
    if not np.isfinite(travel[dst]):
        raise ValueError("No connected artery path reaches that point.")
    path = np.asarray(walker.traceback(dst))[:, ::-1] + origin
    if np.linalg.norm(linear @ (start - path[0])) > 1e-5:
        path = np.vstack((start, path))
    mm = np.linalg.norm(np.diff(path, axis=0) @ linear.T, axis=1)
    if mm.sum() > 2.5 * distance + 2:
        raise ValueError("The connected route detours too far. Choose a closer point.")
    if previous is not None:
        # Reject a route that doubles back over the incoming course to reach a sibling.
        from artery_graph import sample_course
        from scipy.spatial import cKDTree

        history = sample_course(previous)
        if len(history) > 1:
            world = path @ affine[:3, :3].T + affine[:3, 3]
            lookahead = sample_course(world)
            approach = history[-1] - history[max(0, len(history) - 13)]
            departure = lookahead[min(12, len(lookahead) - 1)] - lookahead[0]
            turns_back = approach @ departure < -0.2 * np.linalg.norm(approach) * np.linalg.norm(departure)
            upstream = history[:-16]
            if turns_back or (len(upstream) and cKDTree(upstream).query(world[1:])[0].min() < 1.5):
                raise ValueError("That route returns along the current branch.")
    return path
