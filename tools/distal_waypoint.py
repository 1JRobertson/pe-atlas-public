"""Adjust a short segment of a distal preview through an indicated native artery voxel."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from artery_graph import sample_course
from distal_tip_trace import arc_lengths, terminal_ct_support, transform


def entirely_inside(centerlines, starts, ends):
    matrix = centerlines.inverse[:3, :3].T
    offset = centerlines.inverse[:3, 3]
    initial = starts @ matrix + offset
    final = ends @ matrix + offset
    delta = final - initial
    # Split the segment at every voxel face. A midpoint per interval samples every
    # voxel traversed, even when the segment only clips its corner.
    positions = [np.zeros(len(starts)), np.ones(len(starts))]
    for axis in range(3):
        low = np.minimum(initial[:, axis], final[:, axis])
        high = np.maximum(initial[:, axis], final[:, axis])
        first = np.floor(low + 0.5) + 0.5
        count = int(np.ceil((high - low).max(initial=0))) + 1
        for index in range(count):
            t = np.divide(
                first + index - initial[:, axis],
                delta[:, axis],
                out=np.ones(len(starts)),
                where=np.abs(delta[:, axis]) > 1e-10,
            )
            positions.append(np.where((t > 0) & (t < 1), t, 1))
    partition = np.sort(np.stack(positions, axis=1), axis=1)
    mid = (partition[:, 1:] + partition[:, :-1]) / 2
    samples = initial[:, None, :] + mid[:, :, None] * delta[:, None, :]
    indices = np.floor(samples[..., ::-1] + 0.5).astype(int) - centerlines.origin
    valid = np.all((indices >= 0) & (indices < centerlines.mask.shape), axis=2)
    supported = valid.copy()
    supported[valid] = centerlines.mask[tuple(indices[valid].T)]
    return (supported | (np.diff(partition, axis=1) < 1e-10)).all(axis=1)


def project_to_course(point, course, arc):
    edges = np.diff(course, axis=0)
    squared = np.sum(edges * edges, axis=1)
    along = np.divide(
        np.sum((point - course[:-1]) * edges, axis=1), squared,
        out=np.zeros(len(edges)), where=squared > 0,
    )
    along = np.clip(along, 0, 1)
    projected = course[:-1] + along[:, None] * edges
    gaps = np.linalg.norm(point - projected, axis=1)
    positions = arc[:-1] + along * np.sqrt(squared)
    nearest = int(np.argmin(gaps))
    return nearest, projected[nearest], gaps, positions


def local_voxel_path(graph, ct, ras_to_ct, waypoint, guide):
    """Join the two fixed shoulders through the waypoint inside the arterial lumen."""
    from skimage.graph import MCP_Geometric

    native = np.rint(transform(guide, graph.inverse)[:, ::-1]).astype(int)
    spacing = np.linalg.norm(graph.affine[:3, :3], axis=0)[::-1]
    margin = np.ceil(5 / spacing).astype(int)
    lower = np.maximum(native.min(axis=0) - margin, graph.origin)
    upper = np.minimum(native.max(axis=0) + margin + 1, graph.origin + graph.mask.shape)
    local = graph.mask[tuple(slice(lo, hi) for lo, hi in zip(lower - graph.origin, upper - graph.origin))]
    voxels = np.argwhere(local)
    world = transform((voxels + lower)[:, ::-1], graph.affine)
    deviation = cKDTree(sample_course(guide)).query(world)[0]
    hu = ndimage.map_coordinates(
        ct, transform(world, ras_to_ct)[:, ::-1].T, order=1, prefilter=False,
        output=float, mode="constant", cval=-1024,
    )
    clearance = ndimage.distance_transform_edt(np.pad(local, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    allowed = deviation <= 3.5
    selected = tuple(voxels[allowed].T)
    costs = np.full(local.shape, np.inf)
    costs[selected] = (
        1 + 0.7 * deviation[allowed] ** 2
        + 0.45 * np.clip((145 - hu[allowed]) / 200, 0, 1)
        + 0.4 / (0.5 + clearance[selected]) ** 2
    )
    anchors = np.array([guide[0], waypoint, guide[-1]])
    indices = np.rint(transform(anchors, graph.inverse)[:, ::-1]).astype(int) - lower
    if np.any(indices < 0) or np.any(indices >= local.shape) or not np.isfinite(costs[tuple(indices.T)]).all():
        return None
    start, center, end = map(tuple, indices)
    walk = MCP_Geometric(costs, fully_connected=True, sampling=tuple(spacing))
    distance, _ = walk.find_costs([center], [start, end])
    if not np.isfinite(distance[start]) or not np.isfinite(distance[end]):
        return None
    first = walk.traceback(start)[::-1]
    last = walk.traceback(end)
    if set(map(tuple, first[:-1])).intersection(map(tuple, last[1:])):
        return None
    path = transform((np.asarray(first + last[1:]) + lower)[:, ::-1], graph.affine)
    path[[0, len(first) - 1, -1]] = anchors
    return path


def adjust_course(graph, preview_ijk, history_ras, waypoint_ijk, ct, ras_to_ct):
    preview = np.asarray(preview_ijk, dtype=float)
    history = np.asarray(history_ras, dtype=float)
    waypoint_native = np.asarray(waypoint_ijk, dtype=float)
    if (preview.ndim != 2 or preview.shape[1:] != (3,) or len(preview) < 3
            or history.ndim != 2 or history.shape[1:] != (3,) or len(history) < 2
            or waypoint_native.shape != (3,) or not len(graph.points)
            or not np.isfinite(preview).all() or not np.isfinite(history).all()
            or not np.isfinite(waypoint_native).all()):
        raise ValueError("Choose a point on an active distal preview.")
    curve = transform(preview, graph.affine)
    if np.linalg.norm(history[-1] - curve[0]) > 1e-4:
        raise ValueError("The preview does not start on the active branch.")
    voxel = np.rint(waypoint_native[::-1]).astype(int) - graph.origin
    if np.any(voxel < 0) or np.any(voxel >= graph.mask.shape) or not graph.mask[tuple(voxel)]:
        raise ValueError("Choose a waypoint inside the mapped artery.")

    waypoint = transform(waypoint_native, graph.affine)
    arc = arc_lengths(curve)
    edge, foot, gaps, positions = project_to_course(waypoint, curve, arc)
    gap, where = gaps[edge], positions[edge]
    if gap < 1.5:
        raise ValueError("That waypoint already lies on the preview.")
    if gap > 6:
        raise ValueError("Choose a waypoint within 6 mm of the preview.")
    if min(where, arc[-1] - where) < 12:
        raise ValueError("Choose a waypoint farther from either end.")
    if np.ptp(positions[gaps < gap + 0.6]) > 12:
        raise ValueError("Two stretches of the preview are close to that point.")
    separation, node = graph.tree.query(waypoint)
    if separation < 1.5 and project_to_course(graph.points[node], curve, arc)[2].min() > 2.2:
        raise ValueError("That waypoint lies on another mapped branch.")

    # Preserve both ports and the original course outside the local correction.
    lo = max(int(np.searchsorted(arc, max(6., where - 12))), 1)
    hi = min(int(np.searchsorted(arc, min(arc[-1] - 6., where + 12), side="right") - 1), len(curve) - 2)
    if hi <= edge or lo > edge or min(where - arc[lo], arc[hi] - where) < 4:
        raise ValueError("The waypoint is too close to a fixed endpoint.")
    at = edge + 1 - lo
    local = np.insert(curve[lo:hi + 1], at, foot, axis=0)
    distance = np.insert(arc[lo:hi + 1], at, where)
    offset = np.where(distance < where, (where - distance) / (where - arc[lo]), (distance - where) / (arc[hi] - where))
    taper = (1 + np.cos(np.pi * np.clip(offset, 0, 1))) / 2
    section = local + taper[:, None] * (waypoint - foot)
    if not entirely_inside(graph, section[:-1], section[1:]).all():
        section = local_voxel_path(graph, ct, ras_to_ct, waypoint, section)
        if section is None or not entirely_inside(graph, section[:-1], section[1:]).all():
            raise ValueError("No connected local artery passage reaches the waypoint.")

    at = int(np.argmin(np.linalg.norm(section - waypoint, axis=1)))
    length = arc_lengths(section)
    before = np.array([np.interp(length[at] - 3, length, axis) for axis in section.T])
    after = np.array([np.interp(length[at] + 3, length, axis) for axis in section.T])
    if not terminal_ct_support(ct, ras_to_ct, section[:at + 1]):
        raise ValueError("The waypoint CT does not support the adjusted course.")
    incoming, outgoing = waypoint - before, after - waypoint
    in_span, out_span = np.linalg.norm(incoming), np.linalg.norm(outgoing)
    if min(in_span, out_span) < 1.4 or incoming @ outgoing < 0.12 * in_span * out_span:
        raise ValueError("The waypoint turns back along a side branch.")
    if length[-1] > 1.35 * (arc[hi] - arc[lo]) + 1:
        raise ValueError("The waypoint makes the local path detour too far.")

    course = np.vstack((curve[:lo], section, curve[hi + 1:]))
    if arc_lengths(course)[-1] > 2.5 * np.linalg.norm(course[-1] - course[0]) + 2:
        raise ValueError("The adjusted path detours too far.")
    past = sample_course(history)
    if len(past) > 16 and cKDTree(past[:-16]).query(sample_course(section))[0].min() < 1.5:
        raise ValueError("The waypoint returns to the incoming branch.")
    if not terminal_ct_support(ct, ras_to_ct, course):
        raise ValueError("The distal CT does not support this preview.")
    replacement = transform(section, graph.inverse)
    replacement[[0, -1]] = preview[[lo, hi]]
    return np.vstack((preview[:lo], replacement, preview[hi + 1:]))
