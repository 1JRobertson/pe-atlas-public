"""Guided long arterial previews from an existing branch to an indicated axial voxel."""

from itertools import permutations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from artery_graph import sample_course


def arc_lengths(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def transform(points, affine):
    return points @ affine[:3, :3].T + affine[:3, 3]


def terminal_ct_support(ct, ras_to_ct, course):
    """Check the final 6 mm of the returned curve against surrounding native CT."""
    length = arc_lengths(course)
    if length[-1] < 6:
        return False
    positions = length[-1] - np.arange(0., 6.1, 0.5)
    samples = np.column_stack([np.interp(positions, length, axis) for axis in course.T])
    heading = samples[0] - samples[6]
    span = np.linalg.norm(heading)
    if span < 0.5:
        return False
    heading /= span
    normal = np.cross(heading, np.eye(3)[np.argmin(np.abs(heading))])
    normal /= np.linalg.norm(normal)
    angles = np.arange(12) * np.pi / 6
    rays = np.cos(angles)[:, None] * normal + np.sin(angles)[:, None] * np.cross(heading, normal)
    core = transform(samples, ras_to_ct)
    rings = transform(samples[:, None, :] + np.vstack((2 * rays, 3.5 * rays)), ras_to_ct)
    dims = np.asarray(ct.shape[::-1])
    if np.any(rings < 0) or np.any(rings > dims - 1) or np.any(core < 0) or np.any(core > dims - 1):
        return False
    signal = ndimage.map_coordinates(ct, core[:, ::-1].T, order=1, prefilter=False, output=float)
    around = ndimage.map_coordinates(ct, rings[..., ::-1].transpose(2, 0, 1), order=1, prefilter=False, output=float)
    contrast = signal - np.median(around, axis=1)
    median = np.median(signal)
    return bool(median >= 100 or contrast.min() >= 325 or (median >= -250 and np.median(contrast) >= 200))


class DistalTipTracer:
    """Reuse the study's exclusive arterial skeleton, with face-supported edges."""

    def __init__(self, centerlines):
        self.centerlines = centerlines
        self.source_node = None
        self.ports = {}
        if not len(centerlines.points):
            return
        self.origin = centerlines.origin[::-1]
        self.spacing = np.linalg.norm(centerlines.affine[:3, :3], axis=0)
        self.ijk = np.rint(transform(centerlines.points, centerlines.inverse)).astype(int) - self.origin
        edges = centerlines.graph.tocoo()
        unique = edges.row < edges.col
        rows, cols = edges.row[unique], edges.col[unique]
        step = self.ijk[cols] - self.ijk[rows]
        supported = np.zeros(len(rows), dtype=bool)
        # A diagonal must have a face-connected arterial passage inside its native voxel block.
        for first, second, _ in permutations(range(3)):
            points = self.ijk[rows].copy()
            points[:, first] += step[:, first]
            first_inside = centerlines.mask[tuple(points.T[::-1])]
            points[:, second] += step[:, second]
            supported |= first_inside & centerlines.mask[tuple(points.T[::-1])]
        graph = coo_matrix((edges.data[unique][supported], (rows[supported], cols[supported])), shape=edges.shape).tocsr()
        self.graph = graph + graph.T

    def port(self, world):
        """Connect the clicked artery voxel to one unambiguous nearby skeleton arm."""
        from skimage.graph import MCP_Geometric

        graph = self.centerlines
        if not len(graph.points):
            raise ValueError("No arterial skeleton is available.")
        voxel = np.rint(transform(world, graph.inverse)).astype(int) - self.origin
        key = tuple(voxel)
        if key in self.ports:
            return self.ports[key]
        dims = np.asarray(graph.mask.shape[::-1])
        if np.any(voxel < 0) or np.any(voxel >= dims) or not graph.mask[tuple(voxel[::-1])]:
            raise ValueError("Choose a point inside the mapped artery.")
        center = transform(voxel + self.origin, graph.affine)
        nodes = np.asarray(graph.tree.query_ball_point(center, 6), dtype=int)
        if not len(nodes):
            raise ValueError("No arterial centerline reaches this point.")
        reach = np.ceil(7 * np.linalg.norm(graph.inverse[:3, :3], axis=1)).astype(int)
        lo, hi = np.maximum(voxel - reach, 0), np.minimum(voxel + reach + 1, dims)
        box = tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))
        local = graph.mask[box]
        walker = MCP_Geometric(np.where(local, 1., np.inf), fully_connected=False, sampling=tuple(self.spacing[::-1]))
        ends = (self.ijk[nodes] - lo)[:, ::-1]
        travel, _ = walker.find_costs([tuple((voxel - lo)[::-1])], ends=[tuple(e) for e in ends])
        cost = travel[tuple(ends.T)]
        choices = np.flatnonzero(cost <= 8)
        if not len(choices):
            raise ValueError("No short connected arterial path reaches this point.")
        order = np.lexsort((nodes[choices], np.linalg.norm(graph.points[nodes[choices]] - center, axis=1), cost[choices]))
        best = choices[order[0]]
        node = int(nodes[best])
        other = nodes[choices[cost[choices] <= cost[best] + 0.75]]
        if len(other) > 1 and not np.isfinite(dijkstra(self.graph, indices=node, limit=6)[other]).all():
            raise ValueError("Two separate artery branches are close to this point.")
        path = np.asarray(walker.traceback(tuple(ends[best])))[:, ::-1] + lo + self.origin
        result = node, transform(path, graph.affine)
        if len(self.ports) >= 128:
            self.ports.clear()
        self.ports[key] = result
        return result

    def retraces_history(self, history, length, nodes):
        forward = set(nodes[:-1])  # Nodes are ordered from the target back to the source.
        for back in (5., 8., 11.):
            if length[-1] < back:
                continue
            earlier = np.array([np.interp(length[-1] - back, length, axis) for axis in history.T])
            try:
                node, _ = self.port(earlier)
            except ValueError:
                continue
            if self.distances[node] > back + 8:
                continue
            while node != self.source_node:
                if self.distances[node] >= 2 and node in forward:
                    return True
                node = self.parents[node]
        return False

    def preview(self, history, target_ijk, ct, ras_to_ct):
        """Return the validated native polyline. Both the graph and CT are study-local."""
        graph = self.centerlines
        history = np.asarray(history, dtype=float)
        if len(history) < 2 or not np.isfinite(history).all() or not np.isfinite(target_ijk).all():
            raise ValueError("Follow an existing artery branch before choosing a distal tip.")
        length = arc_lengths(history)
        if length[-1] < 5:
            raise ValueError("Follow at least 5 mm of the incoming artery branch.")
        target = transform(np.asarray(target_ijk), graph.affine)
        if np.linalg.norm(target - history[-1]) <= 45:
            raise ValueError("Choose a tip more than 45 mm away, or use Extend to point.")
        source, lead = self.port(history[-1])
        end, tail = self.port(target)
        if source != self.source_node:
            self.distances, self.parents = dijkstra(self.graph, indices=source, return_predecessors=True)
            self.source_node = source
        if not np.isfinite(self.distances[end]) or self.distances[end] < 2:
            raise ValueError("No distinct connected arterial path reaches that tip.")
        nodes = [end]
        while nodes[-1] != source:
            nodes.append(int(self.parents[nodes[-1]]))
        route = np.vstack((lead[:-1], graph.points[nodes[::-1]], tail[:-1][::-1]))
        if np.linalg.norm(route[0] - history[-1]) > 1e-5:
            route = np.vstack((history[-1], route))
        if arc_lengths(route)[-1] > 2.5 * np.linalg.norm(route[-1] - route[0]) + 2:
            raise ValueError("The arterial path detours too far.")
        sampled = sample_course(route)
        past = sample_course(history)
        incoming = past[-1] - past[max(0, len(past) - 13)]
        outgoing = sampled[min(12, len(sampled) - 1)] - sampled[0]
        if (incoming @ outgoing < -0.2 * np.linalg.norm(incoming) * np.linalg.norm(outgoing)
                or (len(past) > 16 and cKDTree(past[:-16]).query(sampled[1:])[0].min() < 1.5)
                or self.retraces_history(history, length, nodes)):
            raise ValueError("That path returns along the incoming branch.")
        native = np.rint(transform(sampled, graph.inverse)).astype(int) - self.origin
        if np.any(native < 0) or np.any(native >= graph.mask.shape[::-1]) or not graph.mask[tuple(native.T[::-1])].all():
            raise ValueError("The path leaves the mapped artery.")
        if not terminal_ct_support(ct, ras_to_ct, route):
            raise ValueError("The distal CT does not support this preview.")
        return transform(route, graph.inverse)

    def preview_nearby(self, history, target_ijk, ct, ras_to_ct, vessels):
        """Recover a near-edge tip click using a nearby mapped artery voxel."""
        refusal = "Choose a point inside the mapped artery."
        graph = self.centerlines
        target_ijk = np.asarray(target_ijk, dtype=float)
        history = np.asarray(history, dtype=float)
        dims = np.asarray(vessels.shape[::-1])
        if ("vein" not in vessels.masks or not len(graph.points)
                or target_ijk.shape != (3,) or not np.isfinite(target_ijk).all()
                or np.any(target_ijk < 0) or np.any(target_ijk > dims - 1)
                or history.ndim != 2 or history.shape[1] != 3
                or len(history) < 2 or not np.isfinite(history).all()):
            raise ValueError(refusal)

        target = transform(target_ijk, graph.affine)
        if np.linalg.norm(target - history[-1]) <= 45:
            raise ValueError(refusal)
        radius = 0.55
        center = np.rint(target_ijk).astype(int)
        margin = np.ceil(radius * np.linalg.norm(graph.inverse[:3, :3], axis=1)).astype(int)
        lo, hi = np.maximum(0, center - margin), np.minimum(dims, center + margin + 1)
        centers = np.indices(tuple(hi - lo)).reshape(3, -1).T + lo
        distances = np.linalg.norm(transform(centers, graph.affine) - target, axis=1)
        close = distances <= radius + 1e-6
        if vessels.has_vein_centers(centers[close]):
            raise ValueError(refusal)
        eligible = np.flatnonzero(close & vessels.exclusive_artery(centers))

        length = arc_lengths(history)
        shoulder = np.array([np.interp(max(0., length[-1] - 8.), length, axis) for axis in history.T])
        incoming = history[-1] - shoulder
        first_route = first_samples = None
        for index in eligible[np.argsort(distances[eligible], kind="stable")]:
            try:
                route = self.preview(history, centers[index], ct, ras_to_ct)
            except ValueError:
                continue
            world = transform(route, graph.affine)
            distance = arc_lengths(world)
            ahead = np.array([np.interp(8., distance, axis) for axis in world.T])
            outgoing = ahead - world[0]
            direction_scale = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
            if direction_scale < 1e-6 or incoming @ outgoing < np.sqrt(3.) / 2 * direction_scale:
                continue
            samples = sample_course(world)
            if first_route is None:
                first_route, first_samples = route, samples
            elif (cKDTree(first_samples).query(samples)[0].max() > 2
                  or cKDTree(samples).query(first_samples)[0].max() > 2):
                raise ValueError(refusal)
        if first_route is None:
            raise ValueError(refusal)
        return first_route

    def adjust(self, preview_ijk, history_ras, waypoint_ijk, ct, ras_to_ct):
        """Return a new native preview with one locally indicated course adjustment."""
        from distal_waypoint import adjust_course

        return adjust_course(self.centerlines, preview_ijk, history_ras, waypoint_ijk, ct, ras_to_ct)
