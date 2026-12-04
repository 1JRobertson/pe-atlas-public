"""Trace connected centerlines within a native-grid artery mask."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


def sample_course(points):
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    samples = np.r_[np.arange(0, lengths[-1], 0.25), lengths[-1]]
    return np.column_stack([np.interp(samples, lengths, axis) for axis in points.T])


class ArteryCenterlines:
    def __init__(self, artery, affine):
        from skimage.morphology import skeletonize

        self.affine = affine
        axes = [np.flatnonzero(artery.any(axis=tuple(i for i in range(3) if i != axis))) for axis in range(3)]
        self.points = np.empty((0, 3))
        if any(not len(indices) for indices in axes):
            return
        box = tuple(slice(indices[0], indices[-1] + 1) for indices in axes)
        self.mask = np.pad(artery[box], 1)
        self.origin = np.array([part.start - 1 for part in box])
        self.inverse = np.linalg.inv(affine)
        indices = np.argwhere(skeletonize(self.mask))
        if not len(indices):
            return
        self.points = (indices + self.origin)[:, ::-1] @ affine[:3, :3].T + affine[:3, 3]
        self.tree = cKDTree(self.points)
        edges = cKDTree(indices).query_pairs(np.sqrt(3) + 1e-8, output_type="ndarray")
        a, b = edges.T
        distance = np.linalg.norm(self.points[a] - self.points[b], axis=1)
        size = len(self.points)
        graph = coo_matrix((distance, (a, b)), shape=(size, size)).tocsr()
        self.graph = graph + graph.T
