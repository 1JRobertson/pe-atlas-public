"""Exercise native-grid distal preview routing, CT orientation and graph connectivity."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from artery_graph import ArteryCenterlines
from artery_landmarks import VesselLabels
from distal_waypoint import entirely_inside, local_voxel_path
from distal_tip_trace import DistalTipTracer, transform


def refused(call, message):
    try:
        call()
    except ValueError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected refusal containing {message!r}")



def check_waypoint():
    k, j, i = np.ogrid[:34, :42, :118]
    trunk = ((k - 14) ** 2 + (j - 16) ** 2 <= 25) & (i >= 3) & (i <= 113)
    daughter = ((k - 14) ** 2 + (i - 41) ** 2 <= 4) & (j >= 16) & (j < 34)
    artery = trunk | daughter
    affine = np.array([[0, -.8, 0, 90], [1., 0, 0, -17], [0, 0, 1.2, 7], [0, 0, 0, 1.]])
    graph = ArteryCenterlines(artery, affine)
    tracer = DistalTipTracer(graph)
    inverse = np.linalg.inv(affine)
    ct = np.where(artery, 290, -840).astype(np.int16)
    history = transform(np.array([[8, 16, 14], [12, 16, 14], [18, 16, 14]]), affine)
    # Use a transposed and reversed CT storage grid independently of the native artery grid.
    ct_reordered = ct.transpose(1, 0, 2)[::-1]
    storage = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, ct.shape[1] - 1], [0, 0, 0, 1.]])
    ras_to_ct = storage @ inverse
    preview = tracer.preview(history, [102, 16, 14], ct_reordered, ras_to_ct)
    original = preview.copy()
    waypoint = np.array([68.2, 19.2, 14.])
    corrected = tracer.adjust(preview, history, waypoint, ct_reordered, ras_to_ct)
    np.testing.assert_array_equal(preview, original)
    np.testing.assert_array_equal(corrected[[0, -1]], preview[[0, -1]])
    np.testing.assert_array_equal(corrected[:25], preview[:25])
    np.testing.assert_array_equal(corrected[-15:], preview[-15:])
    assert np.min(np.linalg.norm(corrected - waypoint, axis=1)) < 1e-7
    world = transform(corrected, affine)
    assert entirely_inside(graph, world[:-1], world[1:]).all()
    for click, reason in (([68, 16, 14], "already lies"), ([68, 26, 14], "mapped artery"),
                          ([21, 19, 14], "either end"), ([41, 22, 14], "another mapped branch")):
        refused(lambda: tracer.adjust(preview, history, click, ct_reordered, ras_to_ct), reason)
    dark = ct.copy()
    dark[:, :, 58:75] = -750
    refused(lambda: tracer.adjust(preview, history, waypoint, dark, inverse), "waypoint CT")
    refused(lambda: tracer.adjust(preview, history[::-1], waypoint, ct, inverse), "active branch")
    np.testing.assert_array_equal(preview, original)

    # A missing strip across the initial guide forces a native-voxel bypass.
    narrowed = artery.copy()
    narrowed[14, 17:21, 61:65] = False
    narrowed_graph = ArteryCenterlines(narrowed, affine)
    guide = np.array([[53, 16, 14], [62, 19, 14], [66, 19, 14], [76, 16, 14]], float)
    guide = transform(guide, affine)
    assert not entirely_inside(narrowed_graph, guide[:-1], guide[1:]).all()
    path = local_voxel_path(narrowed_graph, ct_reordered, ras_to_ct, guide[2], guide)
    assert path is not None and entirely_inside(narrowed_graph, path[:-1], path[1:]).all()
    np.testing.assert_allclose(path[[0, -1]], guide[[0, -1]], atol=1e-7)
    assert np.min(np.linalg.norm(path - guide[2], axis=1)) < 1e-7


def main():
    k, j, i = np.ogrid[:24, :24, :112]
    artery = ((k - 12) ** 2 + (j - 10) ** 2 <= 4) & (i >= 4) & (i <= 104)
    affine = np.array([[0, -0.9, 0, 30], [1, 0, 0, -7], [0, 0, 1.2, 12], [0, 0, 0, 1.]])
    ct = np.where(artery, 275, -770).astype(np.int16)
    graph = ArteryCenterlines(artery, affine)
    tracer = DistalTipTracer(graph)
    prior = transform(np.array([[7, 10, 12], [11, 10, 12], [17, 10, 12]]), affine)
    target = np.array([99., 10., 12.])
    # Simulate Slicer storing its loaded CT in the opposite slice order.
    flip = np.eye(4)
    flip[2, 2] = -1
    flip[2, 3] = ct.shape[0] - 1
    ras_to_ct = flip @ np.linalg.inv(affine)
    route = tracer.preview(prior, target, ct[::-1], ras_to_ct)
    np.testing.assert_allclose(route[0], [17, 10, 12], atol=1e-7)
    np.testing.assert_allclose(route[-1], target, atol=1e-7)
    assert artery[tuple(np.rint(route).astype(int).T[::-1])].all()
    assert tracer.preview(prior, target, ct, np.linalg.inv(affine)).shape == route.shape
    refused(lambda: tracer.preview(prior, [47, 10, 12], ct, np.linalg.inv(affine)), "45 mm")
    refused(lambda: tracer.preview(prior, [99, 4, 12], ct, np.linalg.inv(affine)), "mapped artery")
    refused(lambda: tracer.preview(prior, target, np.full_like(ct, -700), np.linalg.inv(affine)), "CT")
    refused(lambda: tracer.preview(prior[::-1], target, ct, np.linalg.inv(affine)), "incoming branch")

    vessels = VesselLabels.__new__(VesselLabels)
    vessels.shape = artery.shape
    empty_vein = np.zeros_like(artery)
    vessels.masks = {"artery": np.packbits(artery, axis=2, bitorder="little"),
                     "vein": np.packbits(empty_vein, axis=2, bitorder="little")}
    edge = np.array([99., 12.52, 12.])
    assert not vessels.exclusive_artery(edge)
    snapped = tracer.preview_nearby(prior, edge, ct[::-1], ras_to_ct, vessels)
    np.testing.assert_allclose(snapped[-1], [99, 12, 12], atol=1e-7)
    refused(lambda: tracer.preview_nearby(prior, [99, 13, 12], ct, np.linalg.inv(affine), vessels),
            "mapped artery")
    empty_vein[12, 12, 99] = True
    vessels.masks["vein"] = np.packbits(empty_vein, axis=2, bitorder="little")
    refused(lambda: tracer.preview_nearby(prior, edge, ct, np.linalg.inv(affine), vessels),
            "mapped artery")

    # A corner contact between branches has no face-connected arterial passage.
    corner = np.zeros_like(artery)
    corner[12, 10, 4:61] = True
    corner[12, 11, 61:105] = True
    separate = DistalTipTracer(ArteryCenterlines(corner, affine))
    refused(lambda: separate.preview(prior, [99, 11, 12], ct, np.linalg.inv(affine)), "connected arterial path")


if __name__ == "__main__":
    main()
    check_waypoint()
    print("Distal tip routing, CT orientation and refusals passed.")
