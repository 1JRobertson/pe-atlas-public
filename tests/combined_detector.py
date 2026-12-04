"""Exercise the frozen rerank and paired search without reference scans."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from arterial_patches import add_pair, best_pair, continuous_recovery, score_patches
from native_proposals import slice_proposals, wide_proposals
from run_aanet import rerank_aanet


def test_rerank():
    points = np.asarray([[10, 10, 10], [13, 10, 10], [20, 10, 10], [30, 10, 10]])
    probability = [.997, .987, .980, .976]
    candidates = [(point, p, True, False, False, 100.) for point, p in zip(points, probability)]
    alerts = rerank_aanet(candidates, np.empty((0, 3)), np.ones(3))
    assert [a["stage"] for a in alerts] == ["aanet-source", "aanet-rerank"]
    assert [a["ijk"] for a in alerts] == [points[0].tolist(), points[2].tolist()]


def test_small_clot_search():
    shape = (25, 21, 19)
    pitch = np.ones(3)
    artery = np.zeros(shape, dtype=bool)
    artery[:, 7:14, 7:14] = True
    vein = np.zeros(shape, dtype=bool)
    source = np.where(artery, 360., -780.).astype(np.float32)
    points = np.array([[6, 10, 10], [16, 10, 10]])
    for point in points:
        source[tuple(point)] = 115.
    volumes = (source, artery, vein)
    scores = np.asarray([5.2, 4.8])
    assert best_pair(volumes, points, scores, pitch) == (0, 1)
    assert best_pair(volumes, points, scores, pitch, points[:1]) is None
    assert continuous_recovery(volumes, points, pitch)
    alerts = [{"ijk": points[0].tolist()}]
    add_pair(alerts, volumes, points, scores, pitch)
    assert len(alerts) == 2 and alerts[1]["ijk"] == points[1].tolist()
    assert alerts[1]["stage"] == "small-clot-search"
    vein[11, 10, 10] = True
    assert best_pair(volumes, points, scores, pitch) is None

    # The app generates both proposal pools and patch scores from the source.
    amber = np.zeros_like(artery.T)
    proposals = slice_proposals(source.T, (artery & ~vein).T, amber, pitch[::-1])
    wide = wide_proposals(source.T, (artery & ~vein).T, amber, pitch[::-1])
    for pool in (proposals, wide):
        assert len(pool) and np.all((pool >= 0) & (pool < shape))
    assert np.isfinite(score_patches(volumes, wide, pitch)).all()


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_rerank()
    test_small_clot_search()
    print("Reranking, paired recovery, duplicate suppression, native proposals and patch inference passed.")
