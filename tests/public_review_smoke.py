"""Open the packaged app on the public FUMPE sample and run local review."""

import json
import os
from pathlib import Path
import runpy
import time
import traceback

import numpy as np
import qt
import slicer


support = Path(os.environ["PE_ATLAS_HOME"])
app = runpy.run_path(os.environ["PE_ATLAS_WORKSTATION"])["atlas"]
start = time.monotonic()
state = "loading"
previous_result_time = 0


def check():
    global state, previous_result_time
    try:
        if time.monotonic() - start > 900:
            raise TimeoutError(f"Timed out while {state}.")
        if not app.ready:
            qt.QTimer.singleShot(200, check)
            return
        if state == "loading":
            assert app.trace_action.enabled and app.aanet_menu.enabled
            mask = app.vessel_labels.artery_volume()
            spacing = np.linalg.norm(app.aff[:3, :3], axis=0)
            for z in np.argsort(mask.sum(axis=(1, 2)))[-6:][::-1]:
                for y, row in enumerate(mask[z]):
                    edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
                    bands = [(lo, hi) for lo, hi in edges.reshape(-1, 2) if (hi - lo) * spacing[0] > 12]
                    if bands:
                        low, high = bands[0]
                        break
                else:
                    continue
                break
            else:
                raise AssertionError("No contiguous artery to exercise in the demo.")
            start_ijk = np.array([low + 2, y, z], dtype=float)
            end_ijk = np.array([high - 3, y, z], dtype=float)
            midpoint = (start_ijk + end_ijk) / 2
            trace = app.trace_review
            trace.begin()
            assert trace.click(start_ijk) and trace.click(end_ijk) and trace.path is not None
            np.testing.assert_allclose(trace.path[-1], end_ijk)
            trace.slider.setValue(trace.slider.maximum // 2)
            assert np.linalg.norm(app.focus - trace.samples[trace.slider.value]) <= spacing[2] / 2 + .01
            original = trace.path
            trace.adjust_path()
            assert trace.click(midpoint) and trace.original is original
            trace.adjust_path()
            assert trace.path is original
            trace.clear()
            assert trace.model is None
            state = "running AANet"
            result_file = app.root / "aanet-review.json"
            if result_file.exists():
                previous_result_time = result_file.stat().st_mtime_ns
            app.run_aanet()
            assert app.worker is not None
            qt.QTimer.singleShot(500, check)
            return
        if app.worker is not None:
            qt.QTimer.singleShot(500, check)
            return
        result_file = app.root / "aanet-review.json"
        assert result_file.stat().st_mtime_ns > previous_result_time, app.status.text
        result = json.loads(result_file.read_text())
        assert result["version"] == 2
        output = (support / "workstation.log").read_text()
        assert "source checks and reranking kept" in output
        assert "small-clot search is checking" in output
        actions = [a for a in app.aanet_menu.actions() if a.text.startswith("Alert ")]
        assert len(actions) == len(result["marks"])
        if actions:
            actions[0].trigger()
            np.testing.assert_allclose(app.inv @ np.r_[app.focus, 1], [*result["marks"][0]["ijk"], 1], atol=.01)
        else:
            assert any(a.text == "No alerts" for a in app.aanet_menu.actions())
        (support / "public-review-passed").write_text(f"{len(actions)} experimental alerts\n")
        slicer.app.quit()
    except Exception:
        (support / "public-review-error").write_text(traceback.format_exc())
        slicer.app.quit()


qt.QTimer.singleShot(200, check)
