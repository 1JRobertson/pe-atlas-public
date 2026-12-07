"""Interactive arterial course review on the original CT."""

import numpy as np
import qt
import slicer
import vtk

from artery_graph import ArteryCenterlines
from artery_trace import trace_between
from distal_tip_trace import DistalTipTracer, arc_lengths, transform


class TraceReview:
    def __init__(self, app, row):
        self.app = app
        self.row = row
        self.hint = qt.QLabel()
        row.layout().addWidget(self.hint)
        self.slider = qt.QSlider(qt.Qt.Horizontal)
        self.slider.setAccessibleName("Distance along the artery")
        self.slider.connect("valueChanged(int)", self.show_position)
        row.layout().addWidget(self.slider, 1)
        self.adjust = qt.QPushButton("Adjust path")
        self.adjust.connect("clicked()", self.adjust_path)
        row.layout().addWidget(self.adjust)
        close = qt.QPushButton("Close")
        close.connect("clicked()", self.clear)
        row.layout().addWidget(close)
        self.model = None
        self.tracer = None
        self.armed = None
        self.clear()

    def clear(self):
        if self.model is not None:
            self.app.remove_owned(self.model)
            self.app.case_nodes.remove(self.model)
            self.model = None
        self.armed = self.start = self.path = self.original = self.history = None
        self.row.hide()

    def begin(self):
        app = self.app
        if not app.ready or "artery" not in app.vessel_labels.masks:
            return
        self.clear()
        if not app.edit_bar.isHidden():
            app.mode("")
        if app.branch_steps is not None:
            history = app.branch_steps[:app.slider.value + 1]
            candidate = transform(history[-1], app.inv)
            if app.vessel_labels.exclusive_artery(candidate):
                self.history = history
                self.start = candidate
            app.leave_branch()
        self.adjust.hide()
        self.slider.hide()
        self.armed = "tip" if self.start is not None else "start"
        self.hint.setText("Click the next artery point on the CT." if self.start is not None
                          else "Click a starting artery point on the CT.")
        self.row.show()

    def click(self, point):
        if self.armed is None:
            return False
        app = self.app
        vessels = app.vessel_labels
        if self.armed == "start":
            if vessels.exclusive_artery(point):
                self.start = point
                self.armed = "tip"
                app.jump(transform(point, app.aff), mark=True)
                self.hint.setText("Scroll the CT and click the next artery point.")
            else:
                self.hint.setText("Choose a point inside the mapped artery.")
            return True
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            if self.armed == "waypoint":
                new_path = self.with_waypoint(point)
                self.original = self.path
            else:
                new_path = self.to_tip(point)
            self.armed = None
            self.show_path(new_path)
        except ValueError as exc:
            self.hint.setText(str(exc))
        finally:
            qt.QApplication.restoreOverrideCursor()
        return True

    def source_grid(self):
        matrix = vtk.vtkMatrix4x4()
        self.app.vol.GetRASToIJKMatrix(matrix)
        return slicer.util.arrayFromVolume(self.app.vol), slicer.util.arrayFromVTKMatrix(matrix)

    def to_tip(self, point):
        app = self.app
        vessels = app.vessel_labels
        length = np.linalg.norm(app.aff[:3, :3] @ (point - self.start))
        self.long_route = length > 45
        if not self.long_route:
            return trace_between(vessels, app.aff, self.start, point, previous=self.history)
        if self.history is None:
            raise ValueError("Choose a point within 45 mm or start from a followed artery.")
        if self.tracer is None:
            self.tracer = DistalTipTracer(ArteryCenterlines(vessels.artery_volume(), app.aff))
        ct, ras_to_ct = self.source_grid()
        if vessels.exclusive_artery(point):
            return self.tracer.preview(self.history, point, ct, ras_to_ct)
        return self.tracer.preview_nearby(self.history, point, ct, ras_to_ct, vessels)

    def with_waypoint(self, point):
        app = self.app
        if self.long_route:
            ct, ras_to_ct = self.source_grid()
            return self.tracer.adjust(self.path, self.history, point, ct, ras_to_ct)
        first = trace_between(app.vessel_labels, app.aff, self.start, point, previous=self.history)
        second = trace_between(app.vessel_labels, app.aff, first[-1], self.path[-1],
                               previous=transform(first, app.aff))
        return np.vstack((first, second[1:]))

    def adjust_path(self):
        if self.armed == "waypoint":
            self.armed = None
            self.adjust.setText("Adjust path")
            self.show_position(self.slider.value)
        elif self.original is not None:
            original, self.original = self.original, None
            self.show_path(original)
        else:
            self.armed = "waypoint"
            self.adjust.setText("Cancel adjustment")
            self.hint.setText("Click the intended artery where the path turns.")

    def show_path(self, path):
        self.path = path
        app = self.app
        if self.model is None:
            self.model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode")
            self.model.CreateDefaultDisplayNodes()
            self.model.SetHideFromEditors(True)
            display = self.model.GetDisplayNode()
            display.SetColor(1., .30, .74)
            display.SetAmbient(.85)
            display.SetVisibility2D(True)
            self.model.SetSelectable(False)
            app.case_nodes.append(self.model)
        world = transform(path, app.aff)
        app.draw_courses(self.model, [world], .85)
        distances = arc_lengths(world)
        self.positions = np.linspace(0., distances[-1], int(np.ceil(distances[-1])) + 1)
        self.samples = np.column_stack([np.interp(self.positions, distances, axis) for axis in world.T])
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(self.samples) - 1)
        self.slider.setValue(len(self.samples) - 1)
        self.slider.blockSignals(False)
        self.slider.show()
        self.adjust.setText("Undo adjustment" if self.original is not None else "Adjust path")
        self.adjust.show()
        self.show_position(self.slider.value)

    def show_position(self, index):
        if self.path is None or self.armed == "waypoint":
            return
        self.app.jump(self.samples[index], mark=True)
        self.hint.setText(f"{self.positions[index]:.1f} / {self.positions[-1]:.1f} mm")
