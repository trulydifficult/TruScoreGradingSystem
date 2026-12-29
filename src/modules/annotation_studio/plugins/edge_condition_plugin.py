"""Human review of four full-length clockwise strips in Annotation Studio."""
from functools import partial
from threading import Event

import cv2
import numpy as np
from PyQt6.QtCore import QThreadPool, Qt
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from ..edge_document import DAMAGE, EDGES, EdgeDocument, SCHEMA, strip
from ..edge_locator import CHECKPOINT, MODEL_SHA, locate
from .finding_workspace import FindingPlugin, LocateRequest, ScanView
from .corner_detail import FindingDetail, HINTS, overlay
from ..grading_zone import ZONE, edge_guides, edge_span


class EdgeDetail(FindingDetail):
    noun = "edge"
    damage_types = DAMAGE
    whole_ratings = ()
    hints = dict(HINTS, Contour="Trace the visible physical edge with 3+ clicks. Add damage separately.")
    boundary_hint = "Boundary saved. Add any damage as a separate finding."

    def __init__(self, plugin):
        super().__init__(plugin)
        self.navigator = ScanView()
        self.navigator.setFixedHeight(90)
        self.navigator.setToolTip("Click to jump. The cyan inspection box stops at the gold grading guides.")
        self.navigator.clicked.connect(self.jump)
        self.navigator.hovered.connect(self.inspect)
        self.layout().insertWidget(1, self.navigator)
        caption = QLabel("Click the overview to jump to 2×   •   Drag with Shift to pan")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout().insertWidget(2, caption)
        for bar in (self.view.horizontalScrollBar(), self.view.verticalScrollBar()):
            bar.valueChanged.connect(self.track)
            bar.rangeChanged.connect(self.track)

    def track(self):
        if self.raw is None:
            return
        rect = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        start, end = edge_span(self.raw.shape[1])
        left, right = max(start, rect.left()), min(end, rect.right())
        self.navigator.boxes = [(left, 1, max(0, right-left), self.raw.shape[0]-2)]
        self.navigator.update()

    def jump(self, x, y):
        start, end = edge_span(self.raw.shape[1])
        x = min(max(x, start), end-1)
        self.view.zoom(1)
        self.view.zoom(2)
        self.view.centerOn(x+.5, y+.5)
        self.track()

    def load(self, image, items, turns, fit=True):
        self.view.inspection_span = edge_span(image.shape[1])
        super().load(image, items, turns, fit)
        self.navigator.display(image)
        self.track()

    def press(self, x, y, right):
        if not self.plugin.document.valid[self.plugin.key][y, x]:
            self.message.setText("Outside the scan. Mark visible pixels only.")
            return
        super().press(x, y, right)

    def receive_mask(self, token, masks, error):
        if token == self.token and masks:
            valid = self.plugin.document.valid[self.plugin.key]
            masks = [np.where(valid, score, -np.inf) for score in masks]
        super().receive_mask(token, masks, error)


class EdgeConditionPlugin(FindingPlugin):
    record_keys = EDGES
    advance_caption = "Save edge and continue   Space"

    def get_metadata(self):
        return {"name": "Edge Condition", "version": "1", "supported_formats": [SCHEMA]}

    def open_document(self, root, source, digest, width, height):
        return EdgeDocument(root, source, digest, width, height)

    def create_settings_panel(self, parent):
        self.token = 0
        self.cancelled = Event()
        self.key = EDGES[0]
        self.canvas = QStackedWidget()
        self.canvas.addWidget(QLabel("Load an upright scan to inspect the four edges.",
                                     alignment=Qt.AlignmentFlag.AlignCenter))
        self.grid = QWidget()
        grid = QVBoxLayout(self.grid)
        self.tiles, self.titles = {}, {}
        for key in EDGES:
            title = QPushButton(key)
            title.setCheckable(True)
            title.clicked.connect(partial(self.select, key))
            tile = ScanView()
            tile.clicked.connect(partial(self.open_at, key))
            tile.hovered.connect(partial(self.inspect, key))
            grid.addWidget(title)
            grid.addWidget(tile, 1)
            self.tiles[key], self.titles[key] = tile, title
        self.canvas.addWidget(self.grid)
        self.overview = ScanView()
        self.overview.clicked.connect(self.place_tip)
        self.overview.hovered.connect(self.studio_context.inspect_pixel)
        self.canvas.addWidget(self.overview)
        self.detail = EdgeDetail(self)
        self.canvas.addWidget(self.detail)
        self.panel = QScrollArea(parent)
        self.panel.setWidgetResizable(True)
        self.panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.panel.setWidget(body)
        outer = QVBoxLayout(body)
        self.ready = QLabel("Edge Condition loaded successfully")
        self.ready.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        outer.addWidget(self.ready, 1)
        self.controls = QWidget()
        self.controls.hide()
        outer.addWidget(self.controls)
        layout = QVBoxLayout(self.controls)
        layout.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        layout.addWidget(self.guide_button("Grading zone"))
        row = QHBoxLayout()
        self.pristine_button = QPushButton("Pristine edge   ·   P")
        self.pristine_button.setObjectName("pristine")
        self.pristine_button.clicked.connect(self.pristine)
        self.toggle = QPushButton()
        self.toggle.clicked.connect(self.toggle_detail)
        row.addWidget(self.pristine_button)
        row.addWidget(self.toggle)
        layout.addLayout(row)
        self.help = QLabel()
        self.help.setObjectName("instructions")
        self.help.setWordWrap(True)
        self.help.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.help)
        layout.addWidget(self.detail.controls)
        self.adjust = QPushButton()
        self.adjust.clicked.connect(self.toggle_outline)
        layout.addWidget(self.adjust)
        self.detect = QPushButton("Find edges with Dual-Contour U-Net")
        self.detect.clicked.connect(self.detect_outline)
        layout.addWidget(self.detect)
        row = QHBoxLayout()
        for title, slot in (("Undo   Ctrl+Z", self.undo), ("Redo   Ctrl+Y", partial(self.undo, True)),
                            ("Physical ID", self.edit_id)):
            button = QPushButton(title)
            button.clicked.connect(slot)
            row.addWidget(button)
            if title == "Physical ID":
                self.identity_button = button
        layout.addLayout(row)
        layout.addStretch()
        self.bind_shortcuts(dict(zip("8624", EDGES)))
        self.style_workspace()
        return self.panel

    def cancel_locator(self):
        self.cancelled.set()
        self.token += 1

    def on_deactivate(self):
        if hasattr(self, "cancelled"):
            self.cancel_locator()
            self.detail.reset()
        super().on_deactivate()

    def can_leave(self):
        if self.document and self.placing() and self.tips:
            self.help.setText("Finish placing the tips or use Ctrl+Z to undo them first.")
            return False
        return super().can_leave()

    def can_close(self):
        if self.document and self.placing() and self.tips:
            answer = QMessageBox.question(
                self.panel, "Incomplete outline", "Discard the unfinished tip placement and close?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            return answer == QMessageBox.StandardButton.Discard
        return super().can_close()

    def on_image_changed(self, image_path, image_data):
        self.cancel_locator()
        self.resume_detail = self.editing()
        self.image = image_data
        self.tips = []
        self.strips = {}
        self.detail.reset_defaults()
        self.key = next((k for k, v in self.document.labels.items() if not v["reviewed"]), EDGES[0])
        self.ready.hide()
        self.controls.show()
        for shortcut in self.shortcuts:
            shortcut.setEnabled(True)
        if self.document.quad:
            self.display_strips()
        else:
            self.start_outline()
            if CHECKPOINT.is_file():
                self.detect_outline()
            else:
                self.help.setText("No local checkpoint. Click TL, TR, BR, BL on the full scan.")

    def display_strips(self):
        self.strips = {k: strip(self.image, v["frame"])[0] for k, v in self.document.labels.items()}
        self.tips = []
        if self.resume_detail:
            self.load_detail()
        else:
            self.show_grid()

    def detect_outline(self):
        if self.tips:
            self.help.setText("Undo the placed tips before requesting another proposal.")
            return
        self.cancel_locator()
        self.cancelled = Event()
        self.help.setText("Finding edges on CPU… Click TL to switch to manual placement.")
        self.detect.setEnabled(False)
        job = LocateRequest(self.token, self.image, self.cancelled, locate)
        job.signals.ready.connect(self.located)
        QThreadPool.globalInstance().start(job)

    def located(self, token, quad, error):
        if token != self.token or not self.document:
            return
        self.detect.setEnabled(True)
        if error or quad is None:
            self.help.setText(f"Automatic outline unavailable. {error[:180]}\nClick TL, TR, BR, BL.")
            return
        try:
            self.document.set_outline(quad, dict(kind="dual_contour", sha256=MODEL_SHA))
        except ValueError as exc:
            self.help.setText(str(exc))
            return
        self.display_strips()

    def start_outline(self):
        self.studio_context.clear_inspection()
        self.canvas.setCurrentWidget(self.overview)
        self.tips = []
        self.detect.setEnabled(True)
        self.draw_tips()

    def draw_tips(self):
        view = self.image.copy()
        if self.document.quad:
            cv2.polylines(view, [np.rint(self.document.quad).astype(np.int32)], True, (40, 210, 255), 3)
        self.overview.markers = self.tips
        self.overview.display(view)
        self.refresh()

    def place_tip(self, x, y):
        self.cancel_locator()
        self.detect.setEnabled(True)
        self.tips.append([x, y])
        if len(self.tips) < 4:
            self.draw_tips()
            return
        try:
            self.document.set_outline(self.tips, {"kind": "manual"})
        except ValueError as exc:
            self.tips.pop()
            self.draw_tips()
            self.help.setText(f"{exc} Undo to correct earlier tips.")
            return
        self.document.dirty, self.document.confirmed = True, False
        self.display_strips()
        self.changed()

    def toggle_outline(self):
        if self.placing():
            self.cancel_locator()
            self.display_strips()
        elif self.can_leave():
            self.resume_detail = self.editing()
            self.start_outline()

    def placing(self):
        return self.canvas.currentWidget() is self.overview

    def toggle_detail(self):
        if self.can_leave():
            if self.editing():
                self.show_grid()
            else:
                self.load_detail()

    def inspect(self, key, x, y):
        if key in self.strips:
            self.studio_context.inspect_pixel(x, y, pixels=self.strips[key])

    def select(self, key, checked=False):
        if not self.strips or self.placing() or not self.can_leave():
            return
        self.key = key
        self.studio_context.clear_inspection()
        self.detail.reset_defaults()
        if self.editing():
            self.load_detail()
        else:
            self.refresh()

    def cycle_selection(self):
        self.select(EDGES[(EDGES.index(self.key)+1) % 4])

    def open_at(self, key, x, y):
        self.select(key)
        self.load_detail()
        self.detail.jump(x, y)

    def load_detail(self, fit=True):
        self.canvas.setCurrentWidget(self.detail)
        self.detail.load(self.strips[self.key], self.document.labels[self.key]["findings"], 0, fit)
        self.refresh()

    def show_grid(self):
        self.canvas.setCurrentWidget(self.grid)
        for key, tile in self.tiles.items():
            image = self.strips[key].copy()
            for i, item in enumerate(self.document.labels[key]["findings"], 1):
                overlay(image, item["shape"], (30, 190, 255), number=i)
            tile.display(image)
        self.refresh()

    def pristine(self):
        if not self.document or self.placing() or not self.can_leave():
            return
        try:
            self.document.mark_pristine(self.key)
        except ValueError as exc:
            self.review_hint(str(exc))
            return
        if self.editing():
            self.load_detail()
        else:
            self.show_grid()
        self.changed()
        self.studio_context.advance_review()

    def advance_within_document(self):
        if self.placing() or not self.can_leave():
            self.studio_context.update_status("Complete the outline or pending finding first.")
            return False
        try:
            next_key = self.document.advance(self.key)
        except ValueError as exc:
            if not self.editing():
                self.load_detail()
            self.review_hint(str(exc))
            return False
        self.changed()
        if next_key is None:
            return None
        if not self.studio_context.save_draft():
            return False
        self.select(next_key)
        if not self.editing():
            self.load_detail()
        self.detail.view.setFocus()
        return True

    def undo(self, redo=False):
        if not self.document:
            return
        if self.placing():
            if self.tips and not redo:
                self.tips.pop()
                self.draw_tips()
            return
        if self.editing() and self.detail.pending:
            if not redo:
                self.detail.undo_mark()
            return
        self.document.undo(redo)
        if self.editing():
            self.load_detail(fit=False)
        else:
            self.show_grid()
        self.changed()

    def refresh(self):
        doc = self.document
        if not doc:
            return
        self.panel.verticalScrollBar().setValue(0)
        placing = self.placing()
        self.guides.setVisible(not placing)
        self.detail.controls.setVisible(self.editing())
        self.toggle.setVisible(not placing)
        self.pristine_button.setVisible(not placing)
        self.help.setVisible(not self.editing())
        self.detect.setVisible(placing and CHECKPOINT.is_file())
        self.adjust.setVisible(bool(doc.quad) and not any(v["findings"] for v in doc.labels.values()))
        self.adjust.setText("Cancel outline adjustment" if placing else "Adjust four tips on scan")
        self.identity_button.setEnabled(not placing)
        name = doc.identity["image_file"]
        if placing:
            tip = ("TL", "TR", "BR", "BL")[len(self.tips)]
            self.status.setText(f"{name}   •   Card outline")
            self.help.setText(f"Click {tip} on the card. Order TL → TR → BR → BL. Ctrl+Z undoes a tip.")
            return
        pristine = self.is_pristine()
        self.pristine_button.setEnabled(not pristine)
        self.pristine_button.setText("Pristine recorded" if pristine else "Pristine edge   ·   P")
        self.toggle.setText("←   All edges   •   Esc" if self.editing() else f"Inspect {self.key}")
        count = 0
        for key, label in doc.labels.items():
            n = len(label["findings"])
            summary = "Pristine" if n and label["findings"][0]["class"] == "pristine" else f"{n} findings"
            if label["reviewed"]:
                count += 1
                summary += "   ·   Reviewed"
            self.titles[key].setChecked(key == self.key)
            self.titles[key].setText(f"{key}   •   {label['frame']['width']} px   •   {summary}")
        state = "Unsaved" if doc.dirty else ("Confirmed" if doc.confirmed else "Draft")
        source = {"outer_quad": "Saved outer quad", "dual_contour": "U-Net proposal", "manual": "Manual tips"}
        h, w = self.strips[self.key].shape[:2]
        self.display_guides({key: edge_guides(img.shape[1], img.shape[0])
                             for key, img in self.strips.items()})
        self.guides.setText(f"Grade between guides   ·   {w-2*ZONE} px" if self.guides.isChecked()
                            else "Show grading zone   ·   G")
        self.status.setText(f"{name}   •   {self.key}   •   {w} × {h}   •   {state}\n"
                            f"{source[doc.origin['kind']]}   •   {count}/4 reviewed   •   "
                            f"ID {doc.physical_card_id or 'unassigned'}")
        self.help.setText("Check all four strips before marking. Background above, card below. "
                          "Click a strip to zoom there. Tab cycles edges. P records pristine. "
                          "Space saves the edge and advances.")
