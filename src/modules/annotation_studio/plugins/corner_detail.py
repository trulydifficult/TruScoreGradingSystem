"""Focused corner editor. Screen and model coordinates never replace source geometry."""
from copy import deepcopy
from functools import lru_cache, partial
from uuid import uuid4

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRunnable, Qt, QThreadPool, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QShortcut, QKeySequence
from PyQt6.QtWidgets import (
    QButtonGroup, QGraphicsScene, QGraphicsView, QGridLayout, QHBoxLayout,
    QLabel, QListWidget, QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from ..corner_sam import ranked_masks
from ..corner_document import DEFECTS, SCALES, SEVERITY, rating_name
from ..corner_geometry import (
    decode_mask, encode_mask, rotate_pixels, rotate_point, transform_shape, validate_shape,
)

TOOLS = ("Point", "Line", "Polygon", "Contour", "Brush", "SAM 2")
DAMAGE_TYPES = ("whitening", "tip_loss", "wear", *DEFECTS[1:])
TIP_CAPTIONS = ("Trace", "Minor", "Visible", "Slight", "Moderate", "Heavy", "Major")
SEVERITY_HELP = (
    "Trace — a pinpoint or faint change visible under magnification.",
    "Minor — a small, distinct mark confined to one spot.",
    "Moderate — clear local damage, such as a short split or visible chip.",
    "Significant — pronounced damage affecting a section of the corner.",
    "Severe — extensive loss, deep separation or crushing.",
)
HINTS = {
    "Point": "Click a spot. Select severity and press Enter.",
    "Line": "Click both endpoints of the damage, choose severity and add the finding.",
    "Polygon": "Click around the damage. Right-click undoes a vertex. Enter closes it.",
    "Contour": "Trace the visible edge through the tip (3+ clicks). Add Tip condition separately for point loss.",
    "Brush": "Paint damaged pixels. Right-drag to erase.",
    "SAM 2": "Left-click damage, right-click background. Review the mask before adding it.",
}


@lru_cache(maxsize=48)
def brush_tip(diameter):
    """Rasterize a disk of the requested diameter, including even sizes."""
    axis = np.arange(diameter) - (diameter-1)/2
    return (axis[:, None]**2 + axis**2 <= (diameter/2)**2).astype(np.uint8)


def brush_segment(mask, start, end, diameter, value):
    # OpenCV line thickness rounds several different widths to the same
    # footprint. Stamp our exact disk along a one-pixel path instead.
    x0, y0 = (max(0, min(a, b)-diameter) for a, b in zip(start, end))
    x1, y1 = (max(a, b)+diameter+1 for a, b in zip(start, end))
    target = mask[y0:y1, x0:x1]
    stroke = np.zeros_like(target)
    cv2.line(stroke, (start[0]-x0, start[1]-y0), (end[0]-x0, end[1]-y0), 1)
    target[cv2.dilate(stroke, brush_tip(diameter)) != 0] = value


def pixmap(bgr):
    data = np.ascontiguousarray(bgr)
    h, w = data.shape[:2]
    return QPixmap.fromImage(QImage(data.data, w, h, data.strides[0], QImage.Format.Format_BGR888))


def overlay(image, shape, color, *, number=None):
    """Draw markings only on a display copy. Preserve the native scan for inference."""
    if shape["kind"] == "review":
        return
    if shape["kind"] == "mask":
        region = decode_mask(shape["bits"], image.shape[:2]).astype(bool)
        image[region] = image[region] * 0.45 + np.asarray(color) * 0.55
        rows, cols = np.where(region)
        if not len(rows):
            return
        x, y = int(cols[0]), int(rows[0])
    else:
        pts = np.asarray(shape["vertices"], np.int32)
        if not len(pts):
            return
        x, y = map(int, pts[0])
        cv2.polylines(image, [pts], shape["kind"] == "polygon", color, 1)
        for pt in pts:
            cv2.circle(image, tuple(pt), 2, color, 1)
    if number is not None:
        label = str(number)
        org = (max(2, min(image.shape[1]-24, x+6)), max(15, y-4))
        cv2.putText(image, label, org, cv2.FONT_HERSHEY_SIMPLEX, .48, (0,0,0), 3)
        cv2.putText(image, label, org, cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1)


class RequestSignals(QObject):
    ready = pyqtSignal(int, object, str)


class MaskRequest(QRunnable):
    def __init__(self, token, image, prompts):
        super().__init__()
        self.signals = RequestSignals()
        self.token, self.image, self.prompts = token, image, prompts

    def run(self):
        try:
            from ..corner_sam import propose_scores
            masks = propose_scores(self.image, self.prompts)
        except Exception as exc:
            self.signals.ready.emit(self.token, [], str(exc))
        else:
            self.signals.ready.emit(self.token, masks, "")


def paint_guides(painter, lines):
    """Thin screen-space dashes over the viewport, never the scan or mask."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for color, thickness in ((QColor(10, 18, 36, 175), 2.4), (QColor("#ffda61"), 1.2)):
        pen = QPen(color)
        pen.setCosmetic(True)
        pen.setWidthF(thickness)
        pen.setDashPattern([6/thickness, 4/thickness])
        painter.setPen(pen)
        for a, b in lines:
            painter.drawLine(QPointF(*a), QPointF(*b))
    painter.restore()


class DetailView(QGraphicsView):
    pressed = pyqtSignal(int, int, bool)
    dragged = pyqtSignal(int, int)
    inspected = pyqtSignal(int, int)
    released = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.image_item = self.scene().addPixmap(QPixmap())
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.panning = None
        self.fit = True
        self.side = 0
        self.guides = []
        self.inspection_span = None

    def drawForeground(self, painter, rect):
        if self.guides:
            painter.save()
            painter.setClipRect(self.image_item.boundingRect(), Qt.ClipOperation.IntersectClip)
            paint_guides(painter, self.guides)
            painter.restore()

    def display(self, image):
        self.side, self.columns = image.shape[:2]
        self.image_item.setPixmap(pixmap(image))
        self.update_extent()
        if self.fit:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def update_extent(self):
        left, right = (0, self.columns) if self.fit or not self.inspection_span else self.inspection_span
        self.setSceneRect(left, 0, right-left, self.side)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fit and self.side:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def zoom(self, factor):
        if not self.side:
            return
        if factor is None:
            self.fit = True
            self.update_extent()
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        else:
            self.fit = False
            self.update_extent()
            if factor == 1:
                self.resetTransform()
            else:
                scale = self.transform().m11()
                ratio = max(.25, min(32, scale * factor)) / scale
                self.scale(ratio, ratio)

    def wheelEvent(self, event):
        self.zoom(1.3 if event.angleDelta().y() > 0 else 1/1.3)
        event.accept()

    def pixel(self, event):
        p = self.mapToScene(event.pos())
        if 0 <= p.x() < self.columns and 0 <= p.y() < self.side:
            return int(p.x()), int(p.y())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton or event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.panning = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif (point := self.pixel(event)) is not None:
            self.pressed.emit(*point, event.button() == Qt.MouseButton.RightButton)

    def mouseMoveEvent(self, event):
        if self.panning is not None:
            delta = event.pos() - self.panning
            self.panning = event.pos()
            for bar, amount in ((self.horizontalScrollBar(), delta.x()), (self.verticalScrollBar(), delta.y())):
                bar.setValue(bar.value() - amount)
        elif (point := self.pixel(event)) is not None:
            self.inspected.emit(*point)
            if event.buttons():
                self.dragged.emit(*point)

    def mouseReleaseEvent(self, event):
        self.panning = None
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.released.emit()


class FindingDetail(QWidget):
    """One pending finding. Only explicit acceptance updates the durable document."""

    noun = "corner"
    whole_ratings = SCALES
    damage_types = DAMAGE_TYPES
    hints = HINTS
    boundary_hint = "Edge saved. Add Tip condition separately if the point shows damage."

    def __init__(self, plugin):
        super().__init__()
        self.plugin = plugin
        self.token = 0
        self.raw = None
        self.mask = None
        self.edit_id = None
        self.vertices = []
        self.strokes = []
        self.prompts = []
        self.brush_from = None
        self.method = "manual"
        self.candidates = {}
        self.drawing = None
        self.busy = False
        self.show_marks = True
        self.severity = None
        self.tool = "SAM 2"
        self.default_tool = "SAM 2"
        self.logits = []
        self.turns = 0
        self.items = []
        layout = QVBoxLayout(self)
        self.nav = QButtonGroup(self)
        row = QHBoxLayout()
        for index, key in enumerate(self.plugin.record_keys):
            button = QPushButton(key)
            button.setCheckable(True)
            self.nav.addButton(button, index)
            row.addWidget(button)
        self.nav.idClicked.connect(self.switch_corner)
        layout.addLayout(row)
        self.view = DetailView()
        self.view.pressed.connect(self.press)
        self.view.dragged.connect(self.drag)
        self.view.released.connect(self.release)
        self.view.inspected.connect(self.inspect)
        layout.addWidget(self.view, 1)
        row = QHBoxLayout()
        for title, factor in (("−", 1/1.5), ("1:1", 1), ("+", 1.5), ("Fit", None)):
            button = QPushButton(title)
            button.clicked.connect(partial(self.view.zoom, factor))
            row.addWidget(button)
        self.visibility = QPushButton("Hide marks")
        self.visibility.clicked.connect(self.toggle_marks)
        row.addWidget(self.visibility)
        layout.addLayout(row)
        info = QLabel(f"Wheel to zoom   ·   Shift-drag to pan   ·   Tab for next {self.noun}")
        info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(info)

        self.controls = QWidget()
        panel = QVBoxLayout(self.controls)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.setSpacing(5)

        def heading(title):
            label = QLabel(title)
            label.setObjectName("section")
            panel.addWidget(label)
            return label

        heading("Annotation type")
        self.message = QLabel()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        self.message.setObjectName("instructions")
        buttons = QGridLayout()
        for col in range(3):
            buttons.setColumnStretch(col, 1)
        self.tools = QButtonGroup(self)
        for index, name in enumerate(TOOLS):
            button = QPushButton(name)
            button.setCheckable(True)
            self.tools.addButton(button, index)
            buttons.addWidget(button, index//3, index%3)
            button.setToolTip(self.hints[name])
        self.tools.idClicked.connect(self.set_tool)
        self.radius = QSpinBox()
        self.radius.setRange(1, 48)
        self.radius.setValue(5)
        self.radius.setSuffix(" px")
        self.radius.setToolTip("Brush diameter in source pixels")
        self.brush_controls = QWidget()
        brush_row = QHBoxLayout(self.brush_controls)
        brush_row.setContentsMargins(0, 0, 0, 0)
        brush_row.addWidget(QLabel("Brush and eraser diameter"))
        brush_row.addWidget(self.radius, 1)
        self.threshold_panel = QWidget()
        threshold_row = QHBoxLayout(self.threshold_panel)
        threshold_row.setContentsMargins(0, 0, 0, 0)
        self.threshold = QSlider(Qt.Orientation.Horizontal)
        self.threshold.setRange(-24, 64)
        self.threshold.setToolTip("SAM logit cutoff from −6 to +16 in 0.25 steps. Higher tightens the mask.")
        self.threshold_label = QPushButton("Cutoff 0.00")
        self.threshold_label.setToolTip("Reset to the SAM default")
        self.threshold_label.clicked.connect(lambda: self.threshold.setValue(0))
        self.threshold.valueChanged.connect(self.rethreshold)
        for widget in (QLabel("Wider"), self.threshold, QLabel("Tighter"), self.threshold_label):
            threshold_row.addWidget(widget)
        panel.addLayout(buttons)
        panel.addWidget(self.brush_controls)
        panel.addWidget(self.threshold_panel)
        self.alternate = QPushButton("Next SAM mask")
        self.alternate.clicked.connect(self.next_mask)
        self.alternate.hide()
        panel.addWidget(self.alternate)
        self.damage_title = heading("Damage type")
        self.damage_controls = QWidget()
        damage = QGridLayout(self.damage_controls)
        damage.setContentsMargins(0, 0, 0, 0)
        self.damage_group = QButtonGroup(self)
        self.damage_buttons = {}
        for col in range(3):
            damage.setColumnStretch(col, 1)
        for index, field in enumerate(self.damage_types):
            button = QPushButton(rating_name(field))
            button.setCheckable(True)
            self.damage_group.addButton(button, index)
            self.damage_buttons[field] = button
            damage.addWidget(button, index // 3, index % 3)
        self.damage_group.idClicked.connect(lambda i: self.choose_damage(self.damage_types[i]))
        panel.addWidget(self.damage_controls)
        self.score_hint = heading("Severity of damage")
        scores = QGridLayout()
        self.scores = QButtonGroup(self)
        for i in range(1, len(SCALES["tip_loss"])):
            button = QPushButton()
            button.setCheckable(True)
            self.scores.addButton(button, i)
            scores.addWidget(button, (i-1)//5, (i-1)%5)
            self.shortcut(f"Alt+{i}", partial(self.rate_and_save, i))
        self.scores.idClicked.connect(self.set_score)
        panel.addLayout(scores)
        self.choose_damage("whitening")
        panel.addWidget(self.message)
        row = QHBoxLayout()
        self.commit = QPushButton("Add finding   ↵")
        self.commit.setObjectName("commit")
        self.commit.clicked.connect(self.accept)
        row.addWidget(self.commit, 2)
        cancel = QPushButton("Cancel   Esc")
        cancel.clicked.connect(self.cancel)
        row.addWidget(cancel)
        panel.addLayout(row)
        self.finding_title = heading("Findings")
        self.listing = QListWidget()
        self.listing.setMinimumHeight(58)
        self.listing.setMaximumHeight(88)
        self.listing.itemClicked.connect(self.edit)
        panel.addWidget(self.listing)
        self.remove = QPushButton("Remove selected finding")
        self.remove.clicked.connect(self.remove_item)
        panel.addWidget(self.remove)
        self.shortcut("Return", self.accept)
        self.shortcut("Enter", self.accept)
        self.shortcut("Esc", self.cancel)
        self.set_tool(TOOLS.index(self.default_tool))

    def shortcut(self, key, slot):
        shortcut = QShortcut(QKeySequence(key), self, activated=slot)
        shortcut.setAutoRepeat(False)

    def switch_corner(self, index):
        self.plugin.select(self.plugin.record_keys[index])
        self.nav.button(self.plugin.record_keys.index(self.plugin.key)).setChecked(True)

    def inspect(self, u, v):
        self.plugin.inspect(self.plugin.key, u, v)

    @property
    def pending(self):
        return bool(self.edit_id or self.vertices or self.prompts or self.mask is not None
                    or (self.tool == "Point" and self.category in self.whole_ratings and self.severity))

    def reset_defaults(self):
        """Start a fresh corner without carrying the previous mark's controls across."""
        self.default_tool = "SAM 2"
        self.radius.setValue(5)
        self.show_marks = True
        self.visibility.setText("Hide marks")
        self.reset()
        self.threshold.setValue(0)

    def reset(self):
        self.token += 1
        self.busy = False
        self.release()
        self.vertices, self.prompts, self.candidates, self.strokes = [], [], {}, []
        self.logits = []
        self.edit_id = self.mask = None
        self.method = "manual"
        self.sam_cutoff = None
        self.commit.show()
        self.commit.setText("Add finding   ↵")
        self.remove.setText("Remove selected finding")
        self.remove.hide()
        self.listing.clearSelection()
        self.alternate.hide()
        self.choose_damage("whitening")
        self.set_tool(TOOLS.index(self.default_tool))

    def cancel(self):
        if self.pending:
            self.reset()
            self.render()
        else:
            self.plugin.show_grid()

    def load(self, image, items, turns, fit=True):
        self.reset()
        self.raw, self.items, self.turns = image, items, turns
        self.listing.clear()
        self.finding_title.setText(f"{self.plugin.key} findings   ·   {len(items)}")
        for i, item in enumerate(items, 1):
            field = item["class"]
            if field == "pristine":
                self.listing.addItem(f"{i}   Pristine {self.noun} — No Damage")
                self.message.setText("Select the pristine finding to remove it before marking damage.")
                continue
            scale = SCALES.get(field, SEVERITY)
            severity = f"  •  {scale[item['severity']]}" if item["severity"] else ""
            if item["method"] == "corner_model" and item["severity"] is None:
                severity = "   •   Review"
                self.message.setText("Click a suggested finding to review it. Rate and accept or reject.")
            shape = item["shape"]["kind"]
            location = "" if shape == "review" else f"   ·   {shape}"
            name = "Physical boundary" if field == "physical_boundary" else rating_name(field)
            self.listing.addItem(f"{i}   {name}{severity}{location}")
        self.nav.button(self.plugin.record_keys.index(self.plugin.key)).setChecked(True)
        if fit:
            self.view.fit = True
        self.render()

    def reorient(self, image, items, turns):
        """Rotate display-only edit state with the crop, including uncommitted work."""
        delta = turns - self.turns
        if not delta:
            return
        self.release()
        size = len(image)
        self.vertices = [rotate_point(pt, size, delta) for pt in self.vertices]
        self.prompts = [(*rotate_point((x, y), size, delta), sign) for x, y, sign in self.prompts]
        if self.mask is not None:
            self.mask = rotate_pixels(self.mask, delta)
        self.strokes = [None if m is None else rotate_pixels(m, delta) for m in self.strokes]
        self.logits = [rotate_pixels(m, delta) for m in self.logits]
        if self.candidates:
            self.candidates = {rank: rotate_pixels(m, delta) for rank, m in self.candidates.items()}
        self.raw, self.items, self.turns = image, items, turns
        center = self.view.mapToScene(self.view.viewport().rect().center())
        self.render()
        if not self.view.fit:
            # QGraphicsView positions are continuous, with pixel centers at i + 0.5.
            x, y = rotate_point((center.x()-.5, center.y()-.5), size, delta)
            self.view.centerOn(x+.5, y+.5)

    def toggle_marks(self):
        self.show_marks = not self.show_marks
        self.visibility.setText("Hide marks" if self.show_marks else "Show marks")
        self.render()

    def render(self):
        if self.raw is None:
            return
        image = self.raw.copy()
        if self.show_marks:
            for i, item in enumerate(self.items, 1):
                if item["id"] != self.edit_id:
                    overlay(image, item["shape"], (30, 190, 255), number=i)
            if self.mask is not None:
                active = self.mask != 0
                image[active] = image[active]*.45 + np.array([230, 235, 0])*.55
            if self.vertices:
                overlay(image, {"kind": self.tool.lower(), "vertices": self.vertices}, (245,240,60))
            for x, y, sign in self.prompts:
                cv2.drawMarker(image, (x, y), (0,255,0) if sign else (0,0,255),
                               cv2.MARKER_CROSS, 9, 1)
        self.view.display(image)

    def choose_damage(self, field):
        self.damage_buttons[field].setChecked(True)
        self.category = field
        scale = SCALES.get(field, SEVERITY)
        for i in range(1, len(SCALES["tip_loss"])):
            button = self.scores.button(i)
            button.setVisible(self.tool != "Contour" and i < len(scale))
            if i < len(scale):
                caption = TIP_CAPTIONS[i-1] if field == "tip_loss" else scale[i]
                button.setText(f"{i}\n{caption}")
                button.setToolTip(scale[i] if field in SCALES else SEVERITY_HELP[i-1])
        self.set_score(0)
        if self.tool == "Point" and field in self.whole_ratings:
            self.message.setText(f"Click a location if useful, or rate the whole {self.noun}.")

    def set_score(self, value):
        scale = SCALES.get(self.category, SEVERITY)
        if not 0 <= value < len(scale):
            return
        self.severity = value or None
        if not value:
            self.scores.setExclusive(False)
            for button in self.scores.buttons():
                button.setChecked(False)
            self.scores.setExclusive(True)
            if not self.busy:
                self.message.setText(self.hints[self.tool])
            return
        self.scores.button(value).setChecked(True)
        if not self.busy:
            self.message.setText(scale[value] if self.category in SCALES else SEVERITY_HELP[value-1])

    def rate_and_save(self, value):
        if self.tool != "Contour" and value < len(SCALES.get(self.category, SEVERITY)):
            self.set_score(value)
            self.accept()

    def set_tool(self, idx, *, remember=True):
        tool = TOOLS[idx]
        if self.pending and tool != self.tool and not (
                self.mask is not None and tool == "Brush" and not self.busy):
            self.message.setText("Add or cancel the current finding first.")
            self.tools.button(TOOLS.index(self.tool)).setChecked(True)
            return
        if remember and not self.pending:
            self.default_tool = tool
        self.threshold_panel.setVisible(tool == "SAM 2")
        self.brush_controls.setVisible(tool == "Brush")
        if tool != "SAM 2":
            self.alternate.hide()
        self.tool = tool
        self.tools.button(idx).setChecked(True)
        self.damage_title.setVisible(tool != "Contour")
        self.damage_controls.setVisible(tool != "Contour")
        self.score_hint.setVisible(tool != "Contour")
        for button in self.scores.buttons():
            button.setVisible(tool != "Contour" and self.scores.id(button) < len(SCALES.get(self.category, SEVERITY)))
        self.message.setText(self.hints[tool])

    def press(self, x, y, right):
        if self.plugin.is_pristine():
            self.message.setText("Select the pristine finding and remove it before adding damage.")
            return
        if self.busy:
            self.message.setText("Preparing the mask. Wait to refine it or press Esc to cancel.")
            return
        if not self.show_marks:
            self.toggle_marks()
        if self.tool == "SAM 2":
            if right and not self.prompts:
                self.message.setText("Start with a left-click on the damage.")
                return
            self.prompts.append((x, y, int(not right)))
            self.request_mask()
        elif self.tool == "Brush":
            if right and self.mask is None:
                return
            before = None if self.mask is None else self.mask.copy()
            if self.mask is None:
                self.mask = np.zeros(self.raw.shape[:2], np.uint8)
            self.strokes.append(before)
            self.strokes = self.strokes[-64:]
            self.brush_from = (x, y)
            self.drawing = int(not right)
            self.drag(x, y)
        elif right:
            if self.vertices:
                self.undo_mark()
        elif self.tool == "Point":
            self.vertices = [[x, y]]
        elif self.tool == "Line" and len(self.vertices) >= 2:
            self.message.setText("Both endpoints set. Right-click to undo or Enter to save.")
        else:
            self.vertices.append([x, y])
        self.render()

    def drag(self, x, y):
        if self.brush_from is not None:
            brush_segment(self.mask, self.brush_from, (x, y), self.radius.value(), self.drawing)
            self.brush_from = (x, y)
            self.render()

    def release(self):
        self.brush_from = None

    def undo_mark(self):
        if self.strokes:
            self.mask = self.strokes.pop()
        elif self.vertices:
            self.vertices.pop()
        elif self.prompts:
            self.set_tool_for_prompts()
            self.prompts.pop()
            if self.prompts:
                self.request_mask()
            else:
                self.reset()
        else:
            self.reset()
        self.render()

    def set_tool_for_prompts(self):
        # After all manual strokes have been undone, prompt edits once again
        # require the SAM controls, including candidate cycling.
        self.tool = "SAM 2"
        self.set_tool(TOOLS.index(self.tool), remember=False)

    def request_mask(self):
        self.token += 1
        self.busy = True
        self.request_turns = self.turns
        self.mask = None
        self.logits = []
        self.candidates = {}
        self.alternate.hide()
        self.message.setText("SAM 2.1 Tiny   •   Preparing local CPU suggestion…")
        job = MaskRequest(self.token, cv2.cvtColor(self.raw, cv2.COLOR_BGR2RGB), self.prompts.copy())
        job.signals.ready.connect(self.receive_mask)
        QThreadPool.globalInstance().start(job)

    def receive_mask(self, token, masks, error):
        if token != self.token:
            return
        if self.busy and self.turns != self.request_turns:
            masks = [rotate_pixels(m, self.turns - self.request_turns) for m in masks]
        self.busy = False
        if error:
            self.message.setText(f"SAM 2 could not propose a mask. {error}  Esc to cancel.")
            return
        self.logits = masks
        self.rank = None
        self.rethreshold()

    def rethreshold(self):
        cutoff = self.threshold.value() / 4
        self.threshold_label.setText(f"Cutoff {cutoff:.2f}")
        if not self.logits or self.tool != "SAM 2":
            return
        self.candidates = ranked_masks(self.logits, self.prompts, cutoff)
        if not self.candidates:
            self.mask = None
            self.alternate.hide()
            self.message.setText("No mask matches all clicks. Adjust cutoff or refine the prompts.")
            self.render()
            return
        self.method = "sam2.1-hiera-tiny"
        self.sam_cutoff = cutoff
        if self.rank is not None and self.rank not in self.candidates:
            # Tightening a small region must not silently select a different object.
            self.mask = None
            self.index = -1
            self.alternate.setText("Try another SAM mask")
            self.alternate.show()
            self.message.setText("Selected mask no longer matches. Adjust cutoff or try another mask.")
            self.render()
            return
        self.index = list(self.candidates).index(self.rank)-1 if self.rank in self.candidates else -1
        self.next_mask()

    def next_mask(self):
        if self.candidates:
            self.index = (self.index + 1) % len(self.candidates)
            self.rank = list(self.candidates)[self.index]
            self.mask = self.candidates[self.rank].copy()
            self.message.setText(f"{int(self.mask.sum())} pixels. Refine with clicks or Brush, then rate and add.")
            self.alternate.setVisible(len(self.candidates) > 1)
            self.alternate.setText(f"Next SAM mask   •   {self.index+1} / {len(self.candidates)}")
            self.render()

    def edit(self, row):
        index = self.listing.row(row)
        if not 0 <= index < len(self.items):
            return
        if self.pending:
            self.listing.setCurrentRow(next(
                (i for i, f in enumerate(self.items) if f["id"] == self.edit_id), -1))
            self.message.setText("Finish or cancel your current edit first.")
            return
        item = self.items[index]
        self.reset()
        self.listing.setCurrentItem(row)
        if item["class"] == "pristine":
            self.edit_id = item["id"]
            self.remove.setText("Remove pristine review")
            self.remove.show()
            self.commit.hide()
            self.message.setText("Remove the pristine review before marking damage.")
            return
        shape = item["shape"]
        tool = {"mask": "Brush", "review": "Point"}.get(shape["kind"], shape["kind"].title())
        self.set_tool(TOOLS.index(tool), remember=False)
        if tool != "Contour":
            self.choose_damage(item["class"])
        if item["severity"]:
            self.set_score(item["severity"])
        if tool == "Brush":
            self.mask = decode_mask(shape["bits"], self.raw.shape[:2])
            self.message.setText("Editing saved pixels. Left-drag paints, right-drag erases. Ctrl+Z undoes a stroke.")
        elif shape["kind"] != "review":
            self.vertices = deepcopy(shape["vertices"])
        self.method = item["method"]
        self.sam_cutoff = item.get("sam_cutoff")
        self.edit_id = item["id"]
        self.remove.show()
        self.commit.setText("Update finding   ↵")
        if self.method == "corner_model" and item["severity"] is None:
            self.commit.setText("Accept suggestion   ↵")
            self.remove.setText("Reject suggestion")
            self.message.setText("Check the class and mark. Choose severity to accept or reject below.")
        self.render()

    def remove_item(self):
        if self.edit_id:
            self.plugin.document.update_finding(self.plugin.key, replace_id=self.edit_id)
            self.applied()

    def accept(self):
        if self.commit.isHidden():
            return
        if self.busy:
            self.message.setText("Wait for SAM 2 or press Esc to cancel.")
            return
        if self.tool == "Contour":
            category, severity = "physical_boundary", None
        else:
            category = self.category
            severity = self.severity
            if severity is None:
                self.message.setText("Choose the severity before adding this finding.")
                return
        if self.mask is not None:
            shape = {"kind": "mask", "bits": encode_mask(self.mask)}
        elif self.vertices:
            shape = {"kind": self.tool.lower(), "vertices": self.vertices}
        elif self.tool == "Point" and category in self.whole_ratings:
            shape = {"kind": "review"}
        else:
            self.message.setText("Mark the damage on the image first.")
            return
        try:
            if shape["kind"] != "review":
                validate_shape(shape, self.raw.shape[:2])
            item = dict(id=self.edit_id or uuid4().hex, method=self.method, severity=severity,
                        shape=transform_shape(shape, len(self.raw), -self.turns) if self.turns else deepcopy(shape))
            item["class"] = category
            if self.method == "sam2.1-hiera-tiny" and self.sam_cutoff is not None:
                item["sam_cutoff"] = self.sam_cutoff
            self.plugin.document.update_finding(self.plugin.key, item, self.edit_id)
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        self.applied()
        if category == "physical_boundary":
            self.message.setText(self.boundary_hint)

    def applied(self):
        self.default_tool = "SAM 2"
        self.plugin.changed()
        self.plugin.load_detail(fit=False)
        self.message.setText(f"Mark another finding or press Space to save this {self.noun}.")


class CornerDetail(FindingDetail):
    """Square crop with optional rotation and tip loss ratings."""

    def press(self, x, y, right):
        if self.plugin.set_tip.isChecked():
            if right:
                self.plugin.set_tip.setChecked(False)
                self.plugin.refresh()
            else:
                self.plugin.anchor_tip(self.plugin.key, x, y)
            return
        super().press(x, y, right)
