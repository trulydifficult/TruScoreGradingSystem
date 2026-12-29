"""Rapid, human-entered corner observations on an upright native RGB scan."""
from functools import partial
import json
from threading import Event

from PyQt6.QtCore import Qt, QSignalBlocker, QThreadPool
from PyQt6.QtGui import QPainter, QColor, QPen
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QSpinBox, QComboBox, QFormLayout,
    QGridLayout, QHBoxLayout, QStyle, QStyleOptionButton,
    QLabel, QMessageBox, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from shared.essentials.truscore_theme import TruScoreTheme as Theme
from ..corner_document import (
    CORNERS, FIELDS, SCALES, SEVERITY, SIZE, UNKNOWN, CornerDocument, crop_at,
    DEFECTS, CornerReviewRequired, area_classes, rating_name, state_folder, validate_capture,
)
from ..existing_label_sessions import save_session
from .finding_workspace import FindingPlugin, LocateRequest, ScanView
from ..edge_locator import CHECKPOINT, locate
from ..edge_document import geometry
from ..grading_zone import CLOCKWISE, ZONE, corner_guides, physical_tips
from ..corner_geometry import FINISH, SHAPE, STOCK, TURNS, normalized_sample, rotate_point
from .corner_detail import CornerDetail, overlay
from .corner_comparison import compare

KEYS = dict(zip("7913", CORNERS))


class OrientationCheck(QCheckBox):
    """Keep the tick readable even under a dark application-wide Qt stylesheet."""

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.isChecked():
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        box = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(box.topLeft())
        painter.scale(box.width()/20, box.height()/20)
        painter.setPen(QPen(QColor(Theme.QUANTUM_DARK), 2.5))
        painter.drawLine(4, 10, 8, 14)
        painter.drawLine(8, 14, 16, 5)


class CornerConditionPlugin(FindingPlugin):
    record_keys = CORNERS
    advance_caption = "Save corner and continue   Space"

    def get_metadata(self):
        return {"name": "Corner Condition", "version": "2", "supported_formats": ["corner_rgb_v2"]}

    @staticmethod
    def capture_defaults(root):
        path = state_folder(root) / "settings" / "capture.json"
        try:
            metadata = json.loads(path.read_bytes())
            validate_capture(metadata)
        except FileNotFoundError:
            return None
        except (ValueError, OSError) as exc:
            raise ValueError(f"Cannot read remembered card settings at {path}. {exc}") from exc
        return metadata

    def open_document(self, root, source, digest, width, height):
        doc = CornerDocument(root, source, digest, width, height)
        if doc.revision is None:
            doc.metadata.update(self.capture_defaults(root) or {})
        doc.prepare_standard_crop()
        return doc

    def create_settings_panel(self, parent):
        self.key = "TL"
        self.tip_token = 0
        self.tip_cancelled = Event()
        self.proposed_tips = {}
        self.locating = False
        self.canvas = QStackedWidget()
        self.grid = QWidget()
        self.tiles, self.titles = {}, {}
        grid = QGridLayout(self.grid)
        for i, key in enumerate(CORNERS):
            tile, title = ScanView(), QPushButton(key)
            tile.setAccessibleName(key + " corner")
            title.setCheckable(True)
            tile.clicked.connect(partial(self.place_point, key))
            tile.hovered.connect(partial(self.inspect, key))
            title.clicked.connect(partial(self.select, key))
            grid.addWidget(title, 2*(i//2), i%2)
            grid.addWidget(tile, 2*(i//2)+1, i%2)
            grid.setRowStretch(2*(i//2)+1, 1)
            self.tiles[key], self.titles[key] = tile, title
        self.overview = ScanView()
        self.overview.clicked.connect(self.position_crop)
        self.overview.hovered.connect(self.studio_context.inspect_pixel)
        self.empty = QLabel("Load upright card scans to begin")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.addWidget(self.empty)
        self.canvas.addWidget(self.grid)
        self.canvas.addWidget(self.overview)
        self.detail = CornerDetail(self)
        self.canvas.addWidget(self.detail)
        self.panel = QScrollArea(parent)
        self.panel.setWidgetResizable(True)
        self.panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.panel.setWidget(body)
        outer = QVBoxLayout(body)
        self.ready = QLabel("Corner Condition loaded successfully")
        self.ready.setObjectName("instructions")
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
        options = QHBoxLayout()
        self.normalized = OrientationCheck("Tips normalized to TL")
        self.normalized.setChecked(True)
        self.normalized.setObjectName("tipOrientation")
        self.normalized.setToolTip("Rotate each view to put its tip at top left. Saved scan coordinates stay unchanged.")
        self.normalized.toggled.connect(self.change_orientation)
        options.addWidget(self.normalized)
        settings = QPushButton("Card settings")
        settings.clicked.connect(self.card_settings)
        options.addWidget(settings)
        layout.addLayout(options)
        zone = QHBoxLayout()
        zone.addWidget(self.guide_button(f"Grading zone   ·   {ZONE} × {ZONE} px"), 2)
        self.set_tip = QPushButton("Set tip")
        self.set_tip.setCheckable(True)
        self.set_tip.setToolTip("Click the physical tip in this crop to anchor its guide without moving any marks.")
        self.set_tip.clicked.connect(self.arm_tip)
        zone.addWidget(self.set_tip, 1)
        layout.addLayout(zone)
        self.pristine_button = QPushButton("Pristine corner   ·   P")
        self.pristine_button.setObjectName("pristine")
        self.pristine_button.clicked.connect(self.pristine)
        self.pristine_button.setToolTip("Record No Damage on this corner and move on.")
        navigation = QHBoxLayout()
        navigation.addWidget(self.pristine_button, 1)
        self.detail_button = QPushButton()
        self.detail_button.setObjectName("commit")
        self.detail_button.clicked.connect(self.toggle_detail)
        navigation.addWidget(self.detail_button, 1)
        layout.addLayout(navigation)
        layout.addWidget(self.detail.controls)
        self.detail.controls.hide()
        self.crop_button = QPushButton()
        self.crop_button.clicked.connect(self.toggle_overview)
        layout.addWidget(self.crop_button)
        self.review_actions = QWidget()
        layout.addWidget(self.review_actions)
        review = QVBoxLayout(self.review_actions)
        review.setContentsMargins(0, 0, 0, 0)
        self.region_checks = {}
        for field in DEFECTS:
            check = OrientationCheck()
            check.setToolTip("Optional. Check only if every visible area of this defect is fully outlined "
                             "on this corner. Leave partial masks unchecked.")
            check.clicked.connect(partial(self.review_regions, field))
            review.addWidget(check)
            self.region_checks[field] = check
        self.ratings_button = QPushButton()
        self.ratings_button.setToolTip(
            "Edit existing ratings or mark unknowns. Use the enlarged corner to add a finding.")
        self.ratings_button.setCheckable(True)
        self.ratings_button.toggled.connect(self.toggle_ratings)
        review.addWidget(self.ratings_button)
        review.addWidget(self.create_ratings())
        self.unknown = QPushButton()
        self.unknown.clicked.connect(self.skip_selected)
        review.addWidget(self.unknown)
        row = QHBoxLayout()
        for caption, slot in (("Undo   Ctrl+Z", self.undo), ("Redo   Ctrl+Y", partial(self.undo, True)),
                              ("Physical ID", self.edit_id)):
            button = QPushButton(caption)
            button.clicked.connect(slot)
            row.addWidget(button)
        review.addLayout(row)
        self.review_summary = QWidget()
        summary_layout = QVBoxLayout(self.review_summary)
        summary_layout.setContentsMargins(0, 10, 0, 0)
        self.progress = QLabel()
        self.progress.setObjectName("instructions")
        summary_layout.addWidget(self.progress)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        summary_layout.addWidget(self.summary)
        hint = QLabel("Add a finding or choose Pristine corner. Space saves this corner. Tab only moves.")
        hint.setWordWrap(True)
        summary_layout.addWidget(hint)
        comparison = QPushButton("Compare confirmed corners")
        comparison.clicked.connect(partial(compare, self))
        summary_layout.addWidget(comparison)
        review.addWidget(self.review_summary)
        layout.addStretch(1)
        self.style_workspace()
        self.bind_shortcuts(KEYS)
        return self.panel

    def create_ratings(self):
        """Separate whole-corner condition from individual marked defects."""
        self.ratings = QWidget()
        self.ratings.hide()
        row = QHBoxLayout(self.ratings)
        row.setContentsMargins(0, 0, 0, 0)
        self.field_picker = QComboBox()
        self.values = QStackedWidget()
        row.addWidget(self.field_picker, 1)
        row.addWidget(self.values, 2)
        self.inputs, self.point_buttons = {}, {}
        self.point_field = None
        for field in FIELDS:
            page = QWidget()
            controls = QHBoxLayout(page)
            controls.setContentsMargins(0, 0, 0, 0)
            combo = QComboBox()
            combo.setAccessibleName(rating_name(field))
            default = {"tip_loss": "Default · intact", "wear": "Default · none"}.get(field, "Unreviewed")
            combo.addItem(default, None)
            for value, caption in enumerate(SCALES.get(field, SEVERITY)):
                combo.addItem(caption, value)
            combo.addItem("Cannot assess", UNKNOWN)
            combo.currentIndexChanged.connect(partial(self.rate, field))
            controls.addWidget(combo, 1)
            point = QPushButton("Locate")
            point.setCheckable(True)
            point.setToolTip("Click a location on the selected crop. Right-click this button to remove it.")
            point.clicked.connect(partial(self.arm_point, field))
            point.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            point.customContextMenuRequested.connect(partial(self.remove_point, field))
            controls.addWidget(point)
            self.inputs[field], self.point_buttons[field] = combo, point
            self.field_picker.addItem(rating_name(field), field)
            self.values.addWidget(page)
        self.field_picker.currentIndexChanged.connect(self.choose_rating)
        return self.ratings

    def choose_rating(self, index):
        self.point_field = None
        self.values.setCurrentIndex(index)
        self.refresh()

    def toggle_ratings(self, visible):
        if visible and not self.can_leave():
            with QSignalBlocker(self.ratings_button):
                self.ratings_button.setChecked(False)
            return
        self.point_field = None
        self.ratings.setVisible(visible)
        self.refresh()

    def on_image_changed(self, image_path, image_data):
        self.cancel_tips()
        self.proposed_tips = {}
        self.set_tip.setChecked(False)
        self.point_field = None
        self.inspected = None
        self.image = image_data
        if len(physical_tips(self.document.labels)) < 4 and CHECKPOINT.is_file():
            self.locating = True
            self.tip_cancelled = Event()
            job = LocateRequest(self.tip_token, image_data, self.tip_cancelled, locate)
            job.signals.ready.connect(self.tips_ready)
            QThreadPool.globalInstance().start(job)
        self.key = self.document.next_unreviewed() or "TL"
        self.reset_corner_controls()
        self.ready.hide()
        self.controls.show()
        for shortcut in self.shortcuts:
            shortcut.setEnabled(True)
        self.panel.verticalScrollBar().setValue(0)
        self.ratings_button.setChecked(False)
        if self.editing():
            self.load_detail()
        else:
            self.detail.reset()
            self.show_grid()
        self.refresh()

    def cancel_tips(self):
        self.tip_cancelled.set()
        self.tip_token += 1
        self.locating = False

    def on_deactivate(self):
        if hasattr(self, "tip_cancelled"):
            self.cancel_tips()
        super().on_deactivate()

    def tips_ready(self, token, quad, error):
        if token != self.tip_token or self.document is None:
            return
        self.locating = False
        doc = self.document
        if not error and quad:
            try:
                geometry(quad, doc.width, doc.height)
            except ValueError as exc:
                error = str(exc)
        if error or not quad:
            self.refresh()
            self.review_hint("No reliable card tips. Use Set tip in each crop.")
            return
        self.proposed_tips = dict(zip(CLOCKWISE, quad))
        # Center only a pristine, untouched batch preview. Never move a saved
        # crop, a manual selection, a pending mark or a zoomed inspection.
        fresh_detail = (self.editing() and self.detail.view.fit and not self.inspected
                        and self.detail.tool == "SAM 2" and self.detail.category == "whitening"
                        and self.detail.severity is None)
        if (doc.revision is None and not doc.dirty and not self.detail.pending
                and not self.set_tip.isChecked() and (self.canvas.currentWidget() is self.grid or fresh_detail)
                and all(v["crop_origin"] == "image_bounds" for v in doc.labels.values())):
            for key, tip in self.proposed_tips.items():
                doc.labels[key].update(tip_xy=tip, crop_origin="dual_contour",
                                       crop_xywh=crop_at(key, *tip, doc.width, doc.height, doc.size))
            self.clear_inspection()
            if fresh_detail:
                self.load_detail()
            else:
                self.show_grid()
        else:
            self.refresh()

    def arm_tip(self, checked):
        if checked and not self.can_leave():
            self.set_tip.setChecked(False)
            return
        self.point_field = None
        if checked:
            self.guides.setChecked(True)
            self.review_hint("Click the card tip to anchor the guide. Existing marks stay in place.")
        self.refresh()

    def anchor_tip(self, key, u, v):
        self.set_tip.setChecked(False)
        self.key = key
        doc = self.document
        label = doc.labels[key]
        x, y, _, _ = label["crop_xywh"]
        u, v = rotate_point((u, v), doc.size, -self.current_turns(key))
        doc.remember()
        label.update(crop_origin="manual", tip_xy=[x+u, y+v])
        self.changed()
        self.review_hint(f"{key} guide anchored. Existing marks are unchanged.")

    def update_zones(self):
        tips = physical_tips(self.document.labels, self.proposed_tips)
        lines = {key: corner_guides(key, tips, label["crop_xywh"], self.current_turns(key))
                 for key, label in self.document.labels.items()}
        self.display_guides(lines)
        if self.set_tip.isChecked():
            text = "Click the physical tip"
        elif not self.guides.isChecked():
            text = "Show grading zone   ·   G"
        elif self.key not in tips:
            text = "Locating tips…" if self.locating else "Set tip for grading zone →"
        elif any(value < 0 or value > self.document.size
                 for line in lines[self.key] for pt in line for value in pt):
            text = "Zone clipped   ·   Adjust crop"
        else:
            text = f"Grading zone   ·   {ZONE} × {ZONE} px"
        self.guides.setText(text)

    def focus_review(self, error):
        if not isinstance(error, CornerReviewRequired):
            return None
        if self.key != error.key or self.canvas.currentWidget() is self.overview:
            self.select(error.key)
        hint = f"Review {self.key} and press Space when all findings are added."
        if self.editing():
            self.detail.message.setText(hint)
        return hint

    def current_turns(self, key):
        return TURNS[key] if self.normalized.isChecked() else 0

    def sample(self, key):
        label = self.document.labels[key]
        if label.get("suggestions"):
            label = dict(label, findings=label["suggestions"] + label["findings"])
        if self.normalized.isChecked():
            image, items, _ = normalized_sample(self.image, label, key)
            return image, items, TURNS[key]
        x, y, w, h = label["crop_xywh"]
        return self.image[y:y+h, x:x+w], label["findings"], 0

    def change_orientation(self):
        self.normalized.setText("Tips normalized to TL" if self.normalized.isChecked()
                                else "Normalize tips to TL")
        if not self.document:
            return
        if self.editing():
            self.detail.reorient(*self.sample(self.key))
        elif self.canvas.currentWidget() is self.grid:
            self.show_grid()
        if self.inspected is not None:
            key, x, y = self.inspected
            self.studio_context.inspect_pixel(x, y, turns=self.current_turns(key))
        self.refresh()

    def load_detail(self, fit=True):
        if self.inspected and self.inspected[0] != self.key:
            self.clear_inspection()
        self.canvas.setCurrentWidget(self.detail)
        self.detail.load(*self.sample(self.key), fit=fit)
        self.detail.controls.show()
        self.ratings_button.setChecked(False)
        self.refresh()
        self.panel.verticalScrollBar().setValue(0)

    def toggle_detail(self):
        if self.document and self.can_leave() and self.studio_context.save_draft():
            self.point_field = None
            if self.editing():
                self.show_grid()
            else:
                self.load_detail()
            self.refresh()

    def show_grid(self):
        if self.canvas.currentWidget() is self.overview:
            self.clear_inspection()
        self.detail.controls.hide()
        self.canvas.setCurrentWidget(self.grid)
        for key in CORNERS:
            image, items, _ = self.sample(key)
            display = image.copy()
            for i, item in enumerate(items, 1):
                overlay(display, item["shape"], (30,190,255), number=i)
            self.tiles[key].display(display)
        self.refresh()

    def card_settings(self):
        if not self.can_leave():
            return
        doc = self.document
        root = doc.store.image.parent.parent
        try:
            defaults = self.capture_defaults(root)
        except ValueError as exc:
            QMessageBox.warning(self.panel, "Card settings", str(exc))
            return
        dlg = QDialog(self.panel)
        dlg.setWindowTitle("Card settings")
        form = QFormLayout(dlg)
        fields = {}
        for field, choices in (("stock", STOCK), ("finish", FINISH), ("factory_shape", SHAPE)):
            combo = QComboBox()
            combo.addItems(choices)
            combo.setCurrentText(doc.metadata[field])
            form.addRow(field.replace("_", " ").capitalize(), combo)
            fields[field] = combo
        dpi = QSpinBox()
        dpi.setRange(0, 20000)
        dpi.setSpecialValueText("Unknown")
        dpi.setValue(doc.metadata["dpi"] or 0)
        form.addRow("Scan DPI", dpi)
        if not doc.metadata["dpi"] and doc.estimated_dpi():
            dpi.setSpecialValueText(doc.scale_hint())
        form.addRow("Fixed crop", QLabel(f"{SIZE} × {SIZE} native pixels"))
        if defaults and defaults != doc.metadata:
            restore = QPushButton("Use remembered settings")
            def apply_defaults():
                for field, combo in fields.items():
                    combo.setCurrentText(defaults[field])
                dpi.setValue(defaults["dpi"] or 0)
            restore.clicked.connect(apply_defaults)
            form.addRow(restore)
        use_defaults = OrientationCheck("Remember for new cards in this export")
        use_defaults.setChecked(defaults is None or defaults == doc.metadata)
        use_defaults.setToolTip("Keeps these settings after restart. Uncheck for a one-card exception.")
        form.addRow(use_defaults)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(dlg.accept)
        actions.rejected.connect(dlg.reject)
        form.addRow(actions)
        if not dlg.exec():
            return
        metadata = {field: item.currentText() for field, item in fields.items()}
        metadata["dpi"] = dpi.value() or None
        if doc.metadata != metadata or doc.previous_size or doc.revision is None:
            doc.remember()
            doc.metadata = metadata
            self.changed()
        if not self.studio_context.save_draft():
            return
        if use_defaults.isChecked() and defaults != metadata:
            try:
                save_session(metadata, state_folder(root) / "settings" / "capture.json")
            except OSError as exc:
                QMessageBox.warning(self.panel, "Card saved", f"Could not remember settings. {exc}")

    def toggle_overview(self):
        self.set_tip.setChecked(False)
        self.point_field = None
        self.refresh()
        if self.canvas.currentWidget() is self.overview:
            self.show_grid()
        else:
            self.clear_inspection()
            self.overview.display(self.image, [item["crop_xywh"] for item in self.document.labels.values()])
            self.canvas.setCurrentWidget(self.overview)
            self.refresh()

    def position_crop(self, x, y):
        doc = self.document
        if (x < doc.width/2) != (self.key[1] == "L") or (y < doc.height/2) != (self.key[0] == "T"):
            self.studio_context.update_status(f"Click the {self.key} quadrant of the card")
            return
        label = doc.labels[self.key]
        crop = crop_at(self.key, x, y, doc.width, doc.height, doc.size)
        if crop == label["crop_xywh"]:
            if label["tip_xy"] != [x, y] or label["crop_origin"] != "manual":
                doc.remember()
                label.update(crop_origin="manual", tip_xy=[x, y])
                self.changed()
        else:
            if label.get("suggestions") or label["findings"] or any(v is not None for v in label["observations"].values()):
                if QMessageBox.question(self.panel, "Change crop",
                        f"Clear all marks, proposals and ratings for {self.key} and inspect the new crop?",
                        defaultButton=QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                    return
            doc.remember()
            label.pop("complete_regions", None)
            label.update(crop_xywh=crop, crop_origin="manual", tip_xy=[x, y], findings=[], suggestions=[], observations=dict.fromkeys(FIELDS), points={})
            self.changed()
        self.show_grid()

    def arm_point(self, field, checked):
        self.point_field = field if checked else None
        self.refresh()

    def remove_point(self, field, pos):
        points = self.document.labels[self.key]["points"]
        if field in points:
            self.document.remember()
            del points[field]
            self.point_field = None
            self.changed()

    def place_point(self, key, u, v):
        if self.set_tip.isChecked():
            self.anchor_tip(key, u, v)
            return
        if not self.point_field:
            self.select(key)
            self.toggle_detail()
            return
        if key != self.key:
            self.select(key)
            return
        u, v = rotate_point((u, v), self.document.size, -self.current_turns(key))
        self.document.remember()
        label = self.document.labels[key]
        x, y, _, _ = label["crop_xywh"]
        label["points"][self.point_field] = [x + u, y + v]
        self.point_field = None
        self.changed()

    def clear_inspection(self):
        self.inspected = None
        self.studio_context.clear_inspection()

    def inspect(self, key, u, v):
        if self.document:
            x, y, _, _ = self.document.labels[key]["crop_xywh"]
            turns = self.current_turns(key)
            u, v = rotate_point((u, v), self.document.size, -turns)
            self.inspected = key, x + u, y + v
            self.studio_context.inspect_pixel(x + u, y + v, turns=turns)

    def select(self, key):
        if self.document and self.can_leave():
            self.set_tip.setChecked(False)
            self.point_field = None
            self.key = key
            if self.inspected and self.inspected[0] != key:
                self.clear_inspection()
            if self.editing():
                self.load_detail()
            if self.canvas.currentWidget() is self.overview:
                self.show_grid()
            self.refresh()

    def cycle_selection(self):
        self.select(CORNERS[(CORNERS.index(self.key) + 1) % 4])

    def reset_corner_controls(self):
        self.set_tip.setChecked(False)
        self.point_field = None
        self.field_picker.setCurrentIndex(0)
        with QSignalBlocker(self.normalized):
            self.normalized.setChecked(True)
            self.normalized.setText("Tips normalized to TL")
        self.detail.reset_defaults()

    def pristine(self):
        if not self.document or not self.can_leave() or self.canvas.currentWidget() is self.overview:
            return
        try:
            self.document.mark_pristine(self.key)
        except ValueError as exc:
            self.review_hint(str(exc))
            return
        if self.editing():
            self.load_detail()
        self.changed()
        self.studio_context.advance_review()

    def validate_confirmation(self):
        for key, label in self.document.labels.items():
            if not label["findings"]:
                raise ValueError(f"{key} needs a finding or a pristine review.")

    def advance_within_document(self):
        """Save reviewed corners, returning to skipped ones before final confirmation."""
        if not self.can_leave():
            self.studio_context.update_status("Add the finding or cancel it before saving this corner.")
            return False
        if self.canvas.currentWidget() is self.overview:
            self.show_grid()
            self.studio_context.update_status("Check the crop before saving this corner.")
            return False
        doc = self.document
        if doc.labels[self.key].get("suggestions"):
            if not self.editing():
                self.load_detail()
            self.review_hint(f"Accept or reject the {self.key} suggestions first.")
            return False
        if not doc.labels[self.key]["findings"]:
            if not self.editing():
                self.load_detail()
            self.review_hint(f"Add a finding for {self.key} or choose Pristine corner.")
            return False
        next_key = doc.next_unreviewed(after=self.key)
        # Tab may have left accepted findings on earlier corners. Once every
        # corner has evidence, Space accepts omitted ratings across the card.
        doc.fill_unreviewed([self.key] if next_key else CORNERS, FIELDS)
        if doc.dirty:
            self.changed()
        if next_key is None:
            return None  # Studio validates, saves and advances the whole card.
        if not self.studio_context.save_draft():
            return False
        previous = self.key
        self.key = next_key
        self.reset_corner_controls()
        self.clear_inspection()
        self.load_detail()
        self.detail.view.setFocus()
        self.studio_context.update_status(f"{previous} saved   •   Reviewing {next_key}")
        return True

    def review_regions(self, field, checked):
        if not self.can_leave():
            self.refresh()
            return
        self.document.review_regions(self.key, field, checked)
        self.changed()

    def rate(self, field, index):
        if not self.can_leave() or self.is_pristine():
            self.refresh()
            return
        self.document.remember()
        label = self.document.labels[self.key]
        value = self.inputs[field].itemData(index)
        label["observations"][field] = value
        if value is not None and self.editing() and not self.detail.pending:
            self.detail.message.setText(f"{self.key} {rating_name(field)} recorded. Review remaining issues.")
        if value is None or value <= 0:
            label["points"].pop(field, None)
        self.point_field = None
        self.changed()

    def skip_selected(self):
        self.fill([self.key], FIELDS, UNKNOWN)

    def fill(self, keys, fields, value=0):
        if self.document and self.can_leave() and self.canvas.currentWidget() is not self.overview:
            if any(self.document.labels[key].get("suggestions") for key in keys):
                self.studio_context.update_status("Open the suggested marks and accept or reject each first.")
                return
            self.document.fill_unreviewed(keys, fields, value)
            self.changed()

    def undo(self, redo=False):
        if self.editing() and self.detail.pending:
            if not redo:
                self.detail.undo_mark()
            return
        if self.document and (self.document.redo_history if redo else self.document.history):
            self.point_field = None
            self.document.undo(redo)
            if self.editing():
                self.load_detail(fit=False)
            else:
                self.show_grid()
            self.changed()

    def refresh(self):
        doc = self.document
        if doc is None:
            return
        overview = self.canvas.currentWidget() is self.overview
        self.set_tip.setVisible(not overview)
        self.guides.setVisible(not overview)
        self.update_zones()
        current = doc.labels[self.key]
        pristine = self.is_pristine()
        self.pristine_button.setVisible(not overview)
        self.pristine_button.setEnabled(not pristine)
        self.pristine_button.setText("Pristine recorded" if pristine else "Pristine corner   ·   P")
        self.ratings_button.setVisible(not self.editing() and not pristine)
        self.ratings.setVisible(not self.editing() and not pristine and self.ratings_button.isChecked())
        self.review_actions.setVisible(not overview)
        self.review_summary.setVisible(not self.editing())
        self.detail_button.setVisible(not overview)
        self.detail_button.setText("←   All corners   •   Esc" if self.editing() else f"Inspect {self.key}")
        self.crop_button.setVisible(not self.editing())
        self.crop_button.setText(f"Click the {self.key} tip on the scan   •   Cancel" if overview
                                 else f"Adjust {self.key} crop on full card")
        self.ratings_button.setText(("Hide ratings" if self.ratings_button.isChecked()
                                     else "Edit ratings or mark unknowns") + f"   •   {self.key}")
        self.unknown.setText(f"Cannot assess the rest of {self.key}")
        self.unknown.setVisible(not pristine and None in current["observations"].values())
        summary = []
        reviewed = 0
        for key, label in doc.labels.items():
            obs = label["observations"]
            remaining = sum(v is None for v in obs.values())
            tile = self.tiles[key]
            x, y, _, _ = label["crop_xywh"]
            tile.markers = [rotate_point((u-x, v-y), doc.size, self.current_turns(key))
                            for u, v in label["points"].values()]
            tile.update()
            title = self.titles[key]
            count = len(label["findings"])
            proposals = len(label.get("suggestions", []))
            if proposals:
                progress = f"{proposals} to check"
            elif not remaining and count:
                reviewed += 1
                progress = "Cannot assess" if all(v == UNKNOWN for v in obs.values()) else "Reviewed"
            elif remaining == len(FIELDS) and not count:
                progress = "Unreviewed"
            else:
                progress = "In progress"
            marks = f"   •   {count} {'finding' if count == 1 else 'findings'}" if count else ""
            if any(f["class"] == "pristine" for f in label["findings"]):
                marks = "   •   Pristine"
            title.setText(f"{key}{marks}   •   {progress}")
            title.setChecked(key == self.key)
            findings = [f"{f.replace('_', ' ')} · " +
                        SCALES.get(f, SEVERITY)[v]
                        for f, v in obs.items() if v and v > 0]
            unknown = sum(v == UNKNOWN for v in obs.values())
            if unknown:
                findings.append("Corner unassessable" if unknown == len(FIELDS)
                                else f"{unknown} unassessable")
            if findings:
                summary.append(f"{key}    " + ", ".join(findings))
        self.progress.setText(f"{reviewed} of 4 corners reviewed")
        self.summary.setText("\n".join(summary))
        self.summary.setVisible(bool(summary))
        label = doc.labels[self.key]
        eligible = area_classes(label)
        for field, check in self.region_checks.items():
            check.setVisible(field in eligible)
            check.setText(f"All {self.key} {field} areas fully traced")
            check.setChecked(field in label.get("complete_regions", []))
        for field, combo in self.inputs.items():
            with QSignalBlocker(combo):
                value = label["observations"][field]
                combo.setCurrentIndex(0 if value is None else combo.findData(value))
            button = self.point_buttons[field]
            detailed = any(f["class"] == field for f in label["findings"])
            combo.setEnabled(not detailed and not pristine)
            combo.setToolTip("Edit individual findings in the enlarged corner." if detailed else "")
            button.setVisible(not self.editing() and not detailed and value is not None and value > 0)
            button.setChecked(field == self.point_field)
            button.setText("Move" if field in label["points"] else "Locate")
        state = "Unsaved" if doc.dirty else ("Confirmed" if doc.confirmed else "Draft")
        if doc.previous_size:
            state = f"Review {doc.previous_size} → {SIZE} px"
        if self.point_field:
            self.status.setText(f"Click on {self.key} to locate {self.point_field.replace('_', ' ')}")
            return
        self.status.setText(f"{doc.identity['image_file']}   •   {self.key}   •   {state}\n"
                            f"{doc.size} × {doc.size}   •   {doc.scale_hint()}   •   {doc.metadata['stock']}\n"
                            f"{label['crop_origin'].replace('_', ' ')}   •   "
                            f"Physical ID   {doc.physical_card_id or 'unassigned'}")
