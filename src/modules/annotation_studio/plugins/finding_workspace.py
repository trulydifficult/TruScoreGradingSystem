"""Studio conventions shared by the corner and edge finding editors."""
from functools import partial

from PyQt6.QtCore import Qt, QRect, QRunnable, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QShortcut, QKeySequence
from PyQt6.QtWidgets import QInputDialog, QMessageBox, QPushButton, QWidget

from shared.essentials.truscore_theme import TruScoreTheme as Theme
from .base_plugin import DocumentPlugin
from .corner_detail import RequestSignals, paint_guides


class LocateRequest(QRunnable):
    """Propose physical tips without blocking either findings editor."""

    def __init__(self, token, image, cancelled, locate):
        super().__init__()
        self.signals = RequestSignals()
        self.token, self.image, self.cancelled = token, image, cancelled
        self.locate = locate

    def run(self):
        try:
            quad = self.locate(self.image, self.cancelled)
        except Exception as exc:
            self.signals.ready.emit(self.token, None, str(exc))
        else:
            self.signals.ready.emit(self.token, quad, "")


class ScanView(QWidget):
    """Letterbox the original pixels and invert the same viewport for pointer input."""
    clicked = pyqtSignal(int, int)
    hovered = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.pixmap = QPixmap()
        self.boxes = []
        self.markers = []
        self.guides = []

    def display(self, pixels, boxes=()):
        h, w = pixels.shape[:2]
        image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_BGR888)
        self.pixmap = QPixmap.fromImage(image.copy())
        self.boxes = boxes
        self.update()

    def viewport(self):
        size = self.pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        rect = QRect(0, 0, size.width(), size.height())
        rect.moveCenter(self.rect().center())
        return rect

    def paintEvent(self, event):
        if self.pixmap.isNull():
            return
        painter = QPainter(self)
        target = self.viewport()
        painter.drawPixmap(target, self.pixmap)
        painter.setPen(QPen(QColor(Theme.NEON_CYAN), 2))
        sx = target.width() / self.pixmap.width()
        sy = target.height() / self.pixmap.height()
        for x, y in self.markers:
            px, py = target.x() + round(x*sx), target.y() + round(y*sy)
            painter.drawEllipse(px - 7, py - 7, 14, 14)
        for x, y, w, h in self.boxes:
            painter.drawRect(target.x() + round(x*sx), target.y() + round(y*sy),
                             round(w*sx), round(h*sy))
        if self.guides:
            painter.setClipRect(target)
            painter.translate(target.x(), target.y())
            painter.scale(sx, sy)
            paint_guides(painter, self.guides)

    def report(self, event, signal):
        if self.pixmap.isNull():
            return
        rect, pt = self.viewport(), event.position().toPoint()
        if rect.contains(pt):
            signal.emit((pt.x() - rect.x()) * self.pixmap.width() // rect.width(),
                        (pt.y() - rect.y()) * self.pixmap.height() // rect.height())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.report(event, self.clicked)

    def mouseMoveEvent(self, event):
        self.report(event, self.hovered)


class FindingPlugin(DocumentPlugin):
    """Shared review, keyboard and visual conventions for localized findings."""

    def guide_button(self, title):
        self.guides = QPushButton(title)
        self.guides.setCheckable(True)
        self.guides.setChecked(True)
        self.guides.setToolTip("Show or hide the dashed grading boundary. G toggles guides.")
        self.guides.toggled.connect(self.refresh)
        return self.guides

    def display_guides(self, lines):
        enabled = self.guides.isChecked()
        for key, tile in self.tiles.items():
            tile.guides = lines[key] if enabled else []
            tile.update()
        view = self.detail.view
        view.guides = self.tiles[self.key].guides
        view.viewport().update()
        if hasattr(self.detail, "navigator"):
            self.detail.navigator.guides = view.guides
            self.detail.navigator.update()

    def style_workspace(self):
        stylesheet = f"""
            QWidget {{color: {Theme.GHOST_WHITE}; background: {Theme.QUANTUM_DARK};}}
            QCheckBox {{spacing: 7px;}}
            QCheckBox::indicator {{width: 18px; height: 18px; border-radius: 4px;
                                                   border: 1px solid #a9bacf; background: #10192a;}}
            QCheckBox::indicator:checked {{background: {Theme.NEON_CYAN};
                                                           border-color: {Theme.NEON_CYAN};}}
            QCheckBox:checked {{color: {Theme.NEON_CYAN};}}
            QLabel#instructions {{color: {Theme.NEON_CYAN}; font-size: 14px;}}
            QPushButton#commit {{background: #2056a4; color: white; font-weight: bold; padding: 9px;}}
            QPushButton#pristine {{background: #10554f; color: white; border-color: #37b69c; font-weight: bold; padding: 8px;}}
            QPushButton#pristine:hover {{background: #16736a;}}
            QPushButton#pristine:disabled {{background: #18343a; color: #9ccdc4;}}
            QLabel#section {{color: #90dfee; font-weight: bold; padding: 2px;}}
            QListWidget {{border: 1px solid {Theme.NEURAL_GRAY}; border-radius: 6px;}}
            QListWidget::item {{padding: 5px;}}
            QListWidget::item:selected {{background: #2056a4;}}
            QPushButton, QComboBox {{padding: 6px; border: 1px solid {Theme.NEURAL_GRAY};
                                    border-radius: 6px;}}
            QPushButton:hover, QPushButton:focus, QComboBox:focus {{border-color: {Theme.NEON_CYAN};}}
            QPushButton:disabled {{color: #8794a9;}}
            QPushButton:checked {{color: {Theme.NEON_CYAN}; border: 2px solid {Theme.NEON_CYAN};}}
            QLabel {{padding: 4px;}}
        """
        stylesheet += f"""
            QScrollBar:vertical {{width: 9px; background: {Theme.QUANTUM_DARK};}}
            QScrollBar::handle:vertical {{background: {Theme.NEURAL_GRAY}; min-height: 20px;}}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{height: 0;}}
        """
        self.canvas.setStyleSheet(stylesheet)
        self.panel.setStyleSheet(stylesheet)

    def bind_shortcuts(self, keys):
        self.shortcuts = []
        for key, slot in [
            *((digit, partial(self.select, name)) for digit, name in keys.items()),
            ("Ctrl+Y", partial(self.undo, True)), ("Ctrl+Z", self.undo), ("P", self.pristine),
            ("G", self.guides.toggle),
        ]:
            shortcut = QShortcut(QKeySequence(key), self.canvas, activated=slot)
            shortcut.setAutoRepeat(False)
            shortcut.setEnabled(False)
            self.shortcuts.append(shortcut)

    def editing(self):
        return self.canvas.currentWidget() is self.detail

    def can_leave(self):
        if self.editing() and self.detail.pending:
            self.detail.message.setText("Add or update the finding first, or press Esc to discard it.")
            return False
        return True

    def can_close(self):
        if self.can_leave():
            return True
        choice = QMessageBox.question(
            self.panel, "Unfinished finding",
            "Discard only the unfinished edit and close? Accepted findings and ratings are saved. "
            "Choose Cancel to keep editing.",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if choice != QMessageBox.StandardButton.Discard:
            return False
        self.detail.cancel()
        return True

    def review_hint(self, text):
        self.studio_context.update_status(text)
        if self.editing():
            self.detail.message.setText(text)

    def is_pristine(self):
        return any(f["class"] == "pristine" for f in self.document.labels[self.key]["findings"])

    def edit_id(self):
        identity, ok = QInputDialog.getText(self.panel, "Physical card", "Shared ID for all scans of this card",
                                             text=self.document.physical_card_id or "")
        if ok and identity.strip():
            expected = getattr(self.document, "expected_id", None)
            if expected and identity.strip() != expected:
                self.review_hint(f"Keep the physical ID {expected} from this paired filename.")
                return
            self.document.remember()
            self.document.physical_card_id = identity.strip()
            self.changed()

    def changed(self):
        self.studio_context.document_changed()
        self.refresh()
