"""Optional blind comparisons of two verified, unmarked corner crops."""
from datetime import datetime, timezone
from functools import partial
from itertools import combinations
import json
import os
from pathlib import Path
from random import SystemRandom
from uuid import uuid4

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout,
)

from ..corner_document import CORNERS
from ..corner_geometry import normalized_sample
from .corner_detail import pixmap


def comparison_pairs(editor, paths):
    """Use only saved, confirmed images from the active collection."""
    folder = editor.document.store.image.parent.resolve()
    if len(paths) not in (1, 2):
        raise ValueError("Choose one confirmed image or two for a cross-card comparison.")
    samples = []
    cards = []
    for path in paths:
        path = Path(path).resolve()
        if path.parent != folder:
            raise ValueError("Select confirmed images in this export's images folder.")
        scan, doc = editor.studio_context.prepare_document(editor, path)
        if not doc.confirmed or doc.dirty:
            raise ValueError(f"Confirm all four corners on {path.name} before comparing.")
        header = json.loads(doc.store.paths["TL"].read_bytes())
        doc.store.verify_saved()
        if cards:
            first = cards[0]
            if first.store.sha == doc.store.sha:
                raise ValueError("Choose two different scans.")
            if doc.size != first.size or doc.metadata != first.metadata:
                raise ValueError("Choose matching crop sizes, stock, finish, factory shape and scan DPI.")
        cards.append(doc)
        samples.append({})
        for key in CORNERS:
            label = doc.labels[key]
            pixels, _, _ = normalized_sample(scan, label, key)
            reference = dict(image_file=path.name, image_sha256=doc.store.sha,
                             revision=header["revision"], physical_card_id=doc.physical_card_id,
                             corner=key, crop_xywh=label["crop_xywh"])
            samples[-1][key] = (reference, pixmap(pixels))
    pairs = (list(combinations(samples[0].values(), 2)) if len(samples) == 1 else
             [(samples[0][key], samples[1][key]) for key in CORNERS])
    rng = SystemRandom()
    rng.shuffle(pairs)
    return [rng.sample(pair, 2) for pair in pairs], cards


def record_choice(cards, pair, choice):
    if choice not in ("left", "right", "tie"):
        raise ValueError("Invalid comparison choice")
    for card in cards:
        card.store.verify_saved()
    record = dict(schema="corner_preference_v1", id=uuid4().hex,
                  saved_at=datetime.now(timezone.utc).isoformat(), capture=cards[0].metadata,
                  left=pair[0][0], right=pair[1][0], cleaner=choice)
    path = cards[0].store.image.parent.parent / "corner_preferences.jsonl"
    with path.open("ab") as stream:
        stream.write((json.dumps(record, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


class ComparisonDialog(QDialog):
    def __init__(self, editor, paths):
        super().__init__(editor.panel)
        self.pairs, self.cards = comparison_pairs(editor, paths)
        self.count = len(self.pairs)
        self.setWindowTitle("Which corner looks cleaner?")
        layout = QVBoxLayout(self)
        self.prompt = QLabel()
        layout.addWidget(self.prompt)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.images = [QLabel(), QLabel()]
        for view in self.images:
            view.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(view)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        for caption, shortcut, choice in (
                ("← Left", "Left", "left"), ("Equal  =", "=", "tie"),
                ("Right →", "Right", "right"), ("Skip  S", "S", None)):
            button = QPushButton(caption)
            button.setShortcut(shortcut)
            button.setAutoDefault(False)
            button.clicked.connect(partial(self.answer, choice))
            actions.addWidget(button)
        self.present()

    def present(self):
        self.prompt.setText(f"Which is cleaner?   {1+self.count-len(self.pairs)} / {self.count}"
                            "      •      Choices save immediately. Skip if uncertain.")
        area = self.screen().availableGeometry()
        side = min(self.cards[0].size, int(area.width()*.45), int(area.height()*.75))
        for view, (_, image) in zip(self.images, self.pairs[-1]):
            view.setPixmap(image.scaledToWidth(side, Qt.TransformationMode.SmoothTransformation))

    def answer(self, choice):
        if choice:
            try:
                record_choice(self.cards, self.pairs[-1], choice)
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Unable to record comparison", str(exc))
                return
        self.pairs.pop()
        if self.pairs:
            self.present()
        else:
            self.accept()


def compare(editor):
    paths, _ = QFileDialog.getOpenFileNames(
        editor.panel, "Choose one or two confirmed scans",
        str(editor.document.store.image.parent), "Scans (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp)")
    if paths:
        try:
            ComparisonDialog(editor, paths).exec()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            QMessageBox.warning(editor.panel, "Cannot compare these corners", str(exc))
