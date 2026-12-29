"""Studio-owned storage for editable, source-bound, per-card annotation sets."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _read(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _publish(path, data, *, replace=False):
    """Only replace known label files. Images and pending transactions are exclusive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if replace:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class AnnotationStore:
    """One image plus named JSON records. A pending write survives interruption.

    Readers must reject a pending transaction or mixed revisions. Reopening in
    Studio restores the pending edit and retries only its missing writes.
    """

    def __init__(self, root, source, image_sha256, keys):
        root, self.source = Path(root), Path(source)
        self.sha = image_sha256
        self.image = root / "images" / self.source.name
        self.paths = {key: root / key / (self.source.stem + ".json") for key in keys}
        self.pending = root / f".{self.source.stem}.pending"
        self.previous = self._fingerprints()
        self.transaction = _read(self.pending)

    def _fingerprints(self):
        return {key: digest(data) if (data := _read(path)) is not None else None
                for key, path in self.paths.items()}

    def load(self):
        if self.image.exists() and digest(self.image.read_bytes()) != self.sha:
            raise ValueError(f"Different image already stored as {self.image.name}")
        if self.transaction is not None:
            pending = json.loads(self.transaction)
            records = pending["records"]
            if set(records) != set(self.paths) or pending["source"] != self.sha:
                raise ValueError("Pending save belongs to another image or annotation type")
            for key, current in self.previous.items():
                if current not in (pending["previous"][key], digest(_encode(records[key]))):
                    raise ValueError("Label changed outside Studio during an interrupted save")
            return records
        if not any(self.previous.values()):
            return None
        if not all(self.previous.values()) or not self.image.is_file():
            raise ValueError("Incomplete annotation set. Restore the missing image or labels.")
        return {key: json.loads(path.read_bytes()) for key, path in self.paths.items()}

    def verify_saved(self):
        if (self.pending.exists() or self._fingerprints() != self.previous
                or digest(self.source.read_bytes()) != self.sha
                or digest(self.image.read_bytes()) != self.sha):
            raise ValueError("Image or saved labels changed. Reopen before confirming.")

    def archive_labels(self, directory):
        """Keep exact originals outside the export before changing crop geometry."""
        if self.transaction is not None:
            # The journal contains all four records. Disk labels may be mixed or missing.
            if _read(self.pending) != self.transaction:
                raise ValueError("Interrupted save changed. Reopen this card.")
            backup = Path(directory) / digest(self.transaction) / "transaction.json"
            if _read(backup) != self.transaction:
                _publish(backup, self.transaction)
            return
        self.verify_saved()
        destination = Path(directory) / digest(_encode(self.previous))
        for key, path in self.paths.items():
            data = path.read_bytes()
            if digest(data) != self.previous[key]:
                raise ValueError("Saved labels changed before backup. Reopen this card.")
            backup = destination / f"{key}.json"
            if _read(backup) != data:
                _publish(backup, data)

    def save(self, records):
        data = self.source.read_bytes()
        if digest(data) != self.sha:
            raise ValueError("Source image changed. Reopen the correct scan.")
        if set(records) != set(self.paths):
            raise ValueError("Incomplete record set")
        if not self.image.exists():
            _publish(self.image, data)
        elif digest(self.image.read_bytes()) != self.sha:
            raise ValueError("Stored image does not match the current scan")
        if self.transaction is None:
            transaction = _encode(dict(source=self.sha, previous=self.previous, records=records))
            if self._fingerprints() != self.previous:
                raise ValueError("Labels changed in another session. Reopen before editing.")
            _publish(self.pending, transaction)
            self.transaction = transaction
        if _read(self.pending) != self.transaction:
            raise ValueError("Another session changed this card. Reopen before editing.")
        pending = json.loads(self.transaction)
        for key, path in self.paths.items():
            current = _read(path)
            payload = _encode(pending["records"][key])
            if current == payload:
                continue
            if (digest(current) if current is not None else None) != pending["previous"][key]:
                raise ValueError(f"{key} changed during save. Reopen before editing.")
            _publish(path, payload, replace=current is not None)
        expected = {key: digest(_encode(record)) for key, record in pending["records"].items()}
        if self._fingerprints() != expected:
            raise ValueError("Could not verify all annotation files after saving")
        self.previous = expected
        self.pending.unlink()
        self.transaction = None
        if records != pending["records"]:
            # The operator may have edited the recovered draft before retrying.
            self.save(records)
