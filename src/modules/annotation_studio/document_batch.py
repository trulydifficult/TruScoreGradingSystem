"""Studio batch bookmarks. Each ordered selection has its own local checkpoint."""
from hashlib import sha256
import json
from pathlib import Path

from .existing_label_sessions import default_session_path, next_pending, save_session


def _key(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def folder(plugin, root):
    return default_session_path().parent / "document_batches" / _key([plugin, str(Path(root).resolve())])


def _stamp(source, root, keys):
    """Cheap resume invalidation only. Opening a card still verifies its bytes and labels."""
    if (root / f".{source.stem}.pending").exists():
        return None
    paths = [source, root / "images" / source.name]
    paths.extend(root / key / (source.stem + ".json") for key in keys)
    stats = [p.stat() for p in paths]
    return _key([(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats])


class DocumentBatch:
    def __init__(self, plugin, root, files, keys, *, existing=False):
        self.root = Path(root).resolve()
        files = [str(Path(p).absolute()) for p in files]
        if not files or len({Path(p).stem.casefold() for p in files}) != len(files):
            raise ValueError("Choose a batch with unique image names.")
        self.header = dict(version=1, plugin=plugin, root=str(self.root), image_files=files,
                           keys=list(keys), existing=existing)
        self.path = folder(plugin, root) / (_key(self.header) + ".json")
        self.saved = {}
        self.fingerprint = None

    @property
    def files(self):
        return self.header["image_files"]

    @classmethod
    def read(cls, path, plugin, root, keys):
        data = path.read_bytes()
        state = json.loads(data)
        if not isinstance(state, dict) or not isinstance(state.get("image_files"), list):
            raise ValueError("Invalid batch checkpoint")
        batch = cls(plugin, root, state["image_files"], keys, existing=state["existing"])
        saved = state.pop("saved")
        if (batch.header != state or batch.path != path or type(state["existing"]) is not bool
                or not isinstance(saved, dict) or any(
                    not i.isdecimal() or str(int(i)) != i or int(i) >= len(batch.files)
                    or not isinstance(stamp, str) or len(stamp) != 64 for i, stamp in saved.items())):
            raise ValueError("Checkpoint does not match this plugin or export folder.")
        batch.saved = saved
        batch.fingerprint = sha256(data).digest()
        return batch

    def start(self):
        if self.path.exists():
            return self.read(self.path, self.header["plugin"], self.root, self.header["keys"])
        self._write({})
        return self

    def _write(self, saved):
        previous = sha256(self.path.read_bytes()).digest() if self.path.exists() else None
        if previous != self.fingerprint:
            raise ValueError("This batch changed in another session. Reopen the batch.")
        save_session(dict(self.header, saved=saved), self.path)
        self.fingerprint = sha256(self.path.read_bytes()).digest()
        self.saved = saved

    def record(self, index, doc):
        if Path(self.files[index]) != doc.store.source.absolute() or doc.store.image.parent.parent.resolve() != self.root:
            raise ValueError("Card and batch checkpoint disagree.")
        saved = self.saved.copy()
        if doc.confirmed and not doc.dirty:
            stamp = _stamp(Path(self.files[index]), self.root, self.header["keys"])
            if stamp is None:
                raise ValueError("The card still has a pending save.")
            saved[str(index)] = stamp
        else:
            saved.pop(str(index), None)
        if saved != self.saved:
            self._write(saved)

    def resume(self):
        completed = set()
        for i, name in enumerate(self.files):
            source = Path(name)
            if not source.is_file():
                raise ValueError(f"Restore missing source before resuming: {source}")
            if str(i) in self.saved:
                try:
                    stamp = _stamp(source, self.root, self.header["keys"])
                except FileNotFoundError:
                    continue
                if stamp == self.saved[str(i)]:
                    completed.add(i)
        index = next_pending(dict(image_files=self.files, completed=completed))
        return (0 if index is None else index), completed
