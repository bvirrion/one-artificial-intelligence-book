"""A stand-in for an object store, over a local directory, as built in Book 8 ch. 11.

It keeps the semantics a training job may rely on from a real object store, and nothing more: keys in one flat
namespace (a "/" in a key is part of the name, and list() matches prefixes, not directories); a put is all or nothing
and a get after it returns the new bytes; a get may ask for a byte range; put_if_absent creates a key only if no other
writer has, atomically across processes. There is no rename and no append. Every request waits `latency` seconds
first, as a request to a remote store would, and is counted in `stats`. It is a stand-in: timings measured through it
are injected, and say so.
"""
import os
import tempfile
import time
from pathlib import Path


class LocalObjectStore:
    """An object store over the directory `root`, with `latency` seconds per request."""

    def __init__(self, root, latency=0.0):
        self.root, self.latency = Path(root), latency
        self.root.mkdir(parents=True, exist_ok=True)
        self.stats = {"put": 0, "get": 0, "list": 0, "delete": 0, "bytes_in": 0, "bytes_out": 0}

    def _path(self, key):
        """Keys are flat: '/' is escaped, so a key never becomes a directory."""
        return self.root / key.replace("%", "%25").replace("/", "%2F")

    def _request(self, kind):
        self.stats[kind] += 1
        if self.latency:
            time.sleep(self.latency)

    def _staged(self, data):
        """The bytes written to a temporary file in the store's directory, flushed to disk; its path."""
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".partial-")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return tmp

    def put(self, key, data):
        """Store `data` under `key`, replacing any previous value; readers see the old bytes or the new, never a mix."""
        self._request("put")
        self.stats["bytes_in"] += len(data)
        os.replace(self._staged(data), self._path(key))

    def put_if_absent(self, key, data):
        """Store `data` under `key` only if the key does not exist; True if this call created it."""
        self._request("put")
        tmp = self._staged(data)
        try:
            os.link(tmp, self._path(key))  # fails if the name exists: exclusive across processes
        except FileExistsError:
            return False
        finally:
            os.unlink(tmp)
        self.stats["bytes_in"] += len(data)
        return True

    def get(self, key, start=None, end=None):
        """The bytes of `key`, or of its range [start, end) if given; KeyError if there is no such key."""
        self._request("get")
        try:
            with open(self._path(key), "rb") as f:
                f.seek(start or 0)
                data = f.read() if end is None else f.read(end - (start or 0))
        except FileNotFoundError:
            raise KeyError(key) from None
        self.stats["bytes_out"] += len(data)
        return data

    def list(self, prefix=""):
        """Every key that starts with `prefix`, sorted."""
        self._request("list")
        keys = (p.name.replace("%2F", "/").replace("%25", "%") for p in self.root.iterdir()
                if not p.name.startswith(".partial-"))
        return sorted(k for k in keys if k.startswith(prefix))

    def delete(self, key):
        """Remove `key`; deleting a key that does not exist is not an error, as in most object stores."""
        self._request("delete")
        self._path(key).unlink(missing_ok=True)
