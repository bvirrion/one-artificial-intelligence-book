import os
from pathlib import Path


def write_atomic(path, data):
    """Replace the file's bytes with data: a crash leaves the old or the new."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())  # the bytes reach the disk before the name moves
    os.replace(tmp, path)  # atomic: a reader sees one file or the other
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)  # and the rename itself survives a power cut
    finally:
        os.close(fd)


def publish(root, step, files):
    """Write a checkpoint directory in full, then point LATEST at it."""
    d = Path(root) / f"step-{step:08d}"
    d.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        write_atomic(d / name, data)
    write_atomic(Path(root) / "LATEST", d.name.encode())  # last, and only then


def latest(root):
    """The files of the checkpoint LATEST names, or None before the first."""
    pointer = Path(root) / "LATEST"
    if not pointer.exists():
        return None
    d = Path(root) / pointer.read_text()
    return {p.name: p.read_bytes() for p in d.iterdir() if p.suffix != ".tmp"}
