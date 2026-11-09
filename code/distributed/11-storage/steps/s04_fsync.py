import os
import tempfile
import time

RECORDS, SIZE = 500, 4096


def plain(root, i, data):
    """Write: the bytes reach the page cache; the disk gets them later."""
    with open(os.path.join(root, f"r{i}"), "wb") as f:
        f.write(data)


def durable(root, i, data):
    """Write, then fsync: return only when the disk holds the file's bytes."""
    with open(os.path.join(root, f"r{i}"), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def replace(root, i, data):
    """Write a temporary file, fsync it, rename it over the name, and fsync the directory that holds the name."""
    tmp = os.path.join(root, f".r{i}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, os.path.join(root, f"r{i}"))
    fd = os.open(root, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)


data = os.urandom(SIZE)
print("4 KiB records                     ms per record")
for name, write in (("write", plain), ("write, fsync", durable), ("write, fsync, rename, fsync dir", replace)):
    with tempfile.TemporaryDirectory() as root:
        start = time.perf_counter()
        for i in range(RECORDS):
            write(root, i, data)
        print(f"{name:32s}  {1000 * (time.perf_counter() - start) / RECORDS:13.3f}")
