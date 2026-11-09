import os
import tempfile
import time

import numpy as np

ITEMS, ITEM = 20_000, 4096  # 20,000 samples of 4 KiB: 80 MiB either way


def drop_cache(path):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def timed(f, *args):
    start = time.perf_counter()
    f(*args)
    return time.perf_counter() - start


def write_files(root, data):
    """One file per sample."""
    for i in range(ITEMS):
        with open(os.path.join(root, f"{i:05d}.bin"), "wb") as f:
            f.write(data[i * ITEM : (i + 1) * ITEM])
    os.sync()


def write_shard(root, data):
    """One file for all samples, and an index of where each one starts."""
    with open(os.path.join(root, "shard.bin"), "wb") as f:
        f.write(data)
    np.save(os.path.join(root, "index.npy"), np.arange(ITEMS, dtype=np.int64) * ITEM)
    os.sync()


def read_files(root, order):
    for i in order:
        with open(os.path.join(root, f"{i:05d}.bin"), "rb") as f:
            f.read()


def read_shard(root, order):
    index = np.load(os.path.join(root, "index.npy"))
    fd = os.open(os.path.join(root, "shard.bin"), os.O_RDONLY)
    for i in order:
        os.pread(fd, ITEM, int(index[i]))
    os.close(fd)


with tempfile.TemporaryDirectory() as files, tempfile.TemporaryDirectory() as shard:
    data = np.random.default_rng(0).integers(0, 256, ITEMS * ITEM, dtype=np.uint8).tobytes()
    order = np.random.default_rng(1).permutation(ITEMS).tolist()
    rows = {"write all": (timed(write_files, files, data), timed(write_shard, shard, data))}
    rows["list and stat all"] = (timed(lambda: [e.stat() for e in os.scandir(files)]),
                                 timed(lambda: [e.stat() for e in os.scandir(shard)]))
    for name in os.listdir(files):
        drop_cache(os.path.join(files, name))
    drop_cache(os.path.join(shard, "shard.bin"))
    rows["read all, shuffled, cold"] = (timed(read_files, files, order), timed(read_shard, shard, order))
    rows["read all, shuffled, warm"] = (timed(read_files, files, order), timed(read_shard, shard, order))
    print("80 MiB as                   20,000 files   one file and an index   ratio")
    for name, (many, one) in rows.items():
        print(f"{name:26s}  {1000 * many:9.1f} ms   {1000 * one:18.1f} ms   {many / one:5.0f}")
