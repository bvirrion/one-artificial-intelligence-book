import os
import tempfile
from pathlib import Path
from statistics import median
from timeit import repeat

import numpy as np
import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached

model, tok = base_model()
SYSTEM = tok.encode("You answer questions about the natural sciences. Answer as a textbook "
                    "would: define every term you use, give one worked example, and end with "
                    "a question to think about. The question is:")
n, cache = len(SYSTEM), KVCache(model.cfg)
forward_cached(model, torch.tensor([SYSTEM]), cache)
saved = torch.stack([cache.keys[:, :, :, :n], cache.values[:, :, :, :n]]).contiguous()
path = Path(tempfile.mkdtemp()) / "prefix.kv"
saved.numpy().tofile(path)


def from_disk(drop):
    """Read the prefix back; drop asks the kernel to forget the file's pages first."""
    if drop:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    return torch.from_numpy(np.fromfile(path, dtype=np.float32).reshape(saved.shape))


def ms(fn):  # the median of 21 timed calls
    return 1000 * median(repeat(fn, number=1, repeat=21))


assert torch.equal(from_disk(drop=True), saved)
print(f"prefix of {n} tokens: {saved.nbytes / 1024:.0f} KiB of keys and values")
TIERS = {"recompute (prefill)": lambda: forward_cached(model, torch.tensor([SYSTEM]),
                                                        KVCache(model.cfg)),
         "copy from memory": saved.clone,
         "read file, in page cache": lambda: from_disk(drop=False),
         "read file, pages dropped": lambda: from_disk(drop=True)}
for name, fn in TIERS.items():
    print(f"{name:25} {ms(fn):6.3f} ms")
path.unlink()
path.parent.rmdir()
