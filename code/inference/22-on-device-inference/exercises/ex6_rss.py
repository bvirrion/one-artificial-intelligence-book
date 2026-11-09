"""Exercise 6: resident memory of this process, anonymous and file-backed, as it reads step 2's width-512 file or maps
it, before and after touching every page."""
import mmap
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[4] / ".lab-cache" / "engine" / "inf22-width512.oaiw"


def rss():  # (anonymous, file) in MiB, from /proc/self/status
    fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    return [int(fields[k].split()[0]) / 1024 for k in ("RssAnon", "RssFile")]


before = rss()
for how in ("map", "read"):
    if how == "read":
        data = np.fromfile(PATH, dtype=np.uint8)
    else:
        with open(PATH, "rb") as f:
            data = np.frombuffer(mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ), dtype=np.uint8)
    loaded = rss()
    int(data[:: mmap.PAGESIZE].sum())  # touch every page
    touched = rss()
    print(f"{how:4}: after loading anon {loaded[0] - before[0]:+6.1f} file {loaded[1] - before[1]:+6.1f} MiB;"
          f" after touching anon {touched[0] - before[0]:+6.1f} file {touched[1] - before[1]:+6.1f} MiB")
    del data
    before = rss()
