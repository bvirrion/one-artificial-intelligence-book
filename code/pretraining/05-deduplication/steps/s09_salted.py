import hashlib
import json
import os
import subprocess
import sys

import numpy as np
from lab.dedup import Signer
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"
BANDS, ROWS = 32, 4


def stable(gram):
    return int.from_bytes(hashlib.blake2b(gram.encode("utf8"), digest_size=8).digest(), "little")


def salted(gram):
    return hash(gram) % 2**64  # Python's hash of a string: the same within a process, salted per process


def shingles(text, h, k=5):
    w = text.lower().split()
    return np.array([h(" ".join(w[i:i + k])) for i in range(max(1, len(w) - k + 1))], dtype=np.uint64)


def day(which, h):
    """Day 1 signs the crawl's pages that are not planted copies and saves the band keys; day 2 signs the copies
    and looks each one up."""
    pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
    signer = Signer(BANDS * ROWS)
    index_file = OUT / f"bands-{h.__name__}.json"
    if which == "1":
        index = {}
        for p in pages:
            if not p["dup_kind"] and p["text"]:
                sig = signer.sign(shingles(p["text"], h)).reshape(BANDS, ROWS)
                for band, key in enumerate(sig):
                    index.setdefault(f"{band}:{key.tobytes().hex()}", []).append(p["url"])
        index_file.write_text(json.dumps(index))
        return
    index = json.loads(index_file.read_text())
    copies = [p for p in pages if p["dup_kind"] in ("exact", "normalised", "near")]
    found = 0
    for p in copies:
        sig = signer.sign(shingles(p["text"], h)).reshape(BANDS, ROWS)
        hits = {u for band, key in enumerate(sig) for u in index.get(f"{band}:{key.tobytes().hex()}", [])}
        found += p["dup_of"] in hits
    seeds = os.environ["SEEDS"]
    print(f"{h.__name__} hash, PYTHONHASHSEED {seeds}: day 2 finds the original of {found} of {len(copies)} copies")


if len(sys.argv) > 1:
    day(sys.argv[1], {"stable": stable, "salted": salted}[sys.argv[2]])
else:
    for name, seeds in (("salted", ("1", "2")), ("salted", ("1", "1")), ("stable", ("1", "2"))):
        for which, seed in zip(("1", "2"), seeds, strict=True):  # two processes, as on two days
            env = dict(os.environ, PYTHONHASHSEED=seed, SEEDS=" then ".join(seeds))
            subprocess.run([sys.executable, __file__, which, name], env=env, check=True)
