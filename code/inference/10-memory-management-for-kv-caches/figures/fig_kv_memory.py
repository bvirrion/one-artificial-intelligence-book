"""Data for chapter 10's charts: the bytes a request wastes against the block size, as empty rows in its last block and
as block table, on the generated chat length mix; and the share of prompt blocks an LRU cache finds against its size,
on a generated chat trace. Run by tools/figdata.sh; exact, so the CSVs are the same on every run."""
from collections import OrderedDict
from pathlib import Path

import numpy as np
from lab.base_model import BASE
from lab.trace import chat_trace, lengths

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
PER_TOKEN = 2 * BASE.layers * BASE.d * 4


def hit_rate(trace, capacity):
    cache, hits, total = OrderedDict(), 0, 0
    for r in trace:
        run = 0
        while run < len(r.prefix) and r.prefix[run] in cache:
            run += 1
        hits, total = hits + run, total + len(r.prefix)
        for h in reversed(r.prefix):
            cache.pop(h, None)
            cache[h] = True
        while len(cache) > capacity:
            cache.popitem(last=False)
    return hits / total


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    final = np.array(lengths(1000, "chat", seed=1, block=2048)).sum(axis=1)
    with (OUT / "block_size.csv").open("w") as f:
        f.write("block,empty_pct,table_pct\n")
        for bt in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
            blocks = -(-final // bt)
            used = final.sum() * PER_TOKEN
            empty, table = (blocks * bt - final).sum() * PER_TOKEN, 4 * blocks.sum()
            f.write(f"{bt},{100 * empty / used:.4f},{100 * table / used:.4f}\n")
    trace = chat_trace(seconds=1800, rate=2.0, block=2048)
    with (OUT / "hit_rate.csv").open("w") as f:
        f.write("blocks,hit_pct\n")
        for capacity in 2 ** np.arange(4, 15):
            f.write(f"{capacity},{100 * hit_rate(trace, capacity):.2f}\n")


if __name__ == "__main__":
    main()
