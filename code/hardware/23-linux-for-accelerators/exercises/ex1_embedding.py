"""An embedding table of 50,257 rows of 4,096 bfloat16 values, 8 KiB a row, read at 8,192 random
rows a batch: its size, the pages the batch touches at 4 KiB and at 2 MiB, and those counts
against s03's assumed second-level TLB of 2,048 entries. Counted."""
import common  # noqa: F401
import numpy as np
from s03_tlb_reach import PAGES, TLBS

ROWS, ROW = 50_257, 4096 * 2
rows = np.random.default_rng(0).integers(0, ROWS, 8192)
print(f"table {ROWS * ROW / 2**20:.0f} MiB")
for name, page in PAGES.items():
    first, last = rows * ROW // page, (rows * ROW + ROW - 1) // page
    touched = len(np.unique(np.concatenate([first, last])))
    print(f"{name} pages: {-(-ROWS * ROW // page):7,d} in the table, "
          f"{touched:6,d} touched by the batch, "
          f"{touched / TLBS['second level']:5.2f} times the TLB")
