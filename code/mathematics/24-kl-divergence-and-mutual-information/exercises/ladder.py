"""Weekend problem: what is the last character worth? The chain rule of entropy on the corpus."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s09_lags import CORPUS  # noqa: E402
from s12_held_out import held_out_bits  # noqa: E402

full = CORPUS.read_text(encoding="utf8").lower()
train, test, k = full[:300_000], full[300_000:350_000], len(set(full))
n_chars = len(train)

blocks, kinds = [0.0], [1]
for n in range(1, 8):
    counts = np.array(list(Counter(train[i:i + n] for i in range(n_chars - n + 1)).values()), dtype=float)
    p = counts / counts.sum()
    blocks.append(-(p * np.log2(p)).sum())
    kinds.append(counts.size)

held = [held_out_bits(train, test, back, k) for back in range(7)]
print(" n   H_n      H_n - H_(n-1)   H_n / n   blocks seen   held-out")
for n in range(1, 8):
    extra = f"{held[n - 1]:.4f}" if n <= 7 else ""
    print(f"{n:>2}   {blocks[n]:7.4f}   {blocks[n] - blocks[n - 1]:.4f}          {blocks[n] / n:.4f}    "
          f"{kinds[n]:>7}       {extra}")
print("bias guess per step, (blocks_n - blocks_(n-1)) / (2 N ln 2):",
      ", ".join(f"{(kinds[n] - kinds[n - 1]) / (2 * n_chars * np.log(2)):.3f}" for n in range(1, 8)))
gain = [held[b - 1] - held[b] for b in range(1, 7)]
total = held[0] - min(held)
print("held-out gain of each extra character:", ", ".join(f"{g:+.4f}" for g in gain))
print(f"share of the total gain bought by the first character back: {gain[0] / total:.3f}")
print(f"1 - H_held / log2(k) at the best order: {1 - min(held) / np.log2(k):.3f}")
