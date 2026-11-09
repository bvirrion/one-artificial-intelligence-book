import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s05_corpus import bits, frequencies, load  # noqa: E402
from s06_huffman import huffman  # noqa: E402

symbols, p = frequencies(load())
code = huffman(symbols, p)
huff = np.array([len(code[s]) for s in symbols])
shannon = np.ceil(-np.log2(p)).astype(int)
for name, lengths in (("Huffman", huff), ("Shannon", shannon)):
    print(f"{name}: Kraft sum {np.sum(2.0 ** -lengths):.6f}   mean length {(p * lengths).sum():.4f}   "
          f"longest {lengths.max()}")
print(f"H = {bits(p):.4f}   symbols where Shannon is shorter: {(shannon < huff).sum()}, "
      f"longer: {(shannon > huff).sum()}")
