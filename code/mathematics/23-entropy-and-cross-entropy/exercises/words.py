import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import re  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
from s05_corpus import bits, frequencies, load  # noqa: E402

text = load()
words = re.findall(r"[a-z]+", text)
counts = np.array(list(Counter(words).values()), dtype=float)
h_word = bits(counts / counts.sum())
print(f"{len(words)} words, {len(counts)} different; entropy {h_word:.4f} bits per word")
print(f"per character of text: {h_word * len(words) / len(text):.4f} bits "
      f"(letters only: {bits(frequencies(text)[1]):.4f})")
