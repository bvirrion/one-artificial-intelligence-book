"""General-purpose compressors on the same held-out text, alone and after the training text."""
import bz2
import lzma
import zlib

from s09_lags import CORPUS

full = CORPUS.read_text(encoding="utf8").lower()
train, test = full[:300_000].encode(), full[300_000:350_000].encode()
for name, pack in (("zlib", lambda b: zlib.compress(b, 9)), ("bz2", lambda b: bz2.compress(b, 9)),
                   ("lzma", lambda b: lzma.compress(b, preset=9))):
    alone = 8 * len(pack(test)) / len(test)
    given = 8 * (len(pack(train + test)) - len(pack(train))) / len(test)
    print(f"{name:>4}: alone {alone:.4f}   after the training text {given:.4f} bits per character")
