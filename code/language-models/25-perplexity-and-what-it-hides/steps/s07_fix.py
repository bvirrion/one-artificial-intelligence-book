import sys
import time
from pathlib import Path

from lab.base_model import base_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from textcoder import chapter, decode, encode  # noqa: E402

model, tok = base_model("base")
text, ids = chapter()
start = time.perf_counter()
data = encode(model, ids)
back = decode(model, data)
seconds = time.perf_counter() - start
print(f"one code path: {len(data):,} bytes; {len(back):,} tokens decoded,"
      f" laptop {seconds:.0f} s")
print(f"decoded text equals the chapter: {tok.decode(back) == text}")
