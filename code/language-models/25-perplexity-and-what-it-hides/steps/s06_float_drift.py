import sys
from pathlib import Path

import numpy as np
from lab.base_model import base_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from coder import quantise  # noqa: E402
from textcoder import batched, chapter, decode, encode, growing  # noqa: E402

model, tok = base_model("base")
text, ids = chapter()
T = model.cfg.block_size
together = batched(model, ids)[: T - 1]
alone = np.stack([growing(model, ids[: t + 1]) for t in range(T - 1)])
moved = sum(not np.array_equal(quantise(a), quantise(b))
            for a, b in zip(together, alone, strict=True))
print(f"first window, {T - 1} predictions: largest probability difference "
      f"{np.abs(together - alone).max():.1e}; counts differ at {moved} positions")

LIMIT = 200
data = encode(model, ids, naive=True)
back = decode(model, data, naive=True, limit=LIMIT)
first = next(i for i, (a, b) in enumerate(zip(back, ids.tolist(), strict=False)) if a != b)
print(f"decoded {LIMIT} tokens (the limit); the first wrong one is token {first}")
print("chapter:", repr(tok.decode(ids[:first + 12].tolist())))
print("decoded:", repr(tok.decode(back[:first + 12])))
