"""Exercise 4: the run of s11 with its shards stored as single bytes, in the two ways NumPy offers."""
import numpy as np
from _step import run

try:
    np.array([330, 7], dtype=np.uint8)
except OverflowError as e:
    print(f"np.array(..., dtype=np.uint8) refuses: {e}")
print(f"np.array(...).astype(np.uint8) does not: {np.array([330, 7]).astype(np.uint8).tolist()}")
ns = run("s11_save.py", replace=[("for i in d + gap], dtype=np.uint16)", "for i in d + gap]).astype(np.uint8)"),
                                 ("dtype=np.uint16).astype", "dtype=np.uint8).astype")])
ids = np.array([i for _, d in ns["ids"] for i in d])
print(f"{(ids > 255).mean():.1%} of the tokens had an id above 255 and were changed")
