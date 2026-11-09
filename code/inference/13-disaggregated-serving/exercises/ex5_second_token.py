"""Exercise 5: the second token. In s11's two designs, the gap between a chat request's first and second tokens
against its later gaps: in the split, the second token waits for the transfer and for a slot. Measured: about
90 seconds."""
from pathlib import Path

import numpy as np

src = (Path(__file__).resolve().parents[1] / "steps" / "s11_two_designs.py").read_text(encoding="utf8")
ns: dict = {"__name__": "ex5"}
exec(src[:src.index('\nprint("two processes')], ns)
print("design                    second token p50   p90   later gaps p50   p90 (ms)")
for name in ("colocated", "split"):
    chats = [r for r in ns[name]() if r.tenant == 0]
    second = 1000 * np.array([r.times[1] - r.times[0] for r in chats])
    later = 1000 * np.concatenate([np.diff(r.times[1:]) for r in chats])
    print(f"{name:25} {np.percentile(second, 50):16.2f} {np.percentile(second, 90):5.2f}"
          f" {np.percentile(later, 50):16.2f} {np.percentile(later, 90):5.2f}")
