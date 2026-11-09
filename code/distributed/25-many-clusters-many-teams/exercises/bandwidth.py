"""Exercise 7: the delay of s05 against a limit on bandwidth across the ocean: each crossing message also waits its
size over 1 MB/s. Training synchronised every step, and across sites every 8 steps."""
import _path  # noqa: F401
from wan import run

for every in (1, 8):
    for delay, link in ((0.0, None), (0.035, None), (0.0, 1e6), (0.035, 1e6)):
        seconds, _ = run(delay, every, link=link)
        limit = "no limit" if link is None else f"{link / 1e6:.0f} MB/s"
        steps = "every step   " if every == 1 else f"every {every} steps"
        print(f"{steps}, {1000 * delay:2.0f} ms, {limit:8s}: {1000 * seconds:6.1f} ms per step")
