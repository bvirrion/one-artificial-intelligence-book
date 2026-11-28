"""Exercise 24.5: s06's schedule for bucket sizes from 0.25 to 4 MB, with a step cost alpha of
50 us and of 500 us: the step and the best size. A model: nothing is timed."""
import contextlib
import io

import common  # noqa: F401

with contextlib.redirect_stdout(io.StringIO()):
    import s06_overlap as s06

for alpha in (50e-6, 500e-6):
    s06.ALPHA = alpha
    s06.comm = s06.ring_all_reduce(sum(g[1] for g in s06.grads), s06.P, alpha, s06.LINK)
    steps = {mb: s06.schedule(mb * 1e6) for mb in (0, 0.25, 0.5, 1, 2, 4)}
    best = min(steps, key=steps.get)
    print(f"alpha {alpha * 1e6:3.0f} us, step in ms: "
          + ", ".join(f"{mb:g} MB {t * 1e3:.1f}" for mb, t in steps.items())
          + (" (0 MB: a bucket per block)" if alpha < 1e-4 else "") + f"; best {best:g} MB")
