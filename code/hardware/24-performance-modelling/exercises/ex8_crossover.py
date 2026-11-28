"""Exercise 24.8: s10's decode step at growing batch and shorter contexts: the batch from which
design A, with more arithmetic, is faster than B, if any. A model: nothing is timed."""
import contextlib
import io

import common  # noqa: F401

with contextlib.redirect_stdout(io.StringIO()):
    import s10_two_designs as s10


def faster(batch, context):
    ops = s10.decode(batch, context)
    return s10.A.compute_time(ops) < s10.B.compute_time(ops)


for context in (2048, 512, 128, 32):
    first = next((n for n in range(1, 4097) if faster(n, context)), None)
    ops = s10.decode(256, context)
    ratio = s10.B.compute_time(ops) / s10.A.compute_time(ops)
    where = f"from batch {first}" if first else "at no batch up to 4096"
    print(f"context {context:4}: A is faster {where}; at batch 256, B/A = {ratio:.2f}")
