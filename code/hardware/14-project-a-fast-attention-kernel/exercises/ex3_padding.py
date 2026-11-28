"""Why the acceptance test pads as it does. Two mutants run through three versions of the test:
outputs compared only, inputs padded with zeros instead of NaN, and the test as written."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import acceptance  # noqa: E402
from mutants import mutant  # noqa: E402

torch.set_num_threads(1)
real_check = acceptance.check


def outputs_only(attn, shape, causal=True, seed=0):
    diff, _ = real_check(attn, shape, causal, seed)
    return diff, True                                   # padding never looked at


def zero_padded(attn, shape, causal=True, seed=0):
    fill = acceptance.padded
    acceptance.padded = lambda x, value: fill(x, 0.0 if value != value else value)
    try:
        return real_check(attn, shape, causal, seed)
    finally:
        acceptance.padded = fill


for name in ("row mask <= T", "no load mask on V"):
    attn = mutant(name)
    for test, check in (("outputs only", outputs_only), ("zero padding", zero_padded),
                        ("as written", real_check)):
        acceptance.check = check
        failed, _, n = acceptance.accept(attn)
        print(f"{name:18s}, {test:12s}: {len(failed):3d} of {n} shapes fail")
    acceptance.check = real_check
