import os
import subprocess
import sys
import time

import torch
from lab.base_model import base_model

SPECIALS = slice(512, None)  # the 16 chat ids: the base model never saw them, so it may not write them


@torch.no_grad()
def stream(model, ids, n):
    """Yield n greedy tokens one at a time. No cache yet: each token re-reads the whole context."""
    for _ in range(n):
        logits = model(ids)[0, -1]
        logits[SPECIALS] = float("-inf")
        next_id = logits.argmax().view(1, 1)
        ids = torch.cat([ids, next_id], dim=1)
        yield next_id.item()


def producer(flush):
    """Print one token id per line, as a streaming server would write them."""
    model, tok = base_model()
    prompt = torch.tensor([tok.encode("The old house stood at the end of the")])
    print(f"start {time.monotonic()}", flush=flush)
    for token in stream(model, prompt, 60):
        print(token, flush=flush)


def reader(flush):
    """Start a producer and stamp each line when it arrives. CLOCK_MONOTONIC is shared by both processes."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}  # a default Python, buffering as usual
    child = subprocess.Popen([sys.executable, __file__, "producer", str(flush)], stdout=subprocess.PIPE, text=True,
                             env=env)
    start = float(child.stdout.readline().split()[1])
    arrivals = [time.monotonic() for _ in child.stdout]
    child.wait()
    gaps = [1000 * (b - a) for a, b in zip(arrivals, arrivals[1:], strict=False)]
    print(f"flush={flush}: first token after {1000 * (arrivals[0] - start):.0f} ms, "
          f"mean gap {sum(gaps) / len(gaps):.2f} ms, largest gap {max(gaps):.2f} ms")


if sys.argv[1:2] == ["producer"]:
    producer(sys.argv[2] == "True")
else:
    reader(flush=False)
    reader(flush=True)
