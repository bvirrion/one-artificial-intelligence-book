import time

import numpy as np
import torch
from lab.base_model import base_model

model, tok = base_model()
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


def request_report(start, stamps):
    """The three numbers of one request, in milliseconds, from its start time and one stamp per output token."""
    stamps = np.asarray(stamps, dtype=float)
    gaps = np.diff(stamps)
    return {"tokens": len(stamps),
            "ttft_ms": 1000 * (stamps[0] - start),
            "itl_mean_ms": 1000 * gaps.mean() if len(gaps) else float("nan"),
            "itl_p99_ms": 1000 * np.percentile(gaps, 99) if len(gaps) else float("nan"),
            "e2e_ms": 1000 * (stamps[-1] - start),
            "output_tokens_per_s": len(stamps) / (stamps[-1] - start)}


def show(report):
    print("  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in report.items()))


show(request_report(0.0, [0.5, 0.6, 0.7, 0.8]))

prompt = torch.tensor([tok.encode("The old house stood at the end of the")])
start = time.perf_counter()
stamps = [time.perf_counter() for _ in stream(model, prompt, 100)]
show(request_report(start, stamps))
